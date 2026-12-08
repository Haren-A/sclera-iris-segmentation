"""Train one model from a YAML config.  python scripts/train.py --config configs/attunet_prep.yaml --seed 0

GPU only (get_device raises without CUDA). bf16 autocast, channels_last, cached uint8 data in RAM, GPU augmentation.
Checkpoint on best validation foreground mIoU; ReduceLROnPlateau(max, 0.5, 5); early stopping (15).
Resumable: runs/<name>/seed<k>/last.pt is written every epoch; done.json marks a finished run.
"""
import argparse
import csv
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
import yaml

from src.data import GPUAugment, GPULoader, load_split, to_input
from src.losses import DiceCELoss
from src.metrics import confusion_per_image, metrics_from_counts, summarize
from src.models import build_model, count_params
from src.utils import RUNS, amp_dtype, device_banner, get_device, gpu_stats, seed_everything


def load_cfg(path):
    cfg = yaml.safe_load(Path(path).read_text())
    cfg.setdefault("base", 32)
    return cfg


@torch.inference_mode()
def evaluate(model, x, y, device, bs, dtype):
    model.eval()
    counts = []
    for xb, yb in GPULoader(x, y, bs, device, shuffle=False, drop_last=False):
        with torch.autocast("cuda", dtype=dtype):
            logits = model(to_input(xb, device))
        counts.append(confusion_per_image(logits.argmax(1), yb.long()).cpu())
    return summarize(metrics_from_counts(torch.cat(counts).numpy()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=None, help="override max epochs")
    ap.add_argument("--max-steps", type=int, default=None, help="stop after N optimiser steps (smoke/speed tests)")
    ap.add_argument("--overfit", type=int, default=0, help="train on the first N training images without augmentation")
    ap.add_argument("--batch", type=int, default=None)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    cfg = load_cfg(a.config)
    if a.epochs: cfg["epochs"] = a.epochs
    if a.batch: cfg["batch"] = a.batch
    name = cfg["name"]
    out = Path(a.out) if a.out else RUNS / name / f"seed{a.seed}"
    out.mkdir(parents=True, exist_ok=True)
    if (out / "done.json").exists() and not a.max_steps and not a.overfit:
        print(f"{out} already finished, skipping"); return

    device = get_device()
    seed_everything(a.seed)
    dtype = amp_dtype()
    log_lines = [f"run {name} seed {a.seed}", device_banner(device), f"amp dtype {dtype}", f"config {cfg}"]
    print("\n".join(log_lines))

    t0 = time.time()
    xtr, ytr, _ = load_split("train", cfg["preprocessed"])
    xva, yva, _ = load_split("val", cfg["preprocessed"])
    if a.overfit:
        xtr, ytr = xtr[: a.overfit].clone(), ytr[: a.overfit].clone()
        xva, yva = xtr, ytr
        # 25 optimiser steps per "epoch" so the plateau scheduler does not act after every single step
        xtr, ytr = xtr.repeat(25, 1, 1, 1), ytr.repeat(25, 1, 1)
    print(f"data loaded in {time.time()-t0:.1f}s: train {tuple(xtr.shape)}, val {tuple(xva.shape)}")

    model = build_model(cfg["model"], 3, cfg["base"]).to(device).to(memory_format=torch.channels_last)
    print(f"params: {count_params(model)/1e6:.2f} M")
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    scaler = torch.amp.GradScaler("cuda", enabled=dtype == torch.float16)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="max", factor=0.5, patience=cfg["plateau_patience"])
    crit = DiceCELoss()
    aug = GPUAugment() if not a.overfit else None
    bs = min(cfg["batch"], len(xtr))
    loader = GPULoader(xtr, ytr, bs, device, shuffle=True, seed=a.seed)

    start_ep, best, bad_epochs = 0, -1.0, 0
    if (out / "last.pt").exists() and not a.max_steps and not a.overfit:
        ck = torch.load(out / "last.pt", map_location=device, weights_only=False)
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"]); sched.load_state_dict(ck["sched"])
        if ck.get("scaler"):
            scaler.load_state_dict(ck["scaler"])
        start_ep, best, bad_epochs = ck["epoch"] + 1, ck["best"], ck["bad_epochs"]
        loader.g.set_state(ck["loader_rng"].cpu()); torch.cuda.set_rng_state(ck["cuda_rng"].cpu())
        print(f"resumed from epoch {start_ep}, best {best:.4f}")

    log_path = out / "log.csv"
    fields = ["epoch", "train_loss", "val_miou_fg", "val_iou_sclera", "val_iou_iris", "val_dice_sclera", "val_dice_iris",
              "lr", "epoch_time_s", "train_img_per_s", "peak_mem_mib", "gpu_util", "gpu_temp", "sm_clock", "power_w"]
    if not log_path.exists() or start_ep == 0:
        with open(log_path, "w", newline="") as f:
            csv.writer(f).writerow(fields)
    (out / "train_log.txt").open("a").write("\n".join(log_lines) + "\n")

    step = 0
    for ep in range(start_ep, cfg["epochs"]):
        model.train()
        torch.cuda.reset_peak_memory_stats()
        t_ep = time.time(); losses = []; utils = []; n_img = 0; t_train_start = time.time()
        for i, (xb, yb) in enumerate(loader):
            if aug is not None:
                xin, yin = aug(xb, yb)
            else:
                xin, yin = to_input(xb, device), yb.long()
            with torch.autocast("cuda", dtype=dtype):
                logits = model(xin)
            loss = crit(logits, yin)
            opt.zero_grad(set_to_none=True)
            if not torch.isfinite(loss):
                raise RuntimeError(f"non-finite training loss at epoch {ep}, step {step}")
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            losses.append(loss.detach())
            n_img += xb.shape[0]; step += 1
            if i % 50 == 25:
                utils.append(gpu_stats())
            if a.max_steps and step >= a.max_steps:
                break
        torch.cuda.synchronize()
        t_train = time.time() - t_train_start
        tl = torch.stack(losses).mean().item()
        if not np.isfinite(tl):
            raise RuntimeError(f"non-finite training loss at epoch {ep}")
        val = evaluate(model, xva, yva, device, bs * 2, dtype)
        miou = val["miou_fg"]
        sched.step(miou)
        g = {k: float(np.mean([u[k] for u in utils if k in u])) if any(k in u for u in utils) else float("nan")
             for k in ("util", "temp", "sm_clock", "power")}
        row = [ep, tl, miou, val["iou_sclera"], val["iou_iris"], val["dice_sclera"], val["dice_iris"],
               opt.param_groups[0]["lr"], time.time() - t_ep, n_img / t_train,
               torch.cuda.max_memory_allocated() / 2**20, g["util"], g["temp"], g["sm_clock"], g["power"]]
        with open(log_path, "a", newline="") as f:
            csv.writer(f).writerow([f"{v:.5g}" if isinstance(v, float) else v for v in row])
        msg = (f"ep {ep:3d} loss {tl:.4f} val mIoU_fg {miou:.4f} (sclera {val['iou_sclera']:.4f}, iris {val['iou_iris']:.4f}) "
               f"lr {opt.param_groups[0]['lr']:.1e} {time.time()-t_ep:.0f}s {n_img/t_train:.0f} img/s "
               f"mem {row[10]:.0f}MiB util {g['util']:.0f}% temp {g['temp']:.0f}C clk {g['sm_clock']:.0f}")
        print(msg, flush=True)
        (out / "train_log.txt").open("a").write(msg + "\n")

        if miou > best:
            best, bad_epochs = miou, 0
            torch.save({"model": model.state_dict(), "cfg": cfg, "epoch": ep, "val": val, "seed": a.seed}, out / "best.pt")
        else:
            bad_epochs += 1
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(), "epoch": ep,
                    "best": best, "bad_epochs": bad_epochs, "loader_rng": loader.g.get_state(),
                    "cuda_rng": torch.cuda.get_rng_state(), "scaler": scaler.state_dict()}, out / "last.pt")
        if a.max_steps and step >= a.max_steps:
            break
        if bad_epochs >= cfg["early_stop_patience"]:
            print(f"early stopping at epoch {ep} (best {best:.4f})"); break

    if not a.max_steps and not a.overfit:
        (out / "done.json").write_text(json.dumps({"best_val_miou_fg": best, "epochs_run": ep + 1,
                                                   "total_time_s": None}, indent=1))
        (out / "last.pt").unlink(missing_ok=True)
    print(f"finished: best val mIoU_fg {best:.4f}")


if __name__ == "__main__":
    main()
