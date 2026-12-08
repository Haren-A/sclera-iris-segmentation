"""Matched, bounded robustness fine-tuning. Never overwrites baseline runs.

python -B scripts/train_robustness.py --smoke-steps 3
python -B scripts/train_robustness.py
"""
import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import cv2
import numpy as np
import torch

from scripts.evaluate import load_model
from src.data import GPUAugment, to_input
from src.framing import FramingData, validation_panel
from src.losses import DiceCELoss
from src.metrics import confusion_per_image, metrics_from_counts, summarize
from src.utils import amp_dtype, device_banner, get_device, seed_everything


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf-8")


@torch.inference_mode()
def evaluate_views(model, views, device, batch_size):
    model.eval()
    result = {}
    for name, data in views.items():
        counts = []
        for images, target in data.batches(batch_size, device):
            with torch.autocast("cuda", dtype=amp_dtype()):
                logits = model(to_input(images, device))
            counts.append(confusion_per_image(logits.argmax(1), target.long()).cpu())
        values = summarize(metrics_from_counts(torch.cat(counts).numpy()))
        result[name] = {key: float(values[key]) for key in ("miou_fg", "iou_sclera", "iou_iris", "mdice_fg")}
    return result


def score(values):
    return .5 * values["native"]["miou_fg"] + .25 * values["close"]["miou_fg"] + .25 * values["medium"]["miou_fg"]


def train_one(mode, seed, settings, views, device, root, deadline, smoke_steps=0):
    out = root / mode / f"seed{seed}"
    out.mkdir(parents=True, exist_ok=True)
    if (out / "done.json").exists():
        return json.loads((out / "done.json").read_text())
    seed_everything(seed)
    parent = ROOT / "runs/resunet34_raw" / f"seed{seed}"
    model, cfg, _ = load_model(parent, device)
    cfg = dict(cfg, name=f"resunet34_{mode}_robustness", augmentation_mode=mode,
               epochs=settings["epochs"], lr=settings["learning_rate"], batch=settings["batch_size"],
               source_checkpoint=str((parent / "best.pt").relative_to(ROOT)))
    data = FramingData("train", mode=mode)
    optimizer = torch.optim.AdamW(model.parameters(), lr=settings["learning_rate"], weight_decay=settings["weight_decay"])
    scaler = torch.amp.GradScaler("cuda", enabled=amp_dtype() == torch.float16)
    criterion, augmentation = DiceCELoss(), GPUAugment()
    print(f"Starting {mode} seed {seed}; {len(data)} training images", flush=True)
    if (out / "baseline.json").exists():
        baseline = json.loads((out / "baseline.json").read_text())
    else:
        baseline = evaluate_views(model, views, device, settings["batch_size"] * 2)
        write_json(out / "baseline.json", baseline)
    floor = baseline["native"]["miou_fg"] - settings["max_native_miou_drop"]
    best_rank = (True, score(baseline))
    initial = {"model": model.state_dict(), "cfg": cfg, "epoch": -1, "val": baseline["native"],
               "validation_views": baseline, "seed": seed, "native_floor_met": True}
    if not (out / "best.pt").exists():
        torch.save(initial, out / "best.pt")
    del initial
    start_epoch, rows = 0, []
    if (out / "last.pt").exists():
        saved = torch.load(out / "last.pt", map_location=device, weights_only=False)
        model.load_state_dict(saved["model"]); optimizer.load_state_dict(saved["optimizer"])
        scaler.load_state_dict(saved["scaler"])
        torch.set_rng_state(saved["torch_rng"].cpu()); torch.cuda.set_rng_state(saved["cuda_rng"].cpu())
        start_epoch, best_rank, rows = saved["epoch"] + 1, tuple(saved["best_rank"]), saved["rows"]
        del saved
    started, steps, budget_reached = time.monotonic(), 0, False
    for epoch in range(start_epoch, settings["epochs"]):
        if time.monotonic() >= deadline:
            budget_reached = True
            break
        model.train()
        torch.cuda.reset_peak_memory_stats()
        began = time.monotonic()
        loss_sum, seen = 0.0, 0
        for images, labels in data.batches(settings["batch_size"], device, seed, epoch, shuffle=True):
            x, y = augmentation(images, labels)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=amp_dtype()):
                logits = model(x)
            loss = criterion(logits, y)
            if not torch.isfinite(loss):
                raise RuntimeError(f"Nonfinite loss in {mode}/{seed}/{epoch}")
            scaler.scale(loss).backward(); scaler.step(optimizer); scaler.update()
            loss_sum += float(loss.detach()) * len(images); seen += len(images); steps += 1
            if smoke_steps and steps >= smoke_steps:
                break
        values = evaluate_views(model, views, device, settings["batch_size"] * 2)
        eligible = values["native"]["miou_fg"] >= floor
        rank = (eligible, score(values))
        if rank > best_rank:
            best_rank = rank
            torch.save({"model": model.state_dict(), "cfg": cfg, "epoch": epoch, "val": values["native"],
                        "validation_views": values, "seed": seed, "native_floor_met": eligible}, out / "best.pt")
        row = {"epoch": epoch + 1, "loss": loss_sum / seen, "validation": values,
               "native_floor_met": eligible, "selection_score": score(values),
               "seconds": time.monotonic() - began, "peak_gpu_mib": torch.cuda.max_memory_allocated() / 2**20}
        rows.append(row)
        write_json(out / "history.json", rows)
        torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(), "scaler": scaler.state_dict(),
                    "torch_rng": torch.get_rng_state(), "cuda_rng": torch.cuda.get_rng_state(),
                    "epoch": epoch, "best_rank": best_rank, "rows": rows}, out / "last.pt")
        print(f"{mode} seed={seed} epoch={epoch+1}/{settings['epochs']} loss={row['loss']:.4f} "
              f"native={values['native']['miou_fg']:.4f} close={values['close']['miou_fg']:.4f} "
              f"medium={values['medium']['miou_fg']:.4f} native_floor={eligible} "
              f"time={row['seconds']:.0f}s", flush=True)
        if smoke_steps:
            break
    best = torch.load(out / "best.pt", map_location="cpu", weights_only=False)
    gain = ((best["validation_views"]["close"]["miou_fg"] + best["validation_views"]["medium"]["miou_fg"])
            - (baseline["close"]["miou_fg"] + baseline["medium"]["miou_fg"])) / 2
    result = {"mode": mode, "seed": seed, "epochs_completed": len(rows), "best_epoch": best["epoch"] + 1,
              "baseline": baseline, "selected_validation": best["validation_views"],
              "stress_gain": gain, "native_floor_met": best["native_floor_met"],
              "stress_gain_requirement_met": gain >= settings["min_stress_miou_gain"],
              "budget_reached": budget_reached, "elapsed_seconds_this_invocation": time.monotonic() - started,
              "checkpoint": str((out / "best.pt").relative_to(ROOT)), "smoke_only": bool(smoke_steps)}
    write_json(out / ("partial.json" if budget_reached else "done.json"), result)
    del best, model, optimizer, scaler
    torch.cuda.empty_cache()
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=ROOT / "configs/robustness_20261208.json")
    parser.add_argument("--smoke-steps", type=int, default=0)
    args = parser.parse_args()
    settings = json.loads(args.config.read_text())
    cv2.setNumThreads(1)
    device = get_device()
    print(device_banner(device), flush=True)
    root = ROOT / "runs" / ("robustness_smoke_20261208" if args.smoke_steps else settings["experiment"])
    root.mkdir(parents=True, exist_ok=True)
    stems = (ROOT / "data/splits/val.txt").read_text().split()
    panel = validation_panel(stems, settings["validation_images_per_subject_per_stress_view"])
    if args.smoke_steps:
        panel = panel[:8]
    views = {"native": FramingData("val", "native", panel if args.smoke_steps else None),
             "close": FramingData("val", "close", panel), "medium": FramingData("val", "medium", panel)}
    protocol = {"settings": settings, "validation_panel": panel,
                "source_hashes": {f"seed{s}": hashlib.sha256((ROOT / f"runs/resunet34_raw/seed{s}/best.pt").read_bytes()).hexdigest()
                                  for s in settings["seeds"]},
                "split_hashes": {s: hashlib.sha256((ROOT / f"data/splits/{s}.txt").read_bytes()).hexdigest() for s in ("train", "val", "test")}}
    target = root / "protocol.json"
    if target.exists() and json.loads(target.read_text()) != protocol:
        raise RuntimeError("Existing run uses a different protocol; use a new experiment directory")
    write_json(target, protocol)
    deadline = time.monotonic() + settings["max_total_hours"] * 3600
    results = []
    for seed in settings["seeds"]:
        for mode in settings["modes"]:
            if time.monotonic() >= deadline:
                print("Experiment time budget reached; baseline remains unchanged.", flush=True)
                break
            results.append(train_one(mode, seed, settings, views, device, root, deadline, args.smoke_steps))
            write_json(root / "summary.json", results)
            if args.smoke_steps:
                print("Smoke completed; no deployment change.", flush=True)
                return
    print("Training experiment finished; checkpoints require full validation before deployment.", flush=True)


if __name__ == "__main__":
    main()
