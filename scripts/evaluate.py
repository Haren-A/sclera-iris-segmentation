"""Phase 6: evaluate every finished run ONCE on the test split with its validation-chosen checkpoint.

Outputs
- runs/<cfg>/seed<k>/test_per_image.csv, test_per_image_pp.csv   (per-image metrics, without / with post-processing)
- runs/<cfg>/seed<k>/val_summary.json                            (validation metrics, raw and post-processed)
- results/ablation.csv, results/ablation.md                      (mean +- std over seeds)
- results/postprocessing.md                                      (with vs without, decision made on VALIDATION)
- results/best_model.json                                        (chosen by validation mIoU, never by test)
- <cache>/pred_test_<cfg>_seed<k>.npy, probabilities not stored  (predicted test masks of the best run)
- results/masd_cross_dataset.md/.csv                             (best run on MASD, sclera only)
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
import torch

from src.data import CACHE, GPULoader, cache_paths, load_split, to_input
from src.metrics import confusion_per_image, metrics_from_counts
from src.models import build_model
from src.postprocess import postprocess
from src.utils import RESULTS, RUNS, amp_dtype, device_banner, get_device

MODELS = [  # (row label, config prefix, preprocessing label)
    ("1", "U-Net (scratch)", "unet_raw", "none"),
    ("2", "U-Net (scratch)", "unet_prep", "glare removal + CLAHE"),
    ("3", "Attention U-Net (scratch)", "attunet_raw", "none"),
    ("4", "Attention U-Net (scratch, proposed)", "attunet_prep", "glare removal + CLAHE"),
    ("5", "U-Net, ResNet34 ImageNet encoder", None, None),
]
HEAD = ["iou_sclera", "iou_iris", "miou_fg", "dice_sclera", "dice_iris", "mdice_fg",
        "precision_sclera", "recall_sclera", "precision_iris", "recall_iris", "pixel_acc"]


def load_model(run_dir, device):
    ck = torch.load(run_dir / "best.pt", map_location=device, weights_only=False)
    cfg = ck["cfg"]
    m = build_model(cfg["model"], 3, cfg.get("base", 16), pretrained=False).to(device).to(memory_format=torch.channels_last)
    m.load_state_dict(ck["model"]); m.eval()
    return m, cfg, ck


@torch.inference_mode()
def predict(model, x, device, bs=32):
    preds = []
    for xb, _ in GPULoader(x, torch.zeros(len(x), 1, 1, dtype=torch.uint8), bs, device, shuffle=False, drop_last=False):
        with torch.autocast("cuda", dtype=amp_dtype()):
            preds.append(model(to_input(xb, device)).argmax(1).to(torch.uint8).cpu())
    return torch.cat(preds)


def per_image(pred, y, stems):
    m = metrics_from_counts(confusion_per_image(pred.long(), y.long()).numpy())
    df = pd.DataFrame(m); df.insert(0, "stem", stems)
    return df


def pp_all(pred):
    return torch.from_numpy(np.stack([postprocess(p) for p in pred.numpy()]))


def eval_run(cfg_name, seed, device, data_cache):
    run = RUNS / cfg_name / f"seed{seed}"
    model, cfg, ck = load_model(run, device)
    out = {}
    for split in ("val", "test"):
        key = (split, cfg["preprocessed"])
        if key not in data_cache:
            data_cache[key] = load_split(split, cfg["preprocessed"])
        x, y, stems = data_cache[key]
        pred = predict(model, x, device)
        pp = pp_all(pred)
        d0, d1 = per_image(pred, y, stems), per_image(pp, y, stems)
        if split == "val":
            (run / "val_summary.json").write_text(json.dumps(
                {"raw": {k: float(np.nanmean(d0[k])) for k in HEAD},
                 "pp": {k: float(np.nanmean(d1[k])) for k in HEAD}, "checkpoint_epoch": ck["epoch"]}, indent=1))
        else:
            d0.to_csv(run / "test_per_image.csv", index=False); d1.to_csv(run / "test_per_image_pp.csv", index=False)
            out["test_pred"] = pred
    print(f"{cfg_name} seed{seed}: epoch {ck['epoch']}, test mIoU_fg {np.nanmean(d0['miou_fg']):.4f} (pp {np.nanmean(d1['miou_fg']):.4f})", flush=True)
    return out


def fmt(mean, std, n):
    return f"{mean:.4f} ± {std:.4f}" if n > 1 else f"{mean:.4f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-existing", action="store_true")
    a = ap.parse_args()
    device = get_device()
    print(device_banner(device))
    choice_f = RESULTS / "model5_choice.json"
    m5 = json.loads(choice_f.read_text())["choice"] if choice_f.exists() else None
    rows_cfg = [(n, lab, c if c else m5, pre if pre else (None if m5 is None else ("glare removal + CLAHE" if m5.endswith("prep") else "none")))
                for n, lab, c, pre in MODELS]
    data_cache = {}
    finished = []
    for n, lab, cfg_name, pre in rows_cfg:
        if cfg_name is None:
            continue
        for seed in range(3):
            run = RUNS / cfg_name / f"seed{seed}"
            if not (run / "done.json").exists():
                continue
            if not (a.skip_existing and (run / "test_per_image.csv").exists() and (run / "val_summary.json").exists()):
                eval_run(cfg_name, seed, device, data_cache)
            finished.append((n, lab, cfg_name, pre, seed))

    # ---------- ablation table ----------
    recs = []
    for n, lab, cfg_name, pre in rows_cfg:
        seeds = [s for (nn, _, c, _, s) in finished if nn == n]
        if not seeds:
            continue
        for variant, fname in (("without", "test_per_image.csv"), ("with", "test_per_image_pp.csv")):
            per_seed = [pd.read_csv(RUNS / cfg_name / f"seed{s}" / fname)[HEAD].mean(skipna=True) for s in seeds]
            P = pd.DataFrame(per_seed)
            rec = {"row": n, "model": lab, "config": cfg_name, "preprocessing": pre, "postprocessing": variant,
                   "n_seeds": len(seeds), "seeds": " ".join(map(str, seeds))}
            for k in HEAD:
                rec[f"{k}_mean"] = P[k].mean(); rec[f"{k}_std"] = P[k].std(ddof=1) if len(seeds) > 1 else 0.0
            vals = [json.loads((RUNS / cfg_name / f"seed{s}" / "val_summary.json").read_text())["raw" if variant == "without" else "pp"]["miou_fg"] for s in seeds]
            rec["val_miou_fg_mean"] = float(np.mean(vals))
            recs.append(rec)
    df = pd.DataFrame(recs)
    RESULTS.mkdir(exist_ok=True)
    df.to_csv(RESULTS / "ablation.csv", index=False)

    main_df = df[df.postprocessing == "without"]
    lines = ["# Ablation on the UBIPr test split (generated by scripts/evaluate.py from results/ablation.csv)", "",
             f"Test split: 39 subjects, 1,560 images, never used for any choice. Mean ± std over seeds (std with ddof=1). "
             f"Checkpoint = best validation foreground mIoU. No post-processing in this table.", "",
             "| # | Model | Preprocessing | Seeds | Sclera IoU | Iris IoU | mIoU (fg) | Sclera Dice | Iris Dice | mean Dice (fg) | Val mIoU |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    for _, r in main_df.iterrows():
        f = lambda k: fmt(r[f"{k}_mean"], r[f"{k}_std"], r.n_seeds)
        lines.append(f"| {r.row} | {r.model} | {r.preprocessing} | {r.n_seeds} | {f('iou_sclera')} | {f('iou_iris')} | "
                     f"{f('miou_fg')} | {f('dice_sclera')} | {f('dice_iris')} | {f('mdice_fg')} | {r.val_miou_fg_mean:.4f} |")
    lines += ["", "Precision / recall (test, mean over seeds):", "",
              "| # | Sclera precision | Sclera recall | Iris precision | Iris recall |", "|---|---|---|---|---|"]
    for _, r in main_df.iterrows():
        f = lambda k: fmt(r[f"{k}_mean"], r[f"{k}_std"], r.n_seeds)
        lines.append(f"| {r.row} | {f('precision_sclera')} | {f('recall_sclera')} | {f('precision_iris')} | {f('recall_iris')} |")
    lines += ["", "Appendix - pixel accuracy (dominated by background, not a headline metric):", "",
              "| # | Pixel accuracy |", "|---|---|"]
    for _, r in main_df.iterrows():
        lines.append(f"| {r.row} | {fmt(r['pixel_acc_mean'], r['pixel_acc_std'], r.n_seeds)} |")
    (RESULTS / "ablation.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))

    # ---------- best model: by VALIDATION mIoU (mean over seeds) ----------
    best_row = main_df.sort_values("val_miou_fg_mean", ascending=False).iloc[0]
    cfg_best = best_row.config
    seeds = [s for (nn, _, c, _, s) in finished if c == cfg_best]
    vals = {s: json.loads((RUNS / cfg_best / f"seed{s}" / "val_summary.json").read_text()) for s in seeds}
    seed_best = max(seeds, key=lambda s: vals[s]["raw"]["miou_fg"])
    pp_val_gain = float(np.mean([vals[s]["pp"]["miou_fg"] - vals[s]["raw"]["miou_fg"] for s in seeds]))
    use_pp = pp_val_gain > 0
    best = {"config": cfg_best, "seed": int(seed_best), "row": best_row.row, "model": best_row.model,
            "val_miou_fg_mean_over_seeds": float(best_row.val_miou_fg_mean),
            "val_miou_fg_best_seed": vals[seed_best]["raw"]["miou_fg"],
            "postprocessing_val_gain_miou": pp_val_gain, "use_postprocessing": bool(use_pp),
            "checkpoint": str((RUNS / cfg_best / f"seed{seed_best}" / "best.pt").relative_to(RUNS.parent)).replace("\\", "/")}
    (RESULTS / "best_model.json").write_text(json.dumps(best, indent=1))
    print("best model (by validation):", best)

    # ---------- post-processing report ----------
    pl = ["# Post-processing: with vs without (generated by scripts/evaluate.py)", "",
          "Decision is made on the VALIDATION split; test numbers are reported for both.", "",
          "| # | Config | Val mIoU without | Val mIoU with | Test mIoU without | Test mIoU with | Test sclera IoU without -> with | Test iris IoU without -> with | Test sclera recall without -> with |",
          "|---|---|---|---|---|---|---|---|---|"]
    for n in df.row.unique():
        a0 = df[(df.row == n) & (df.postprocessing == "without")].iloc[0]; a1 = df[(df.row == n) & (df.postprocessing == "with")].iloc[0]
        pl.append(f"| {n} | {a0.config} | {a0.val_miou_fg_mean:.4f} | {a1.val_miou_fg_mean:.4f} | {a0.miou_fg_mean:.4f} | {a1.miou_fg_mean:.4f} | "
                  f"{a0.iou_sclera_mean:.4f} -> {a1.iou_sclera_mean:.4f} | {a0.iou_iris_mean:.4f} -> {a1.iou_iris_mean:.4f} | "
                  f"{a0.recall_sclera_mean:.4f} -> {a1.recall_sclera_mean:.4f} |")
    pl += ["", f"Best model ({cfg_best}): mean validation gain from post-processing = {pp_val_gain:+.4f} mIoU -> "
           f"post-processing is **{'ON' if use_pp else 'OFF'}** in the app and downstream measurements."]
    (RESULTS / "postprocessing.md").write_text("\n".join(pl) + "\n", encoding="utf-8")
    print("\n".join(pl))

    # ---------- predictions of the best run (for figures / downstream) ----------
    model, cfg, _ = load_model(RUNS / cfg_best / f"seed{seed_best}", device)
    x, y, stems = load_split("test", cfg["preprocessed"])
    pred = predict(model, x, device)
    np.save(CACHE / "pred_test_best.npy", pred.numpy())
    np.save(CACHE / "pred_test_best_pp.npy", pp_all(pred).numpy())

    # ---------- MASD cross-dataset (sclera only) ----------
    p = cache_paths("masd")
    xm = torch.from_numpy(np.load(p["prep" if cfg["preprocessed"] else "img"]))
    ym = torch.from_numpy(np.load(p["mask"]))
    pm = predict(model, xm, device)
    if use_pp:
        pm = pp_all(pm)
    pm_s = (pm == 1).to(torch.uint8)  # sclera vs rest
    d = per_image(pm_s, ym, p["stems"].read_text().split())
    iris_frac = float((pm == 2).float().mean())
    d[["stem", "iou_sclera", "dice_sclera", "precision_sclera", "recall_sclera"]].to_csv(RESULTS / "masd_per_image.csv", index=False)
    # UBIPr test sclera for the same run, for context
    ut = pd.read_csv(RUNS / cfg_best / f"seed{seed_best}" / ("test_per_image_pp.csv" if use_pp else "test_per_image.csv"))
    ml = ["# Cross-dataset check: best UBIPr model on MASD (sclera only; generated by scripts/evaluate.py)", "",
          f"Model: {cfg_best} seed {seed_best}, post-processing {'on' if use_pp else 'off'}. MASD images: {len(d)} "
          "(never used for training or any choice). Only the sclera can be scored: MASD masks are binary sclera masks. "
          "Predicted iris counts as 'not sclera'.", "",
          "| Dataset | Sclera IoU | Sclera Dice | Sclera precision | Sclera recall |", "|---|---|---|---|---|",
          f"| UBIPr test (same model) | {ut.iou_sclera.mean():.4f} | {ut.dice_sclera.mean():.4f} | {ut.precision_sclera.mean():.4f} | {ut.recall_sclera.mean():.4f} |",
          f"| MASD (all usable pairs) | {d.iou_sclera.mean():.4f} | {d.dice_sclera.mean():.4f} | {d.precision_sclera.mean():.4f} | {d.recall_sclera.mean():.4f} |",
          "", f"- MASD images with sclera IoU < 0.5: {(d.iou_sclera < 0.5).sum()} of {len(d)}; median IoU {d.iou_sclera.median():.4f}.",
          f"- Fraction of MASD pixels predicted as iris: {100*iris_frac:.2f} %.",
          "- Why lower is expected: MASD images are close-up eye photos (iris and sclera fill much of the frame) while UBIPr "
          "images are periocular crops captured at 4-8 m with the eye occupying ~2.5 % of the frame; also different cameras, "
          "lighting and annotation protocol."]
    (RESULTS / "masd_cross_dataset.md").write_text("\n".join(ml) + "\n", encoding="utf-8")
    print("\n".join(ml))


if __name__ == "__main__":
    main()
