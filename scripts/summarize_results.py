"""Collect machine-readable summaries from the run logs and result files (no numbers typed by hand).
Writes results/gpu_speed.csv, training_summary.json, split_summary.json, masd_summary.json, redness_summary.json,
postprocessing_summary.json."""
import json
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
import yaml

from src.utils import DATA, RESULTS, ROOT, RUNS


def main():
    # ---------- GPU speed ----------
    rows = []
    for cfg_f in sorted((ROOT / "configs").glob("*.yaml")):
        cfg = yaml.safe_load(cfg_f.read_text())
        for s in range(3):
            run = RUNS / cfg["name"] / f"seed{s}"
            if not (run / "done.json").exists():
                continue
            L = pd.read_csv(run / "log.csv")
            W = L[L.epoch > L.epoch.min()] if len(L) > 1 else L  # drop the warm-up epoch (cudnn autotune)
            rows.append({"config": cfg["name"], "model": cfg["model"], "seed": s, "batch_size": cfg["batch"],
                         "epochs_run": len(L), "best_epoch": int(L.val_miou_fg.idxmax()) if len(L) else None,
                         "train_img_per_s": W.train_img_per_s.mean(), "epoch_time_s": W.epoch_time_s.mean(),
                         "peak_mem_mib": L.peak_mem_mib.max(), "gpu_util_pct": W.gpu_util.mean(),
                         "gpu_temp_c": W.gpu_temp.mean(), "sm_clock_mhz": W.sm_clock.mean(), "power_w": W.power_w.mean(),
                         "train_time_min": L.epoch_time_s.sum() / 60})
    G = pd.DataFrame(rows)
    if len(G):
        agg = G.groupby(["config", "model", "batch_size"], as_index=False).agg(
            runs=("seed", "count"), epochs_run_mean=("epochs_run", "mean"), train_img_per_s=("train_img_per_s", "mean"),
            epoch_time_s=("epoch_time_s", "mean"), peak_mem_mib=("peak_mem_mib", "max"), gpu_util_pct=("gpu_util_pct", "mean"),
            gpu_temp_c=("gpu_temp_c", "mean"), sm_clock_mhz=("sm_clock_mhz", "mean"), train_time_min_total=("train_time_min", "sum"))
        agg.round(2).to_csv(RESULTS / "gpu_speed.csv", index=False)
        G.round(3).to_csv(RESULTS / "gpu_speed_per_run.csv", index=False)
        gpu = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"], capture_output=True, text=True).stdout.strip()
        (RESULTS / "training_summary.json").write_text(json.dumps({
            "gpu": gpu, "runs_finished": int(len(G)), "batch_size": int(G.batch_size.iloc[0]),
            "total_training_time_h": float(G.train_time_min.sum() / 60),
            "mean_train_img_per_s": float(G.train_img_per_s.mean()), "mixed_precision": "bfloat16 autocast",
            "max_epochs": int(yaml.safe_load((ROOT / "configs" / "unet_raw.yaml").read_text())["epochs"])}, indent=1))
        print(agg.round(2).to_string())

    # ---------- splits ----------
    sp = {}
    for split in ("train", "val", "test"):
        st = (DATA / "splits" / f"{split}.txt").read_text().split()
        sp[split] = {"images": len(st), "subjects": len({x.split("_")[0] for x in st})}
    (RESULTS / "split_summary.json").write_text(json.dumps(sp, indent=1))

    # ---------- MASD ----------
    f = RESULTS / "masd_per_image.csv"
    if f.exists():
        d = pd.read_csv(f)
        best = json.loads((RESULTS / "best_model.json").read_text())
        ut = pd.read_csv(RUNS / best["config"] / f"seed{best['seed']}" /
                         ("test_per_image_pp.csv" if best["use_postprocessing"] else "test_per_image.csv"))
        (RESULTS / "masd_summary.json").write_text(json.dumps({
            "n_images": int(len(d)), "sclera_iou": float(d.iou_sclera.mean()), "sclera_dice": float(d.dice_sclera.mean()),
            "sclera_precision": float(d.precision_sclera.mean()), "sclera_recall": float(d.recall_sclera.mean()),
            "sclera_iou_median": float(d.iou_sclera.median()),
            "ubipr_test_sclera_iou": float(ut.iou_sclera.mean()), "ubipr_test_sclera_dice": float(ut.dice_sclera.mean())}, indent=1))

    # ---------- redness ----------
    f = RESULTS / "redness_test.csv"
    if f.exists():
        R = pd.read_csv(f).dropna()
        out = {"n_images": int(len(R))}
        for k in ("sri", "a", "b"):
            out[k] = {"gt_mean": float(R[f"{k}_gt"].mean()), "pred_mean": float(R[f"{k}_pred"].mean()),
                      "pearson_r": float(np.corrcoef(R[f"{k}_gt"], R[f"{k}_pred"])[0, 1]),
                      "mae": float((R[f"{k}_gt"] - R[f"{k}_pred"]).abs().mean())}
        (RESULTS / "redness_summary.json").write_text(json.dumps(out, indent=1))

    # ---------- post-processing ----------
    f = RESULTS / "ablation.csv"
    if f.exists():
        A = pd.read_csv(f)
        out = []
        for row in A.row.unique():
            a0 = A[(A.row == row) & (A.postprocessing == "without")].iloc[0]; a1 = A[(A.row == row) & (A.postprocessing == "with")].iloc[0]
            out.append({"row": str(row), "config": a0.config, "val_miou_without": a0.val_miou_fg_mean, "val_miou_with": a1.val_miou_fg_mean,
                        "test_miou_without": a0.miou_fg_mean, "test_miou_with": a1.miou_fg_mean,
                        "test_sclera_iou_without": a0.iou_sclera_mean, "test_sclera_iou_with": a1.iou_sclera_mean,
                        "test_iris_iou_without": a0.iou_iris_mean, "test_iris_iou_with": a1.iou_iris_mean})
        (RESULTS / "postprocessing_summary.json").write_text(json.dumps(out, indent=1))
    print("summaries written")


if __name__ == "__main__":
    main()
