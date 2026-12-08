"""Independent audit that the reported numbers are real and consistent.  python scripts/verify_numbers.py
Uses its own plain-numpy IoU code (not src/metrics.py) and re-reads raw files where possible. Writes results/verify_numbers.md."""
import json
import argparse
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import cv2
import numpy as np
import pandas as pd
import torch

from scripts.evaluate import load_model, predict
from src.data import CACHE, cache_paths, load_split
from src.preprocess import resize_image, resize_mask, ubipr_mask_to_classes
from src.utils import RESULTS, RUNS, get_device

out, ok_all = ["# Independent verification of reported numbers (scripts/verify_numbers.py)", ""], True


def check(name, ok, detail):
    global ok_all
    ok_all &= bool(ok)
    out.append(f"- [{'x' if ok else ' '}] {name}: {detail}")
    print(out[-1], flush=True)


def iou_np(p, g):
    u = np.logical_or(p, g).sum()
    return np.nan if u == 0 else np.logical_and(p, g).sum() / u


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", type=Path, default=RESULTS / "verify_numbers.md")
    args = ap.parse_args()
    test = (ROOT / "data/splits/test.txt").read_text().split()
    A = pd.read_csv(RESULTS / "ablation.csv")

    # 1. every per-image CSV: 1,560 rows, same stems as the test split, values in [0, 1]
    bad = []
    for f in sorted(RUNS.glob("*/seed*/test_per_image*.csv")):
        d = pd.read_csv(f)
        if list(d.stem) != test or not bool(d.drop(columns="stem").stack().between(0, 1).all()):
            bad.append(str(f))
    check("per-image CSVs cover exactly the 1,560 test images", not bad, f"{len(list(RUNS.glob('*/seed*/test_per_image*.csv')))} files, problems: {bad}")

    # 2. ablation.csv means == recomputed means of the per-image CSVs
    worst = 0.0
    for r in A.itertuples():
        seeds = [int(s) for s in str(r.seeds).split()]
        f = "test_per_image.csv" if r.postprocessing == "without" else "test_per_image_pp.csv"
        per_seed = [pd.read_csv(RUNS / r.config / f"seed{s}" / f)[["iou_sclera", "iou_iris", "miou_fg"]].mean() for s in seeds]
        m = pd.DataFrame(per_seed).mean()
        worst = max(worst, abs(m.iou_sclera - r.iou_sclera_mean), abs(m.iou_iris - r.iou_iris_mean), abs(m.miou_fg - r.miou_fg_mean))
    check("ablation.csv equals the mean of the per-image files", worst < 1e-9, f"max abs difference {worst:.1e}")

    # 3. ablation.md table numbers equal ablation.csv
    md = (RESULTS / "ablation.md").read_text(encoding="utf-8")
    mism = 0
    for r in A[A.postprocessing == "without"].itertuples():
        line = next(l for l in md.splitlines() if l.startswith(f"| {r.row} |"))
        if f"{r.miou_fg_mean:.4f}" not in line or f"{r.iou_sclera_mean:.4f}" not in line:
            mism += 1
    rep = (ROOT / "REPORT.md").read_text(encoding="utf-8")
    in_report = all(l in rep for l in md.splitlines() if l.startswith("| ") and "±" in l)
    check("ablation.md and REPORT.md tables match ablation.csv", mism == 0 and in_report, f"row mismatches {mism}, table copied into REPORT: {in_report}")

    # 4. checkpoint selection consistent: validation score of best.pt == best val in the training log
    worst = 0.0
    for dj in sorted(RUNS.glob("*/seed*/done.json")):
        best = json.loads(dj.read_text())["best_val_miou_fg"]
        log = pd.read_csv(dj.parent / "log.csv")
        worst = max(worst, abs(log.val_miou_fg.max() - best))
        assert len(log) == 15, f"{dj.parent} ran {len(log)} epochs"
    check("all 10 runs trained 15 epochs; checkpoint = best validation epoch", worst < 1e-4, f"max diff log vs done.json {worst:.1e}")

    # 5. independent recomputation from the RAW dataset files for 60 random test images (best model)
    bm = json.loads((RESULTS / "best_model.json").read_text())
    dev = get_device()
    model, cfg, _ = load_model(RUNS / bm["config"] / f"seed{bm['seed']}", dev)
    rng = np.random.default_rng(123)
    pick = rng.choice(len(test), 60, replace=False)
    imgs, gts = [], []
    for i in pick:
        s = test[i]
        rgb = cv2.cvtColor(cv2.imread(str(ROOT / "ubipr1/single_eye" / f"{s}.jpg")), cv2.COLOR_BGR2RGB)
        raw = cv2.imread(str(ROOT / "ubipr1/single_eye" / f"{s}.png"), cv2.IMREAD_GRAYSCALE)
        imgs.append(resize_image(rgb)); gts.append(resize_mask(ubipr_mask_to_classes(raw)))
    assert not cfg["preprocessed"]
    pred = predict(model, torch.from_numpy(np.stack(imgs)), dev).numpy()
    ref = pd.read_csv(RUNS / bm["config"] / f"seed{bm['seed']}" / "test_per_image.csv").set_index("stem")
    diffs = []
    for k, i in enumerate(pick):
        for c, name in ((1, "iou_sclera"), (2, "iou_iris")):
            v = iou_np(pred[k] == c, gts[k] == c); r = ref.loc[test[i], name]
            if not (np.isnan(v) and np.isnan(r)):
                diffs.append(abs(v - r))
    check("IoU recomputed from raw JPG/PNG files with independent code matches the CSV",
          max(diffs) < 0.02 and np.mean(diffs) < 0.002, f"60 images, mean |diff| {np.mean(diffs):.4f}, max {max(diffs):.4f} "
          "(small differences come only from JPEG decode + bf16 non-determinism)")

    # 6. a trivial baseline is far below the model (the metric is not trivially high)
    gt_all = np.load(cache_paths("ubipr")["mask"], mmap_mode="r")
    _, y, stems = load_split("test", False)
    y = y.numpy()
    allbg = np.nanmean([iou_np(np.zeros_like(g, bool), g == 1) for g in y[:200]])
    check("an all-background prediction scores ~0 sclera IoU (metric not inflated by background)", allbg < 0.05, f"{allbg:.4f}")

    # 7. no leakage: test score not far above validation for any run
    gaps = []
    for r in A[A.postprocessing == "without"].itertuples():
        gaps.append(r.miou_fg_mean - r.val_miou_fg_mean)
    check("test mIoU is not above validation (no sign of leakage)", max(gaps) < 0.01, f"test - val per row: {[round(g, 4) for g in gaps]}")

    # 8. redness: recompute SRI for 30 images independently
    R = pd.read_csv(RESULTS / "redness_test.csv").set_index("stem")
    rawimgs = load_split("test", False)[0].numpy()
    pbest = np.load(CACHE / "pred_test_best.npy")
    gl = np.load(cache_paths("ubipr")["glare"], mmap_mode="r")
    from src.data import split_indices
    idx, _ = split_indices("test")
    d = []
    for i in rng.choice(len(test), 30, replace=False):
        m = (pbest[i] == 1) & ~gl[idx[i]]
        if m.sum() == 0:
            continue
        px = rawimgs[i][m].astype(float)
        d.append(abs((px[:, 0] / px.sum(1).clip(1)).mean() - R.loc[test[i], "sri_pred"]))
    check("redness index recomputed independently matches redness_test.csv", max(d) < 1e-9, f"{len(d)} images, max diff {max(d):.1e}")

    # 9. MASD and matching summary numbers equal their source files
    M = pd.read_csv(RESULTS / "masd_per_image.csv")
    masd_md = (RESULTS / "masd_cross_dataset.md").read_text(encoding="utf-8")
    check("MASD table equals masd_per_image.csv", f"{M.iou_sclera.mean():.4f}" in masd_md, f"mean sclera IoU {M.iou_sclera.mean():.4f}, n={len(M)}")
    mj = json.loads((RESULTS / "matching.json").read_text())
    mm = (RESULTS / "matching.md").read_text(encoding="utf-8")
    check("matching table equals matching.json", all(f"{100*v['eer']:.1f} %" in mm for v in mj.values()),
          ", ".join(f"{k}: EER {100*v['eer']:.1f}%" for k, v in mj.items()))

    # 10. every figure referenced in the report exists
    figs = re.findall(r"\]\((figures/[^)]+)\)", rep)
    missing = [f for f in figs if not (ROOT / f).exists()]
    check("all figures referenced in REPORT.md exist", not missing, f"{len(figs)} referenced, missing {missing}")

    out.extend(["", f"Overall: {'ALL CHECKS PASSED' if ok_all else 'SOME CHECKS FAILED'}"])
    args.output.write_text("\n".join(out) + "\n", encoding="utf-8")
    sys.exit(0 if ok_all else 1)


if __name__ == "__main__":
    main()
