"""Phase 6 figures: qualitative grid, training curves, ablation bar chart, failure analysis.
Requires scripts/evaluate.py. Failure causes: measured cues are printed on the figure; the final one-line causes are
written after looking at the figure into results/failure_causes.json (if present they replace the cue text)."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.data import CACHE, cache_paths, split_indices
from src.utils import FIGURES, RESULTS, RUNS

COL = {1: (230, 159, 0), 2: (0, 114, 178)}  # sclera orange, iris blue (Okabe-Ito, colour-blind safe)
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})


def colour(mask):
    out = np.zeros(mask.shape + (3,), np.uint8)
    for c, v in COL.items():
        out[mask == c] = v
    return out


def overlay(rgb, mask, a=0.5):
    o = rgb.astype(np.float32).copy()
    for c, v in COL.items():
        m = mask == c
        o[m] = (1 - a) * o[m] + a * np.array(v)
    return o.astype(np.uint8)


def eye_box(*masks, pad=(28, 48)):
    m = np.zeros_like(masks[0], bool)
    for k in masks:
        m |= k > 0
    ys, xs = np.nonzero(m)
    if len(ys) == 0:
        return 0, 288, 0, 416
    cy, cx = (ys.min() + ys.max()) // 2, (xs.min() + xs.max()) // 2
    hh = max((ys.max() - ys.min()) // 2 + pad[0], 60); hw = max((xs.max() - xs.min()) // 2 + pad[1], 87)
    return max(cy - hh, 0), min(cy + hh, 288), max(cx - hw, 0), min(cx + hw, 416)


def load_test():
    idx, stems = split_indices("test")
    p = cache_paths("ubipr")
    order = np.argsort(idx)
    def take(key, shape, dt):
        a = np.empty((len(idx),) + shape, dt); a[order] = np.load(p[key], mmap_mode="r")[idx[order]]; return a
    return stems, take("img", (288, 416, 3), np.uint8), take("prep", (288, 416, 3), np.uint8), take("mask", (288, 416), np.uint8), \
        take("glare", (288, 416), bool)


def main():
    best = json.loads((RESULTS / "best_model.json").read_text())
    use_pp = best["use_postprocessing"]
    run = RUNS / best["config"] / f"seed{best['seed']}"
    df = pd.read_csv(run / ("test_per_image_pp.csv" if use_pp else "test_per_image.csv"))
    pred = np.load(CACHE / ("pred_test_best_pp.npy" if use_pp else "pred_test_best.npy"))
    stems, raw, prep, gt, glare = load_test()
    assert list(df.stem) == stems
    valid = df.miou_fg.notna().values
    order = np.argsort(df.miou_fg.values[valid]); vidx = np.nonzero(valid)[0][order]
    best_i, worst_i = vidx[-3:][::-1], vidx[:3]
    med_i = vidx[len(vidx) // 2 - 1: len(vidx) // 2 + 2]

    # ---------- qualitative grid ----------
    rows = [("best", i) for i in best_i] + [("median", i) for i in med_i] + [("worst", i) for i in worst_i]
    fig, axes = plt.subplots(len(rows), 5, figsize=(15, 2.25 * len(rows)))
    titles = ["(1) raw", "(2) glare removed + CLAHE", "(3) ground truth", "(4) prediction", "(5) overlay of prediction"]
    for r, (tag, i) in enumerate(rows):
        y0, y1, x0, x1 = eye_box(gt[i], pred[i])
        ims = [raw[i], prep[i], colour(gt[i]), colour(pred[i]), overlay(raw[i], pred[i])]
        for c, im in enumerate(ims):
            ax = axes[r, c]; ax.imshow(im[y0:y1, x0:x1]); ax.set_xticks([]); ax.set_yticks([])
            if r == 0: ax.set_title(titles[c], fontsize=10)
        axes[r, 0].set_ylabel(f"{tag}\n{stems[i]}\nmIoU {df.miou_fg[i]:.3f}", fontsize=8)
    fig.suptitle(f"Qualitative results, {best['model']} ({best['config']}, seed {best['seed']}), test split. "
                 "Orange = sclera, blue = iris. Crops around the eye.", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.98)); fig.savefig(FIGURES / "qualitative_grid.png", dpi=110); plt.close(fig)

    # ---------- failure analysis: 5 worst ----------
    causes_f = RESULTS / "failure_causes.json"
    causes = json.loads(causes_f.read_text()) if causes_f.exists() else {}
    lap_all = np.array([cv2.Laplacian(cv2.cvtColor(raw[i], cv2.COLOR_RGB2GRAY), cv2.CV_64F).var() for i in range(len(stems))])
    gt_eye = (gt > 0).sum((1, 2)); gt_iris = (gt == 2).sum((1, 2))
    cues = []
    fig, axes = plt.subplots(5, 4, figsize=(13, 12))
    for r, i in enumerate(vidx[:5]):
        cue = []
        if gt_eye[i] < np.percentile(gt_eye, 5): cue.append(f"little visible eye (GT eye area {gt_eye[i]} px, 5th pct)")
        if gt_iris[i] < np.percentile(gt_iris, 5): cue.append(f"small iris ({gt_iris[i]} px)")
        if lap_all[i] < np.percentile(lap_all, 10): cue.append(f"blur (Laplacian var {lap_all[i]:.0f}, <10th pct)")
        if glare[i].sum() > np.percentile(glare.sum((1, 2)), 90): cue.append(f"much glare ({glare[i].sum()} px)")
        cues.append({"stem": stems[i], "miou_fg": float(df.miou_fg[i]), "iou_sclera": float(df.iou_sclera[i]),
                     "iou_iris": float(df.iou_iris[i]), "cues": cue})
        y0, y1, x0, x1 = eye_box(gt[i], pred[i])
        for c, (im, t) in enumerate(((raw[i], "raw"), (colour(gt[i]), "ground truth"), (colour(pred[i]), "prediction"),
                                     (overlay(raw[i], pred[i]), "overlay"))):
            ax = axes[r, c]; ax.imshow(im[y0:y1, x0:x1]); ax.set_xticks([]); ax.set_yticks([])
            if r == 0: ax.set_title(t)
        text = causes.get(stems[i]) or ("; ".join(cue) if cue else "no automatic cue - see REPORT")
        axes[r, 0].set_ylabel(f"{stems[i]}\nmIoU {df.miou_fg[i]:.3f}", fontsize=8)
        axes[r, 1].set_xlabel(text, fontsize=8, loc="left")
    fig.suptitle("Five worst test images of the best model (lowest foreground mIoU)", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.98)); fig.savefig(FIGURES / "failures.png", dpi=105); plt.close(fig)
    (RESULTS / "failure_cues.json").write_text(json.dumps(cues, indent=1))

    # ---------- training curves ----------
    cfgs = ["unet_raw", "unet_prep", "attunet_raw", "attunet_prep", "resunet34_raw", "resunet34_prep"]
    colors = dict(zip(cfgs, ["#56B4E9", "#0072B2", "#E69F00", "#D55E00", "#009E73", "#009E73"]))
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.4))
    for c in cfgs:
        for s in range(3):
            f = RUNS / c / f"seed{s}" / "log.csv"
            if not f.exists() or not (RUNS / c / f"seed{s}" / "done.json").exists():
                continue
            L = pd.read_csv(f)
            kw = dict(color=colors[c], alpha=0.85 if s == 0 else 0.45, lw=1.4, label=c if s == 0 else None)
            axes[0].plot(L.epoch, L.train_loss, **kw); axes[1].plot(L.epoch, L.val_miou_fg, **kw)
    axes[0].set_title("Training loss (0.5 Dice + 0.5 CE)"); axes[1].set_title("Validation foreground mIoU")
    for a in axes: a.set_xlabel("epoch"); a.grid(alpha=0.3)
    axes[1].legend(fontsize=8)
    fig.tight_layout(); fig.savefig(FIGURES / "training_curves.png", dpi=110); plt.close(fig)

    # ---------- ablation bar chart ----------
    A = pd.read_csv(RESULTS / "ablation.csv"); A = A[A.postprocessing == "without"]
    fig, ax = plt.subplots(figsize=(9, 4.2))
    x = np.arange(len(A)); w = 0.26
    for k, (m, lab, col) in enumerate((("iou_sclera", "Sclera IoU", "#E69F00"), ("iou_iris", "Iris IoU", "#0072B2"), ("miou_fg", "mIoU (fg)", "#555555"))):
        ax.bar(x + (k - 1) * w, A[f"{m}_mean"], w, yerr=A[f"{m}_std"], capsize=3, color=col, label=lab)
    ax.set_xticks(x, [f"{r.row}: {r.config}" for _, r in A.iterrows()], rotation=0, fontsize=8)
    lo = max(0, (A[["iou_sclera_mean", "iou_iris_mean"]].min().min()) - 0.08)
    ax.set_ylim(lo, 1.0); ax.set_ylabel("test IoU (mean ± sd over seeds)"); ax.legend(ncol=3, fontsize=8, loc="upper left")
    ax.set_title("Ablation on the UBIPr test split (y-axis does not start at 0)"); ax.grid(axis="y", alpha=0.3)
    fig.tight_layout(); fig.savefig(FIGURES / "ablation_bars.png", dpi=120); plt.close(fig)
    print("figures written")


if __name__ == "__main__":
    main()
