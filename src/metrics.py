"""Per-image segmentation metrics on the GPU.

For each image and class: TP, FP, FN. IoU = TP/(TP+FP+FN), Dice = 2TP/(2TP+FP+FN),
Precision = TP/(TP+FP), Recall = TP/(TP+FN).
If a class is absent from both GT and prediction, the metric is undefined (NaN) for that image and is
excluded from the average (nanmean). If GT is empty but the class is predicted, IoU = Dice = 0.
Foreground mIoU per image = mean of the defined sclera and iris IoUs; the summary is the mean over images.
"""
from __future__ import annotations

import warnings

import numpy as np
import torch

from src.utils import CLASS_NAMES


@torch.no_grad()
def confusion_per_image(pred: torch.Tensor, target: torch.Tensor, n_classes=3) -> torch.Tensor:
    """pred, target: (N,H,W) int. Returns (N, C, 3) counts [TP, FP, FN]."""
    out = []
    for c in range(n_classes):
        p, t = pred == c, target == c
        tp = (p & t).flatten(1).sum(1); fp = (p & ~t).flatten(1).sum(1); fn = (~p & t).flatten(1).sum(1)
        out.append(torch.stack([tp, fp, fn], 1))
    return torch.stack(out, 1)


def metrics_from_counts(counts: np.ndarray) -> dict:
    """counts (N,C,3) -> dict of per-image arrays (N,) per metric/class, NaN when undefined."""
    counts = counts.astype(np.float64)
    tp, fp, fn = counts[..., 0], counts[..., 1], counts[..., 2]
    with np.errstate(invalid="ignore", divide="ignore"):
        iou = tp / (tp + fp + fn)
        dice = 2 * tp / (2 * tp + fp + fn)
        prec = tp / (tp + fp)
        rec = tp / (tp + fn)
    # precision undefined if nothing predicted: if GT also empty -> NaN; if GT non-empty -> 0 handled by recall.
    res = {}
    for c, name in enumerate(CLASS_NAMES):
        res[f"iou_{name}"] = iou[:, c]; res[f"dice_{name}"] = dice[:, c]
        res[f"precision_{name}"] = prec[:, c]; res[f"recall_{name}"] = rec[:, c]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # all-NaN rows -> NaN
        res["miou_fg"] = np.nanmean(iou[:, 1:3], 1)
        res["mdice_fg"] = np.nanmean(dice[:, 1:3], 1)
    # pixel accuracy (appendix only): every pixel is in exactly one GT class, so total = sum(TP + FN)
    res["pixel_acc"] = tp.sum(1) / (tp + fn).sum(1)
    return res


def summarize(per_image: dict) -> dict:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return {k: float(np.nanmean(v)) for k, v in per_image.items()}
