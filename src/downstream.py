"""Downstream measurements shared by scripts/downstream.py and the app."""
from __future__ import annotations

import cv2
import numpy as np

from src.preprocess import TRAIN_H, TRAIN_W


def redness(rgb_original: np.ndarray, sclera: np.ndarray, glare: np.ndarray | None = None,
            *, valid: np.ndarray | None = None, min_pixels: int = 1) -> dict:
    """Indicators over sclera pixels of the ORIGINAL (not enhanced) resized RGB image, glare excluded.
    SRI = mean R/(R+G+B); a* and b* from CIELAB (OpenCV 8-bit: a* = a - 128, b* = b - 128)."""
    m = sclera.astype(bool)
    if valid is not None:
        m &= valid.astype(bool)
    if glare is not None:
        m &= ~glare.astype(bool)
    n = int(m.sum())
    if n < max(1, min_pixels):
        return {"sri": float("nan"), "a_star": float("nan"), "b_star": float("nan"), "n_pixels": n}
    px = rgb_original[m].astype(np.float64)
    sri = float(np.mean(px[:, 0] / np.clip(px.sum(1), 1, None)))
    lab = cv2.cvtColor(rgb_original, cv2.COLOR_RGB2LAB)[m].astype(np.float64)
    return {"sri": sri, "a_star": float(lab[:, 1].mean() - 128), "b_star": float(lab[:, 2].mean() - 128), "n_pixels": n}


def mask_to_original(mask: np.ndarray, orig_h: int, orig_w: int) -> np.ndarray:
    """Invert pad_to_aspect + resize: (TRAIN_H, TRAIN_W) class map -> (orig_h, orig_w), nearest neighbour."""
    aspect = TRAIN_W / TRAIN_H
    if abs(orig_w / orig_h - aspect) < 1e-3:
        pads = (0, 0, 0, 0); ph, pw = orig_h, orig_w
    elif orig_w / orig_h < aspect:
        pw = int(round(orig_h * aspect)); d = pw - orig_w; pads = (0, 0, d // 2, d - d // 2); ph = orig_h
    else:
        ph = int(round(orig_w / aspect)); d = ph - orig_h; pads = (d // 2, d - d // 2, 0, 0); pw = orig_w
    big = cv2.resize(mask, (pw, ph), interpolation=cv2.INTER_NEAREST)
    t, b, l, r = pads
    return big[t:ph - b, l:pw - r]


def iris_crop(rgb: np.ndarray, iris: np.ndarray, size: int | None = None, margin: float = 0.08):
    """Crop the iris bounding box (+margin), black out non-iris pixels. Returns crop (or None if no iris)."""
    ys, xs = np.nonzero(iris)
    if len(ys) == 0:
        return None
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    my, mx = int((y1 - y0) * margin), int((x1 - x0) * margin)
    y0, y1 = max(y0 - my, 0), min(y1 + my, rgb.shape[0]); x0, x1 = max(x0 - mx, 0), min(x1 + mx, rgb.shape[1])
    crop = rgb[y0:y1, x0:x1].copy()
    crop[~iris[y0:y1, x0:x1].astype(bool)] = 0
    if size:
        # square canvas, keep aspect
        h, w = crop.shape[:2]; s = max(h, w)
        canvas = np.zeros((s, s, 3), np.uint8)
        canvas[(s - h) // 2:(s - h) // 2 + h, (s - w) // 2:(s - w) // 2 + w] = crop
        crop = cv2.resize(canvas, (size, size), interpolation=cv2.INTER_AREA if s > size else cv2.INTER_LINEAR)
    return crop
