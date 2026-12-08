"""Deterministic preprocessing shared by training, evaluation and the app.

- fit_to_aspect / resize_pair: pad to the training aspect ratio (no squashing), then resize.
  Images: INTER_AREA; masks: INTER_NEAREST only, never scaled.
- glare_mask / remove_glare: strict three-part glare rule + Telea inpainting.
- clahe_rgb: CLAHE on L of LAB.
All functions take/return RGB uint8.
"""
from __future__ import annotations

import cv2
import numpy as np

TRAIN_H, TRAIN_W = 288, 416  # chosen from the audit: median W/H = 1.45 (416/288 = 1.444); both /32

# UBIPr raw mask values -> class IDs (verified on overlays, see results/data_audit.md)
UBIPR_VALUE_TO_CLASS = {0: 0, 85: 2, 170: 1, 255: 0}  # 85 iris, 170 sclera, 255 eyebrow -> background

# Glare thresholds (final values; see DECISIONS.md)
GLARE = dict(gray_min=240, v_min=0.97, s_max=0.05, tophat_ksize=7, tophat_min=60,
             max_blob_frac=0.003, dilate_px=2, inpaint_radius=3)
CLAHE = dict(clip=2.0, tiles=8)


def pad_to_aspect(img: np.ndarray, aspect: float = TRAIN_W / TRAIN_H, is_mask: bool = False):
    """Pad (never crop, never stretch) so that W/H == aspect. Returns padded array and (top, bottom, left, right)."""
    h, w = img.shape[:2]
    if abs(w / h - aspect) < 1e-3:
        return img, (0, 0, 0, 0)
    if w / h < aspect:  # too narrow: pad left/right
        nw = int(round(h * aspect)); d = nw - w; pads = (0, 0, d // 2, d - d // 2)
    else:  # too wide: pad top/bottom
        nh = int(round(w / aspect)); d = nh - h; pads = (d // 2, d - d // 2, 0, 0)
    border = cv2.BORDER_CONSTANT if is_mask else cv2.BORDER_REPLICATE
    out = cv2.copyMakeBorder(img, *pads, border, value=0)
    return out, pads


def resize_image(img: np.ndarray, h: int = TRAIN_H, w: int = TRAIN_W) -> np.ndarray:
    img, _ = pad_to_aspect(img, w / h)
    interp = cv2.INTER_AREA if img.shape[0] > h else cv2.INTER_LINEAR
    return cv2.resize(img, (w, h), interpolation=interp)


def resize_mask(mask: np.ndarray, h: int = TRAIN_H, w: int = TRAIN_W) -> np.ndarray:
    mask, _ = pad_to_aspect(mask, w / h, is_mask=True)
    return cv2.resize(mask, (w, h), interpolation=cv2.INTER_NEAREST)


def ubipr_mask_to_classes(raw: np.ndarray) -> np.ndarray:
    if raw.ndim == 3:
        raw = raw[..., 0]
    out = np.zeros(raw.shape, np.uint8)
    for v, c in UBIPR_VALUE_TO_CLASS.items():
        out[raw == v] = c
    unknown = ~np.isin(raw, list(UBIPR_VALUE_TO_CLASS))
    if unknown.any():
        raise ValueError(f"unexpected mask values {np.unique(raw[unknown])}")
    return out


def glare_mask(rgb: np.ndarray, p: dict = GLARE) -> np.ndarray:
    """Pixel is glare only if ALL hold: near-saturated; locally brighter (white top-hat); in a small blob."""
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    v = hsv[..., 2].astype(np.float32) / 255.0
    s = hsv[..., 1].astype(np.float32) / 255.0
    saturated = (gray >= p["gray_min"]) | ((v >= p["v_min"]) & (s <= p["s_max"]))
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (p["tophat_ksize"], p["tophat_ksize"]))
    tophat = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, k)
    cand = (saturated & (tophat >= p["tophat_min"])).astype(np.uint8)
    if not cand.any():
        return cand.astype(bool)
    n, lab, st, _ = cv2.connectedComponentsWithStats(cand, 8)
    max_area = p["max_blob_frac"] * gray.size
    keep = np.zeros(n, bool)
    keep[1:] = st[1:, cv2.CC_STAT_AREA] <= max_area
    m = keep[lab].astype(np.uint8)
    if p["dilate_px"] > 0 and m.any():
        d = 2 * p["dilate_px"] + 1
        m = cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (d, d)))
    return m.astype(bool)


def remove_glare(rgb: np.ndarray, p: dict = GLARE):
    m = glare_mask(rgb, p)
    if not m.any():
        return rgb.copy(), m
    out = cv2.inpaint(rgb, m.astype(np.uint8) * 255, p["inpaint_radius"], cv2.INPAINT_TELEA)
    return out, m


def clahe_rgb(rgb: np.ndarray, p: dict = CLAHE) -> np.ndarray:
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
    cl = cv2.createCLAHE(clipLimit=p["clip"], tileGridSize=(p["tiles"], p["tiles"]))
    lab[..., 0] = cl.apply(lab[..., 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)


def preprocess(rgb: np.ndarray, glare: bool = True, clahe: bool = True):
    """Returns (processed_rgb, glare_mask). Input is the resized original RGB."""
    m = np.zeros(rgb.shape[:2], bool)
    out = rgb
    if glare:
        out, m = remove_glare(out)
    if clahe:
        out = clahe_rgb(out)
    return out, m
