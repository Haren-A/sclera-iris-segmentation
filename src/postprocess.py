"""Per-class post-processing of a predicted class map (H,W) uint8 {0,1,2}.

Iris  : keep the largest connected component; fill holes smaller than HOLE_MAX px (the pupil, ~100 px at
        288x416, is labelled background in the GT and is NOT filled).
Sclera: keep the two largest components (the iris usually splits the sclera into two patches); drop the
        second if it is under 10 % of the first; fill small holes.
Removed pixels become background. Holes are only filled where the prediction is background.
"""
import cv2
import numpy as np

HOLE_MAX = 20


def _keep_largest(mask: np.ndarray, k: int, min_rel_second: float = 0.0) -> np.ndarray:
    n, lab, st, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    if n <= 1:
        return mask.astype(bool)
    areas = st[1:, cv2.CC_STAT_AREA]
    order = np.argsort(areas)[::-1][:k] + 1
    keep = [order[0]]
    for o in order[1:]:
        if st[o, cv2.CC_STAT_AREA] >= min_rel_second * st[order[0], cv2.CC_STAT_AREA]:
            keep.append(o)
    return np.isin(lab, keep)


def _small_holes(mask: np.ndarray, max_area: int) -> np.ndarray:
    inv = (~mask).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(inv, connectivity=4)
    h, w = mask.shape
    holes = np.zeros_like(mask)
    for i in range(1, n):
        x, y, bw, bh, a = st[i]
        touches = x == 0 or y == 0 or x + bw == w or y + bh == h
        if not touches and a <= max_area:
            holes |= lab == i
    return holes


def postprocess(pred: np.ndarray, hole_max: int = HOLE_MAX) -> np.ndarray:
    out = np.zeros_like(pred)
    iris = _keep_largest(pred == 2, 1)
    sclera = _keep_largest(pred == 1, 2, min_rel_second=0.10)
    out[sclera] = 1
    out[iris] = 2
    for c, m in ((2, iris), (1, sclera)):
        if m.any():
            holes = _small_holes(m, hole_max) & (out == 0)
            out[holes] = c
    return out
