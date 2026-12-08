"""Phase 3 check: figures/glare_debug.png (original | glare mask with GT sclera outline | glare removed + CLAHE).
Also counts, over a sample of training images, how many glare pixels fall on ground-truth sclera."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.preprocess import GLARE, clahe_rgb, remove_glare, resize_image, resize_mask, ubipr_mask_to_classes
from src.utils import DATA, FIGURES, RESULTS, ROOT

UBIPR = ROOT / "ubipr1" / "single_eye"


from src.data import cache_paths
_P = cache_paths("ubipr")
_X = np.load(_P["img"], mmap_mode="r"); _M = np.load(_P["mask"], mmap_mode="r")
_POS = {s: i for i, s in enumerate(_P["stems"].read_text().split())}


def load(stem):
    """Resized original RGB + class mask from the cache built by prepare_data.py --stage raw."""
    i = _POS[stem]
    return np.ascontiguousarray(_X[i]), np.ascontiguousarray(_M[i])


def main(n_fig=24, n_stat=600):
    stems = (DATA / "splits" / "train.txt").read_text().split()
    rng = np.random.default_rng(1)
    pick = rng.choice(len(stems), n_stat, replace=False)
    on_sclera = on_iris = total = sclera_px = n_with = 0
    worst = []
    for i in pick:
        rgb, m = load(stems[i])
        _, g = remove_glare(rgb)
        total += g.sum(); on_sclera += (g & (m == 1)).sum(); on_iris += (g & (m == 2)).sum(); sclera_px += (m == 1).sum()
        n_with += g.any()
        worst.append(((g & (m == 1)).sum() / max((m == 1).sum(), 1), stems[i]))
    worst.sort(reverse=True)
    lines = [f"glare check on {n_stat} random training images (288x416), params {GLARE}:",
             f"- images with any glare pixel: {n_with}",
             f"- glare pixels total: {total}, on GT sclera: {on_sclera} ({100*on_sclera/max(total,1):.1f}% of glare), on GT iris: {on_iris}",
             f"- fraction of all GT sclera pixels marked as glare: {100*on_sclera/max(sclera_px,1):.3f}%",
             f"- worst images (fraction of their sclera marked): " + ", ".join(f"{s} {100*f:.2f}%" for f, s in worst[:5])]
    print("\n".join(lines))
    (RESULTS / "glare_check.txt").write_text("\n".join(lines) + "\n")

    # figure: half random, half the images where the most sclera was marked (stress test)
    fig_stems = [stems[i] for i in pick[:n_fig // 2]] + [s for _, s in worst[:n_fig // 2]]
    fig, axes = plt.subplots(n_fig // 2, 6, figsize=(24, n_fig * 1.45))
    for k, s in enumerate(fig_stems):
        rgb, m = load(s)
        res, g = remove_glare(rgb)
        res = clahe_rgb(res)
        vis = (rgb * 0.35).astype(np.uint8)
        vis[g] = (255, 40, 40)
        cnts, _ = cv2.findContours((m == 1).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(vis, cnts, -1, (60, 200, 255), 1)
        # crop around the eye for visibility
        ys, xs = np.nonzero(m > 0)
        if len(ys):
            y0, y1 = max(ys.min() - 25, 0), min(ys.max() + 25, 288); x0, x1 = max(xs.min() - 40, 0), min(xs.max() + 40, 416)
        else:
            y0, y1, x0, x1 = 0, 288, 0, 416
        r, c = divmod(k, 2)
        for j, (img, t) in enumerate(((rgb, "original"), (vis, "glare (red), GT sclera (cyan)"), (res, "glare removed + CLAHE"))):
            ax = axes[r, c * 3 + j]
            ax.imshow(img[y0:y1, x0:x1]); ax.axis("off")
            ax.set_title(f"{s}: {t}" if j == 0 else t, fontsize=8)
    fig.suptitle("Glare debug: left 12 rows random (col 1-3) / images with most sclera marked (col 4-6)", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.985))
    fig.savefig(FIGURES / "glare_debug.png", dpi=70)


if __name__ == "__main__":
    main()
