"""Fixed validation quality screen and annotation overlays, without threshold tuning."""
import json
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import cv2
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from app.server import Engine, _pad_valid
from src.data import cache_paths, split_indices
from src.preprocess import preprocess
from src.quality import assess_quality

OUT = ROOT / "results/audit_20261207"


def main():
    engine = Engine(); paths = cache_paths("ubipr")
    raw = np.load(paths["img"], mmap_mode="r"); gt = np.load(paths["mask"], mmap_mode="r")
    indices, stems = split_indices("val")
    picks = np.random.default_rng(37).choice(len(stems), 128, replace=False)
    rows = []; examples = []; holes = []
    for number, position in enumerate(picks):
        i, stem = indices[position], stems[position]
        im = cv2.imread(str(ROOT / f"ubipr1/single_eye/{stem}.jpg"))
        valid = _pad_valid(*im.shape[:2]); original = np.array(raw[i])
        variants = {"original": original}
        if number < 16:
            variants.update(blur=cv2.GaussianBlur(original, (0, 0), 8),
                            underexposed=(original * .03).astype(np.uint8),
                            overexposed=(original * .03 + 247).clip(0,255).astype(np.uint8))
        for kind, rgb in variants.items():
            prep, glare = preprocess(rgb)
            prob, _ = engine.infer(prep if engine.preprocessed else rgb)
            pred = prob.argmax(0)
            quality = assess_quality(rgb, pred, prob, valid, glare)
            union = (pred == 1) | (gt[i] == 1)
            iou = float(((pred == 1) & (gt[i] == 1)).sum() / union.sum()) if union.any() else None
            rows.append({"stem": stem, "variant": kind, "colour_valid": quality["colour_valid"],
                         "warnings": len(quality["warnings"]), "sclera_iou": iou,
                         "blur_variance": quality["blur_laplacian_variance"],
                         "reasons": " | ".join(quality["colour_invalid_reasons"])})
        if number < 20:
            mask = np.array(gt[i]); overlay = original.copy().astype(float)
            for c, colour in ((1, [230,159,0]), (2, [0,114,178])):
                overlay[mask == c] = .55 * overlay[mask == c] + .45 * np.array(colour)
            examples.append((stem, overlay.astype(np.uint8)))
            iris = (mask == 2).astype(np.uint8)
            flood = iris.copy(); cv2.floodFill(flood, None, (0,0), 1)
            hole = (flood == 0)
            holes.append({"stem": stem, "iris_pixels": int(iris.sum()), "internal_background_pixels": int(hole.sum())})
    df = pd.DataFrame(rows); df.to_csv(OUT / "quality_validation.csv", index=False)
    result = {"protocol": "128 validation images, fixed RNG 37; first 16 also receive fixed blur/exposure perturbations. No thresholds fitted or changed. This is a screen, not quality-classifier calibration.",
              "variants": {kind: {"n": len(group), "colour_suppressed": int((~group.colour_valid).sum()),
                                   "with_warning": int((group.warnings > 0).sum()), "mean_sclera_iou": float(group.sclera_iou.mean())}
                           for kind, group in df.groupby("variant")}, "iris_hole_examples": holes}
    (OUT / "quality_validation.json").write_text(json.dumps(result, indent=2))
    fig, axes = plt.subplots(5, 4, figsize=(13, 11))
    for ax, (stem, overlay) in zip(axes.flat, examples):
        ax.imshow(overlay); ax.set_title(stem, fontsize=8); ax.axis("off")
    fig.suptitle("Validation annotation review: orange sclera, blue iris, pupil/background unchanged")
    fig.tight_layout(); fig.savefig(OUT / "annotation_overlays.png", dpi=120); plt.close(fig)
    print(json.dumps({k:v for k,v in result.items() if k != "iris_hole_examples"}, indent=2))


if __name__ == "__main__":
    main()
