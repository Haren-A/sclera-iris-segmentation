"""Measure the existing colour safeguards on whole datasets without tuning them.

Uses UBIPr validation subjects and the already-observed MASD external set.
No user-photo names, image hashes, or image-specific thresholds enter inference.
MASD has sclera labels only. This audit cannot establish correctness on all inputs.
"""
import argparse
import hashlib
import json
import sys
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import cv2
import numpy as np
import pandas as pd
import torch
from PIL import Image

from scripts.evaluate import load_model
from scripts.prepare_data import masd_pairs
from src.data import cache_paths, split_indices, to_input
from src.downstream import redness
from src.preprocess import TRAIN_H, TRAIN_W, pad_to_aspect
from src.quality import MIN_COLOUR_PIXELS, assess_quality
from src.utils import amp_dtype, get_device


@lru_cache(maxsize=128)
def valid_pixels(height, width):
    padded, _ = pad_to_aspect(np.ones((height, width), np.uint8), is_mask=True)
    return cv2.resize(padded, (TRAIN_W, TRAIN_H), interpolation=cv2.INTER_NEAREST).astype(bool)


def mean_or_none(values):
    values = np.asarray(values, dtype=float)
    finite = values[np.isfinite(values)]
    return float(finite.mean()) if len(finite) else None


def summarize(frame):
    result = {"images": len(frame), "sclera_iou_all": mean_or_none(frame.sclera_iou),
              "multiple_iris_regions": int((frame.large_iris_regions >= 2).sum())}
    for label, column in (("before_fragmentation_guard", "previous_available"),
                          ("current_guard", "current_available")):
        accepted = frame[column].astype(bool)
        scored = np.isfinite(frame.sclera_iou)
        poor = scored & (frame.sclera_iou < 0.5)
        good = scored & ~poor
        result[label] = {
            "readings_available": int(accepted.sum()),
            "readings_withheld": int((~accepted).sum()),
            "coverage": float(accepted.mean()),
            "accepted_sclera_iou_mean": mean_or_none(frame.loc[accepted, "sclera_iou"]),
            "accepted_with_sclera_iou_below_0_5": int((accepted & poor).sum()),
            "accepted_with_sclera_iou_below_0_5_fraction_of_scored_accepted":
                float((accepted & poor).sum() / (accepted & scored).sum()) if (accepted & scored).any() else None,
            "rejected_with_sclera_iou_at_least_0_5": int((~accepted & good).sum()),
            "paired_colour_images": int(frame.loc[accepted, "sri_absolute_error"].notna().sum()),
            "paired_colour_mae": mean_or_none(frame.loc[accepted, "sri_absolute_error"]),
        }
    return result


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=ROOT / "results/quality_gate_audit_20261208")
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--checkpoint", type=Path, default=None, help="Optional candidate; baseline files stay unchanged")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    cv2.setNumThreads(1)
    best = json.loads((ROOT / "results/best_model.json").read_text())
    if best["use_postprocessing"]:
        raise ValueError("This audit is defined for the current unprocessed deployment masks.")
    checkpoint = args.checkpoint.resolve() if args.checkpoint else ROOT / best["checkpoint"]
    protocol = {
        "checkpoint": str(checkpoint.relative_to(ROOT)), "checkpoint_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
        "datasets": ["All UBIPr validation images", "All existing usable MASD images"],
        "frozen_rule": "Existing substantial iris components (>25% of largest) >=2 withholds colour.",
        "diagnostic_cutoff": "Sclera IoU <0.5 is a reporting bin only; not an inference or deployment threshold.",
        "scope": "Descriptive audit only. No threshold selection, retraining or checkpoint promotion.",
        "limitations": ["MASD was already inspected; it is not a fresh independent holdout.",
                        "Masks are supplied annotations, not clinical redness grades.",
                        "Passing engineering safeguards does not establish mask correctness.",
                        "Colour comparison uses resized originals, glare and padding exclusion, and minimum support."],
    }
    (args.out / "protocol.json").write_text(json.dumps(protocol, indent=2), encoding="utf-8")
    device = get_device()
    model, cfg, _ = load_model(checkpoint.parent, device)
    summaries = {}
    for dataset in ("ubipr", "masd"):
        paths = cache_paths(dataset)
        raw = np.load(paths["img"], mmap_mode="r")
        masks = np.load(paths["mask"], mmap_mode="r")
        glare = np.load(paths["glare"], mmap_mode="r")
        inputs = np.load(paths["prep"], mmap_mode="r") if cfg["preprocessed"] else raw
        all_stems = paths["stems"].read_text().split()
        indices = split_indices("val")[0] if dataset == "ubipr" else np.arange(len(all_stems))
        sources = ({s: ROOT / "ubipr1/single_eye" / (s + ".jpg") for s in all_stems}
                   if dataset == "ubipr" else {s: ip for s, ip, _ in masd_pairs()})
        rows = []
        for start in range(0, len(indices), args.batch):
            ids = indices[start:start + args.batch]
            tensor = to_input(torch.from_numpy(np.array(inputs[ids])), device)
            with torch.autocast("cuda", dtype=amp_dtype()):
                probability = model(tensor).float().softmax(1).cpu().numpy()
            for position, index in enumerate(ids):
                stem = all_stems[index]
                with Image.open(sources[stem]) as header:
                    width, height = header.size
                valid = valid_pixels(height, width)
                rgb, truth, reflections = np.array(raw[index]), np.array(masks[index]), np.array(glare[index])
                prob = probability[position]
                pred = prob.argmax(0).astype(np.uint8)
                quality = assess_quality(rgb, pred, prob, valid, reflections)
                fragmentation = quality["large_iris_regions"] >= 2
                previous_available = len(quality["colour_invalid_reasons"]) - int(fragmentation) == 0
                predicted_sclera, true_sclera = pred == 1, truth == 1
                union = (predicted_sclera | true_sclera).sum()
                iou = float((predicted_sclera & true_sclera).sum() / union) if union else np.nan
                measured = redness(rgb, predicted_sclera, reflections, valid=valid, min_pixels=MIN_COLOUR_PIXELS)
                reference = redness(rgb, true_sclera, reflections, valid=valid, min_pixels=MIN_COLOUR_PIXELS)
                rows.append({"stem": stem, "sclera_iou": iou,
                             "large_iris_regions": quality["large_iris_regions"],
                             "previous_available": previous_available, "current_available": quality["colour_valid"],
                             "sri_pred": measured["sri"], "sri_gt": reference["sri"],
                             "sri_absolute_error": abs(measured["sri"] - reference["sri"]),
                             "reasons": " | ".join(quality["colour_invalid_reasons"])})
            if start % 128 == 0:
                print(f"{dataset}: {min(start + args.batch, len(indices))}/{len(indices)}", flush=True)
        frame = pd.DataFrame(rows)
        frame.to_csv(args.out / f"{dataset}_per_image.csv", index=False)
        summaries[dataset] = summarize(frame)
        (args.out / "summary.json").write_text(json.dumps(summaries, indent=2, allow_nan=False), encoding="utf-8")
        print(json.dumps({dataset: summaries[dataset]}, indent=2), flush=True)
    assert hashlib.sha256(checkpoint.read_bytes()).hexdigest() == protocol["checkpoint_sha256"]


if __name__ == "__main__":
    main()
