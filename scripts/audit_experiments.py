"""Exploratory audit experiments; no training, baseline edits, or model selection.

python scripts/audit_experiments.py --stage framing|colour|benchmark|matching
All new evidence goes to results/audit_20261207. Test data were already observed.
"""
import argparse
import json
import sys
import time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from src.data import CACHE, cache_paths, split_indices, to_input
from src.preprocess import TRAIN_H as H, TRAIN_W as W, resize_mask
from src.downstream import redness, iris_crop, mask_to_original
from src.quality import MIN_COLOUR_PIXELS
from src.utils import get_device, amp_dtype
from scripts.evaluate import load_model

OUT = ROOT / "results/audit_20261207"


def save(name, value):
    (OUT / name).write_text(json.dumps(value, indent=2), encoding="utf-8")


def best_model():
    best = json.loads((ROOT / "results/best_model.json").read_text())
    dev = get_device()
    return load_model(ROOT / Path(best["checkpoint"]).parent, dev)[0], dev


def scores(pred, gt, sclera_only=False):
    result = {}
    for cls, name in ((1, "sclera"), (2, "iris")):
        if sclera_only and cls == 2:
            result["iou_iris"] = np.full(len(pred), np.nan)
            result["dice_iris"] = np.full(len(pred), np.nan)
            continue
        p, g = pred == cls, gt == cls
        tp = (p & g).sum((1, 2)); union = (p | g).sum((1, 2))
        denom = p.sum((1, 2)) + g.sum((1, 2))
        with np.errstate(invalid="ignore", divide="ignore"):
            result[f"iou_{name}"] = tp / union
            result[f"dice_{name}"] = 2 * tp / denom
    return result


@torch.inference_mode()
def framing():
    model, dev = best_model()
    records = []
    fig, axes = plt.subplots(4, 4, figsize=(13, 8))
    for name in ("ubipr", "masd"):
        paths = cache_paths(name)
        raw = np.load(paths["img"], mmap_mode="r"); gt = np.load(paths["mask"], mmap_mode="r")
        stems = paths["stems"].read_text().split()
        indices = (np.random.default_rng(37).choice(split_indices("val")[0], 256, replace=False)
                   if name == "ubipr" else np.arange(len(raw)))
        label = "UBIPr validation sample" if name == "ubipr" else "MASD exploratory"
        for start in range(0, len(indices), 16):
            ids = indices[start:start + 16]
            pixels = np.array(raw[ids]); truth = np.array(gt[ids])
            x = to_input(torch.from_numpy(pixels), dev)
            torch.cuda.synchronize(); t0 = time.perf_counter()
            with torch.autocast("cuda", dtype=amp_dtype()):
                base = model(x).float().softmax(1)
                # Fixed intervention: half-sized content, replicated border; invert it before scoring.
                small = F.interpolate(x, size=(H // 2, W // 2), mode="bilinear", align_corners=False)
                framed = F.pad(small, (W // 4, W // 4, H // 4, H // 4), mode="replicate")
                half = model(framed).float().softmax(1)
                half = F.interpolate(half[:, :, H // 4:3 * H // 4, W // 4:3 * W // 4], size=(H, W), mode="bilinear", align_corners=False)
            torch.cuda.synchronize(); elapsed = (time.perf_counter() - t0) * 1000 / len(ids)
            outputs = {"baseline": base.argmax(1).cpu().numpy(), "half_scale": half.argmax(1).cpu().numpy(),
                       "two_scale_average": ((base + half) / 2).argmax(1).cpu().numpy()}
            for variant, pred in outputs.items():
                metric = scores(pred, truth, sclera_only=name == "masd")
                for j, i in enumerate(ids):
                    records.append({"dataset": label, "stem": stems[i], "variant": variant,
                                    "two_forward_ms_per_image": elapsed, **{k: float(v[j]) for k, v in metric.items()}})
            if start == 0:
                for j in range(2):
                    row = (0 if name == "ubipr" else 2) + j
                    axes[row, 0].imshow(pixels[j]); axes[row, 0].set_title(label)
                    for col, (title, mask) in enumerate((("GT", truth[j]), ("baseline", outputs["baseline"][j]), ("half scale", outputs["half_scale"][j])), 1):
                        axes[row, col].imshow(pixels[j]); axes[row, col].imshow(np.ma.masked_where(mask != 1, mask), alpha=.6, cmap="autumn", vmin=0, vmax=2); axes[row, col].set_title(title)
            if start % 512 == 0:
                print(label, start, "/", len(indices), flush=True)
    for ax in axes.flat:
        ax.axis("off")
    fig.tight_layout(); fig.savefig(OUT / "framing_examples.png", dpi=130); plt.close(fig)
    df = pd.DataFrame(records); df.to_csv(OUT / "framing_per_image.csv", index=False)
    summary = df.groupby(["dataset", "variant"]).agg(n=("stem", "size"), sclera_iou=("iou_sclera", "mean"), iris_iou=("iou_iris", "mean"), sclera_dice=("dice_sclera", "mean"))
    # MASD has no iris annotations; never report its iris scores.
    summary.loc["MASD exploratory", "iris_iou"] = np.nan
    summary.to_csv(OUT / "framing_summary.csv")
    print(summary.to_string(), flush=True)


def colour():
    paths = cache_paths("ubipr"); idx, stems = split_indices("test")
    arrays = {k: np.load(paths[k], mmap_mode="r") for k in ("img", "mask", "glare")}
    pred = np.load(CACHE / "pred_test_best.npy", mmap_mode="r")
    rows = []
    for j, (i, stem) in enumerate(zip(idx, stems)):
        with Image.open(ROOT / f"ubipr1/single_eye/{stem}.jpg") as header:
            w, h = header.size
        valid = resize_mask(np.ones((h, w), np.uint8)).astype(bool)
        rgb, gt, glare = (arrays[k][i] for k in ("img", "mask", "glare"))
        row = {"stem": stem}
        for source, mask in (("pred", pred[j] == 1), ("gt", gt == 1)):
            r = redness(rgb, mask, glare, valid=valid, min_pixels=MIN_COLOUR_PIXELS)
            row.update({f"{k}_{source}": r[k] for k in ("sri", "a_star", "b_star", "n_pixels")})
            m = mask & valid & ~glare
            px = rgb[m].astype(float)
            row[f"median_sri_{source}"] = float(np.median(px[:, 0] / px.sum(1).clip(1))) if m.sum() >= MIN_COLOUR_PIXELS else np.nan
        m = (pred[j] == 1) & valid & ~glare
        row["contamination_fraction"] = float((m & (gt != 1)).sum() / max(1, m.sum()))
        rows.append(row)
    df = pd.DataFrame(rows); df.to_csv(OUT / "colour_measurements.csv", index=False)
    result = {"total": len(df), "min_pixels": MIN_COLOUR_PIXELS, "scope": "Padding exclusion and minimum support; image-quality gating is not applied to these scientific comparisons."}
    for k in ("sri", "a_star", "b_star", "median_sri"):
        good = df[[k + "_pred", k + "_gt"]].dropna()
        x, y = good[k + "_gt"], good[k + "_pred"]; delta = y - x
        result[k] = {"valid": len(good), "excluded": len(df) - len(good), "r": float(x.corr(y)),
                     "mae": float(abs(delta).mean()), "bias": float(delta.mean()),
                     "limits_of_agreement": [float(delta.mean() - 1.96 * delta.std()), float(delta.mean() + 1.96 * delta.std())]}
    save("colour_summary.json", result)
    good = df.dropna(subset=["sri_pred", "sri_gt"])
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    axes[0].scatter(good.sri_gt, good.sri_pred, s=5, alpha=.3); axes[0].set(xlabel="GT SRI", ylabel="Predicted SRI")
    delta = good.sri_pred - good.sri_gt
    axes[1].scatter((good.sri_pred + good.sri_gt) / 2, delta, s=5, alpha=.3)
    for value in [result["sri"]["bias"]] + result["sri"]["limits_of_agreement"]:
        axes[1].axhline(value, color="gray", ls="--")
    axes[1].set(xlabel="Mean SRI", ylabel="Predicted - GT (Bland-Altman)")
    axes[2].scatter(good.contamination_fraction, abs(delta), s=5, alpha=.3); axes[2].set(xlabel="Predicted sclera outside GT fraction", ylabel="Absolute SRI error")
    fig.tight_layout(); fig.savefig(OUT / "colour_analysis.png", dpi=140); plt.close(fig)
    print(json.dumps(result, indent=2), flush=True)


@torch.inference_mode()
def benchmark():
    torch.set_num_threads(4)
    device = get_device(); rows = []
    for cfg in ("unet_raw", "unet_prep", "attunet_raw", "attunet_prep", "resunet34_raw"):
        run = ROOT / "runs" / cfg / "seed0"
        for dev in (device, torch.device("cpu")):
            model, _, _ = load_model(run, dev)
            x = torch.randn(1, 3, H, W, device=dev).contiguous(memory_format=torch.channels_last)
            values = []
            if dev.type == "cuda":
                torch.cuda.reset_peak_memory_stats()
            for repeat in range(13):
                if dev.type == "cuda": torch.cuda.synchronize()
                start = time.perf_counter()
                with torch.autocast(dev.type, dtype=amp_dtype(), enabled=dev.type == "cuda"):
                    model(x)
                if dev.type == "cuda": torch.cuda.synchronize()
                if repeat >= 3: values.append((time.perf_counter() - start) * 1000)
            rows.append({"config": cfg, "device": dev.type, "params": sum(p.numel() for p in model.parameters()),
                         "checkpoint_mib": (run / "best.pt").stat().st_size / 2**20,
                         "median_ms": float(np.median(values)), "p95_ms": float(np.percentile(values, 95)),
                         "peak_cuda_mib": torch.cuda.max_memory_allocated() / 2**20 if dev.type == "cuda" else None,
                         "batch": 1, "warmup": 3, "repeats": 10, "cpu_threads": 4})
            print(rows[-1], flush=True)
            del model, x; torch.cuda.empty_cache()
    pd.DataFrame(rows).to_csv(OUT / "inference_benchmark.csv", index=False)


@torch.inference_mode()
def matching():
    import torchvision
    from sklearn.metrics import roc_auc_score, roc_curve
    paths = cache_paths("ubipr"); idx, stems = split_indices("test")
    gt = np.load(paths["mask"], mmap_mode="r"); pred = np.load(CACHE / "pred_test_best.npy", mmap_mode="r")
    crops = {"gt_mask": [], "pred_mask": [], "unmasked_pred_box": []}; keep = []
    for j, (i, stem) in enumerate(zip(idx, stems)):
        rgb = cv2.cvtColor(cv2.imread(str(ROOT / f"ubipr1/single_eye/{stem}.jpg")), cv2.COLOR_BGR2RGB)
        h, w = rgb.shape[:2]
        gm = mask_to_original(gt[i], h, w) == 2; pm = mask_to_original(pred[j], h, w) == 2
        cg, cp = iris_crop(rgb, gm, 112), iris_crop(rgb, pm, 112)
        if cg is None or cp is None: continue
        ys, xs = np.nonzero(pm); y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
        my, mx = int((y1 - y0) * .08), int((x1 - x0) * .08)
        region = np.zeros_like(pm); region[max(0,y0-my):min(h,y1+my),max(0,x0-mx):min(w,x1+mx)] = True
        control = iris_crop(rgb, region, 112, margin=0)
        crops["gt_mask"].append(cg); crops["pred_mask"].append(cp); crops["unmasked_pred_box"].append(control); keep.append(stem)
    dev = get_device()
    # Require the existing local weight file; this experiment must not silently download weights.
    weights = Path(torch.hub.get_dir()) / "checkpoints/resnet50-11ad3fa6.pth"
    if not weights.exists(): raise FileNotFoundError(f"Offline ResNet50 weights missing: {weights}")
    net = torchvision.models.resnet50(weights=None)
    net.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True)); net.fc = torch.nn.Identity()
    net = net.to(dev).eval().to(memory_format=torch.channels_last)
    subject = np.array([s.split("_")[0] for s in keep]); session = np.array([s.split("_")[1] for s in keep]); eye = np.array([s.split("_")[3] for s in keep])
    upper = np.triu_indices(len(keep), 1)
    same = (subject[:, None] == subject[None, :])[upper]; cross = (session[:, None] != session[None, :])[upper]
    genuine = same & (eye[:, None] == eye[None, :])[upper]
    selected = cross & (genuine | ~same)  # both genuine AND impostor pairs must cross sessions
    labels = genuine[selected].astype(int); results = {}
    for name, images in crops.items():
        features = []
        for start in range(0, len(images), 32):
            x = to_input(torch.from_numpy(np.stack(images[start:start+32])), dev)
            x = F.interpolate(x, size=(224,224), mode="bilinear", align_corners=False).contiguous(memory_format=torch.channels_last)
            with torch.autocast("cuda", dtype=amp_dtype()):
                features.append(F.normalize(net(x).float(), dim=1).cpu())
        feature = torch.cat(features).numpy(); similarity = (feature @ feature.T)[upper][selected]
        fpr, tpr, _ = roc_curve(labels, similarity); fnr = 1 - tpr; k = np.argmin(abs(fnr - fpr))
        results[name] = {"auc": float(roc_auc_score(labels, similarity)), "eer": float((fpr[k] + fnr[k])/2),
                         "images": len(keep), "subjects": len(set(subject)), "genuine_pairs": int(labels.sum()), "impostor_pairs": int((labels == 0).sum()),
                         "protocol": "Both pair classes cross sessions; same-subject opposite-eye pairs excluded."}
        print(name, results[name], flush=True)
    save("matching_controls.json", results)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--stage", required=True, choices=["framing", "colour", "benchmark", "matching"])
    args = ap.parse_args(); OUT.mkdir(parents=True, exist_ok=True)
    globals()[args.stage]()
