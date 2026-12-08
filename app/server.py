"""FastAPI backend for the sclera / iris segmentation demo.   python app/server.py  [--port 8000] [--no-browser]

Loads the validation-selected checkpoint (results/best_model.json) once at start-up on CUDA (CPU fallback only so that
the demo also runs on a computer without a GPU), runs one warm-up pass, and serves the hand-written frontend in app/static.
"""
from __future__ import annotations

import argparse
import base64
import io
import json
import os
import sys
import threading
import time
import webbrowser
import warnings as pywarnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import cv2
import numpy as np
import pandas as pd
import torch
import uvicorn
from PIL import Image, UnidentifiedImageError
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles

from src.data import IMAGENET_MEAN, IMAGENET_STD
from src.downstream import iris_crop, mask_to_original, redness
from src.models import build_model
from src.postprocess import postprocess
from src.quality import MIN_COLOUR_PIXELS, assess_quality
from src.preprocess import TRAIN_H, TRAIN_W, preprocess, resize_image, resize_mask, ubipr_mask_to_classes
from src.utils import FIGURES, RESULTS, RUNS, get_device

STATIC = Path(__file__).resolve().parent / "static"
MAX_BYTES = 10 * 1024 * 1024
MAX_PIXELS = 16_000_000
MAX_SIDE = 8192
MIN_SIDE = 96
DISPLAY_MAX_W = 960
COLORS = {1: (230, 159, 0), 2: (0, 114, 178)}  # sclera orange, iris blue (Okabe-Ito)
SAMPLE_COUNT = 8


# ----------------------------------------------------------------------------------------------- model
class Engine:
    def __init__(self, checkpoint=None):
        self.device = get_device(allow_cpu=True)
        best_f = RESULTS / "best_model.json"
        ckpt = checkpoint or os.environ.get("CVPRO_CKPT")
        self.best = json.loads(best_f.read_text()) if best_f.exists() else {}
        path = Path(ckpt) if ckpt else (ROOT / self.best["checkpoint"] if self.best else None)
        if path is None or not path.exists():
            raise SystemExit("No checkpoint found. Train and run scripts/evaluate.py first, or set CVPRO_CKPT.")
        ck = torch.load(path, map_location=self.device, weights_only=False)
        self.cfg = ck["cfg"]
        self.model = build_model(self.cfg["model"], 3, self.cfg.get("base", 16), pretrained=False)
        self.model.load_state_dict(ck["model"])
        self.model.to(self.device).eval().to(memory_format=torch.channels_last)
        self.ckpt_path = path
        self.use_pp_default = bool(self.best.get("use_postprocessing", False)) if not ckpt else False
        self.preprocessed = bool(self.cfg["preprocessed"])
        self.lock = threading.Lock()
        self.dtype = torch.bfloat16 if (self.device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
        self.infer(np.zeros((TRAIN_H, TRAIN_W, 3), np.uint8))  # warm-up
        self.infer(np.zeros((TRAIN_H, TRAIN_W, 3), np.uint8))

    @property
    def device_name(self):
        return torch.cuda.get_device_name(0) if self.device.type == "cuda" else "CPU"

    @property
    def model_name(self):
        names = {"unet": "U-Net", "attunet": "Attention U-Net", "resunet34": "U-Net (ResNet34 encoder)"}
        return f"{names.get(self.cfg['model'], self.cfg['model'])}" + (" + glare removal & CLAHE" if self.preprocessed else "")

    @torch.inference_mode()
    def infer(self, rgb_model_size: np.ndarray):
        x = torch.from_numpy(rgb_model_size).to(self.device).permute(2, 0, 1)[None].float() / 255
        x = ((x - IMAGENET_MEAN.to(self.device)) / IMAGENET_STD.to(self.device)).contiguous(memory_format=torch.channels_last)
        with self.lock:
            if self.device.type == "cuda":
                torch.cuda.synchronize()
            t = time.perf_counter()
            if self.device.type == "cuda":
                with torch.autocast("cuda", dtype=self.dtype):
                    logits = self.model(x)
                torch.cuda.synchronize()
            else:
                logits = self.model(x)
            ms = (time.perf_counter() - t) * 1000
        prob = logits.float().softmax(1)[0]
        return prob.cpu().numpy(), ms


ENGINE: Engine | None = None
app = FastAPI(title="Sclera & Iris Segmentation")


# ----------------------------------------------------------------------------------------------- helpers
def png_b64(rgb_or_gray: np.ndarray) -> str:
    im = rgb_or_gray
    if im.ndim == 3 and im.shape[2] == 3:
        im = cv2.cvtColor(im, cv2.COLOR_RGB2BGR)
    elif im.ndim == 3 and im.shape[2] == 4:
        im = cv2.cvtColor(im, cv2.COLOR_RGBA2BGRA)
    ok, buf = cv2.imencode(".png", im)
    return "data:image/png;base64," + base64.b64encode(buf.tobytes()).decode()


def jpg_b64(rgb: np.ndarray, q: int = 90) -> str:
    ok, buf = cv2.imencode(".jpg", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, q])
    return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode()


def colour_mask(mask: np.ndarray) -> np.ndarray:
    out = np.zeros(mask.shape + (4,), np.uint8)
    for c, v in COLORS.items():
        out[mask == c, :3] = v; out[mask == c, 3] = 255
    return out


def overlay(rgb, mask, a=0.5):
    o = rgb.astype(np.float32).copy()
    for c, v in COLORS.items():
        m = mask == c
        o[m] = (1 - a) * o[m] + a * np.array(v)
    return o.astype(np.uint8)


def clean_json(o):
    """Replace NaN/inf (e.g. redness with no sclera pixels) by None so the response is valid JSON."""
    if isinstance(o, dict):
        return {k: clean_json(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean_json(v) for v in o]
    if isinstance(o, (float, np.floating)):
        return None if not np.isfinite(o) else float(o)
    if isinstance(o, np.integer):
        return int(o)
    return o


def fail(status: int, code: str, message: str, hint: str = ""):
    raise HTTPException(status_code=status, detail={"code": code, "message": message, "hint": hint})


def decode_upload(data: bytes) -> np.ndarray:
    if len(data) == 0:
        fail(400, "empty", "The file is empty.", "Choose a JPG or PNG photo of one eye.")
    if len(data) > MAX_BYTES:
        fail(413, "too_large", f"The file is {len(data)/2**20:.1f} MB; the limit is 10 MB.", "Export a smaller JPG or crop the photo.")
    # Inspect dimensions before allocating decoded pixels; compressed files can be enormous.
    try:
        with pywarnings.catch_warnings():
            pywarnings.simplefilter("error", Image.DecompressionBombWarning)
            with Image.open(io.BytesIO(data)) as header:
                w, h = header.size
                if w * h > MAX_PIXELS or max(w, h) > MAX_SIDE:
                    fail(413, "dimensions", "Image dimensions exceed 16 megapixels or 8192 pixels per side.", "Resize the photo before uploading.")
                if header.format not in {"JPEG", "PNG", "BMP", "WEBP"}:
                    fail(415, "not_image", "Unsupported image format.", "Use JPG, PNG, BMP or WebP.")
                orientation = header.getexif().get(274, 1)
            # PNG getexif() may load pixels and close its file; verify a fresh reader.
            with Image.open(io.BytesIO(data)) as verification:
                verification.verify()
    except (Image.DecompressionBombError, Image.DecompressionBombWarning):
        fail(413, "dimensions", "Image dimensions are too large.", "Resize the photo before uploading.")
    except (UnidentifiedImageError, OSError, ValueError, SyntaxError):
        fail(415, "not_image", "This file could not be read as an image.", "Use an intact JPG, PNG, BMP or WebP.")
    try:
        arr = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_UNCHANGED)
    except cv2.error:
        arr = None
    if arr is None:
        fail(415, "not_image", "This file could not be read as an image.", "Supported formats: JPG, PNG, BMP, WebP.")
    if arr.dtype != np.uint8:
        arr = cv2.convertScaleAbs(arr, alpha=255.0 / max(float(arr.max()), 1))
    if arr.ndim == 2:
        fail(422, "grayscale", "This is a greyscale image.", "The model and the redness indicator need a colour photo.")
    if arr.shape[2] == 4:
        arr = cv2.cvtColor(arr, cv2.COLOR_BGRA2BGR)
    rgb = cv2.cvtColor(arr, cv2.COLOR_BGR2RGB)
    transforms = {2: Image.Transpose.FLIP_LEFT_RIGHT, 3: Image.Transpose.ROTATE_180,
                  4: Image.Transpose.FLIP_TOP_BOTTOM, 5: Image.Transpose.TRANSPOSE,
                  6: Image.Transpose.ROTATE_270, 7: Image.Transpose.TRANSVERSE,
                  8: Image.Transpose.ROTATE_90}
    if orientation in transforms:
        rgb = np.array(Image.fromarray(rgb).transpose(transforms[orientation]))
    h, w = rgb.shape[:2]
    if min(h, w) < MIN_SIDE:
        fail(422, "too_small", f"The image is only {w}x{h} pixels.", f"Use a photo at least {MIN_SIDE} px on the short side.")
    small = cv2.resize(rgb, (min(w, 256), min(h, 256)), interpolation=cv2.INTER_AREA).astype(np.float32)
    if small.std() < 6:
        fail(422, "flat", "The image is almost uniform (blank or nearly one colour).", "Upload a real photo of an eye.")
    chroma = np.abs(small[..., 0] - small[..., 1]).mean() + np.abs(small[..., 1] - small[..., 2]).mean()
    if chroma < 1.0:
        fail(422, "grayscale", "This image has no colour information (greyscale).", "The model and the redness indicator need a colour photo.")
    if w / h < 0.8:
        fail(422, "portrait", "This looks like a portrait or full-face photo (taller than wide).",
             "Crop the photo to a single eye with the eyebrow, roughly 3:2 landscape, as in the samples.")
    return rgb


# ----------------------------------------------------------------------------------------------- core
def run_pipeline(rgb: np.ndarray, use_pp: bool, gt_mask: np.ndarray | None = None, engine=None) -> dict:
    E = engine or ENGINE
    t0 = time.perf_counter()
    h, w = rgb.shape[:2]
    small = resize_image(rgb)                       # original colours at model resolution (used for redness)
    prep, glare = preprocess(small, glare=True, clahe=True)
    model_in = prep if E.preprocessed else small
    prob, ms = E.infer(model_in)
    pred = prob.argmax(0).astype(np.uint8)
    pred_raw = pred
    if use_pp:
        pred = postprocess(pred)

    # display resolution (original aspect, no padding)
    dw = min(w, DISPLAY_MAX_W); dh = int(round(h * dw / w))
    disp = cv2.resize(rgb, (dw, dh), interpolation=cv2.INTER_AREA if w > dw else cv2.INTER_LINEAR)
    pred_d = mask_to_original(pred, dh, dw)
    prep_d = cv2.resize(_unpad(prep, h, w), (dw, dh), interpolation=cv2.INTER_LINEAR)
    glare_d = mask_to_original(glare.astype(np.uint8), dh, dw).astype(bool)

    valid = _pad_valid(h, w)  # model-resolution pixels that are image, not aspect padding
    n_valid = int(valid.sum())
    area = {name: float(((pred == c) & valid).sum() / n_valid) for c, name in ((1, "sclera"), (2, "iris"))}
    area["background"] = 1 - area["sclera"] - area["iris"]
    conf = {}
    for c, name in ((0, "background"), (1, "sclera"), (2, "iris")):
        m = (pred_raw == c) & valid
        conf[name] = float(prob[c][m].mean()) if m.any() else None
    quality = assess_quality(small, pred, prob, valid, glare)
    red = redness(small, pred == 1, glare, valid=valid, min_pixels=MIN_COLOUR_PIXELS)
    if not quality["colour_valid"]:
        for key in ("sri", "a_star", "b_star"):
            red[key] = float("nan")
    full_iris = mask_to_original(pred, h, w) == 2
    crop = iris_crop(rgb, full_iris, size=None)

    # sanity warnings (data-driven full-face / no-eye check)
    warnings = list(quality["warnings"])
    eye_frac = area["sclera"] + area["iris"]
    if eye_frac < 0.002:
        warnings.append("Almost no sclera or iris was found. The model expects a close crop of one open eye "
                        "(eyebrow to cheek, roughly 3:2 landscape); a full-face photo or a closed eye is out of scope.")
    if crop is None:
        warnings.append("No iris was segmented, so no iris crop is available.")

    res = {
        "images": {
            "original": jpg_b64(disp), "preprocessed": jpg_b64(prep_d),
            "glare": jpg_b64(_glare_vis(disp, glare_d)), "mask": png_b64(colour_mask(pred_d)),
            "overlay": jpg_b64(overlay(disp, pred_d)),
            "measurement": png_b64(colour_mask(mask_to_original(((pred == 1) & valid & ~glare).astype(np.uint8), dh, dw))) if quality["colour_valid"] else None,
            "iris_crop": png_b64(crop) if crop is not None else None,
        },
        "size": {"width": w, "height": h, "display_width": dw, "display_height": dh, "model_input": [TRAIN_H, TRAIN_W]},
        "area_fraction": area, "confidence": conf,
        "redness": {"sri": red["sri"], "a_star": red["a_star"], "b_star": red["b_star"], "sclera_pixels_used": red["n_pixels"],
                    "glare_pixels_excluded": int((glare & (pred == 1) & valid).sum()),
                    "glare_fraction": quality["sclera_glare_fraction"], "valid": quality["colour_valid"],
                    "invalid_reasons": quality["colour_invalid_reasons"], "minimum_pixels": MIN_COLOUR_PIXELS},
        "quality": quality, "preprocessed_for_model": E.preprocessed,
        "iris_crop_metadata": {"width": int(crop.shape[1]), "height": int(crop.shape[0]),
                               "original_resolution": True, "iris_pixels": int(full_iris.sum())} if crop is not None else None,
        "redness_reference": REDNESS_REF,
        "glare_pixels": int(glare.sum()),
        "postprocessing": use_pp,
        "inference_ms": round(ms, 2), "total_ms": None,
        "device": E.device.type, "device_name": E.device_name, "model": E.model_name, "checkpoint": E.ckpt_path.as_posix().split("/runs/")[-1],
        "warnings": warnings,
    }
    if gt_mask is not None:
        gm = resize_mask(gt_mask)
        res["images"]["ground_truth"] = png_b64(colour_mask(mask_to_original(gm, dh, dw)))
        g = {}
        dice = {}
        for c, name in ((1, "sclera"), (2, "iris")):
            p_, t_ = pred == c, gm == c
            u = (p_ | t_).sum()
            g[name] = float((p_ & t_).sum() / u) if u else None
            denom = p_.sum() + t_.sum()
            dice[name] = float(2 * (p_ & t_).sum() / denom) if denom else None
        vals = [v for v in g.values() if v is not None]
        g["miou_fg"] = float(np.mean(vals)) if vals else None
        res["ground_truth_iou"] = g
        vals = [v for v in dice.values() if v is not None]
        dice["mdice_fg"] = float(np.mean(vals)) if vals else None
        res["ground_truth_dice"] = dice
        error = np.zeros(pred.shape + (4,), np.uint8)
        error[pred != gm] = (210, 65, 145, 255)
        res["images"]["error"] = png_b64(mask_to_original(error, dh, dw))
    res["total_ms"] = round((time.perf_counter() - t0) * 1000, 1)
    return res


def _pad_valid(h, w):
    """Boolean (TRAIN_H, TRAIN_W) map of pixels that came from the image (not aspect padding)."""
    from src.preprocess import pad_to_aspect
    ones = np.ones((h, w), np.uint8)
    padded, _ = pad_to_aspect(ones, TRAIN_W / TRAIN_H, is_mask=True)
    return cv2.resize(padded, (TRAIN_W, TRAIN_H), interpolation=cv2.INTER_NEAREST).astype(bool)


def _unpad(img_model, h, w):
    """Model-resolution image -> same content without padding, at the original aspect ratio."""
    aspect = TRAIN_W / TRAIN_H
    if abs(w / h - aspect) < 1e-3:
        return img_model
    if w / h < aspect:
        pw = h * aspect; frac = (pw - w) / pw / 2; x0 = int(round(frac * TRAIN_W)); return img_model[:, x0:TRAIN_W - x0]
    ph = w / aspect; frac = (ph - h) / ph / 2; y0 = int(round(frac * TRAIN_H)); return img_model[y0:TRAIN_H - y0]


def _glare_vis(disp, g):
    v = (disp.astype(np.float32) * 0.35).astype(np.uint8)
    if g.any():
        k = cv2.dilate(g.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
        v[k] = (255, 64, 64)
    return v


def _redness_reference():
    f = RESULTS / "redness_test.csv"
    if not f.exists():
        return None
    R = pd.read_csv(f).dropna()
    q = R.sri_gt.quantile([0.05, 0.25, 0.5, 0.75, 0.95]).tolist()
    return {"source": "UBIPr test split, ground-truth sclera, original colours", "n_images": int(len(R)),
            "sri_percentiles": dict(zip(["p5", "p25", "p50", "p75", "p95"], q)),
            "sri_sorted_sample": np.sort(R.sri_gt.values)[:: max(1, len(R) // 200)].round(5).tolist()}


REDNESS_REF = None


# ----------------------------------------------------------------------------------------------- routes
@app.get("/api/health")
def health():
    return {"status": "ok", "device": ENGINE.device.type, "device_name": ENGINE.device_name, "model": ENGINE.model_name,
            "cuda_available": torch.cuda.is_available()}


@app.post("/api/segment")
async def segment(file: UploadFile = File(...), postprocess_: str | None = Form(None, alias="postprocess"),
                  sample_id: str | None = Form(None), comparison_config: str | None = Form(None)):
    data = await file.read(MAX_BYTES + 1)
    rgb = decode_upload(data)
    use_pp = ENGINE.use_pp_default if postprocess_ in (None, "", "default") else postprocess_.lower() in ("1", "true", "on", "yes")
    gt = None
    if sample_id:
        stem = SAMPLES.get(sample_id)
        if not stem:
            fail(404, "no_sample", "Unknown sample.")
        sample_path = ROOT / "ubipr1" / "single_eye" / f"{stem}.jpg"
        if data != sample_path.read_bytes():
            fail(422, "sample_mismatch", "The uploaded image does not match the selected sample.", "Choose the sample again, or upload without a sample ID.")
        gt = ubipr_mask_to_classes(cv2.imread(str(sample_path.with_suffix(".png")), cv2.IMREAD_GRAYSCALE))
    if comparison_config:
        if comparison_config not in {"unet_raw", "unet_prep", "attunet_raw", "attunet_prep", "resunet34_raw"}:
            fail(422, "unknown_model", "Unknown comparison model.")
        checkpoint = RUNS / comparison_config / "seed0" / "best.pt"
        if not checkpoint.exists():
            fail(404, "missing_model", "This comparison checkpoint is unavailable.")
        alternative = Engine(checkpoint=checkpoint)
        try:
            res = run_pipeline(rgb, use_pp, gt, engine=alternative)
        finally:
            del alternative
    else:
        res = run_pipeline(rgb, use_pp, gt)
    res["filename"] = file.filename
    return JSONResponse(clean_json(res))


def _read_csv(name):
    f = RESULTS / name
    return clean_json(pd.read_csv(f).to_dict("records")) if f.exists() else None


def _read_json(name):
    f = RESULTS / name
    return clean_json(json.loads(f.read_text())) if f.exists() else None


def _read_md(name):
    f = RESULTS / name
    return f.read_text(encoding="utf-8") if f.exists() else None


@app.get("/api/model-info")
def model_info():
    figs = [p.name for p in FIGURES.glob("*.png")]
    published = _read_json("best_model.json") or {}
    published_path = published.get("checkpoint")
    results_match = bool(published_path and ENGINE.ckpt_path.resolve() == (ROOT / published_path).resolve())
    return {
        "model": ENGINE.model_name, "config": ENGINE.cfg, "checkpoint": ENGINE.ckpt_path.as_posix().split("/runs/")[-1],
        "device": ENGINE.device.type, "device_name": ENGINE.device_name, "use_postprocessing_default": ENGINE.use_pp_default,
        "best_model": published, "ablation": _read_csv("ablation.csv"),
        "baseline_results_match_active_checkpoint": results_match,
        "gpu_speed": _read_csv("gpu_speed.csv"), "masd": _read_json("masd_summary.json"),
        "matching": _read_json("matching.json"), "redness": _read_json("redness_summary.json"),
        "postprocessing": _read_json("postprocessing_summary.json"), "splits": _read_json("split_summary.json"),
        "training": _read_json("training_summary.json"), "figures": figs,
    }


SAMPLES: dict[str, str] = {}


def _pick_samples():
    """A few TEST-split images, spread over the best model's score range (if available)."""
    test = (ROOT / "data" / "splits" / "test.txt").read_text().split()
    stems = []
    try:
        best = json.loads((RESULTS / "best_model.json").read_text())
        df = pd.read_csv(RUNS / best["config"] / f"seed{best['seed']}" / "test_per_image.csv").dropna(subset=["miou_fg"])
        df = df.sort_values("miou_fg").reset_index(drop=True)
        # one image per subject, spread over quantiles 0.15..0.98
        seen = set()
        for q in np.linspace(0.15, 0.98, 40):
            s = df.stem[int(q * (len(df) - 1))]
            if s.split("_")[0] not in seen:
                seen.add(s.split("_")[0]); stems.append(s)
            if len(stems) == SAMPLE_COUNT:
                break
        stems = stems[::-1]  # most typical / best first, harder cases last
    except Exception:
        rng = np.random.default_rng(3); stems = list(rng.choice(test, SAMPLE_COUNT, replace=False))
    return {f"s{i+1}": s for i, s in enumerate(stems)}


@app.get("/api/samples")
def samples():
    return [{"id": k, "stem": v, "image": f"/api/samples/{k}/image", "thumb": f"/api/samples/{k}/thumb",
             "ground_truth": f"/api/samples/{k}/mask"} for k, v in SAMPLES.items()]


def _sample_path(sid, ext):
    if sid not in SAMPLES:
        raise HTTPException(404, detail={"code": "no_sample", "message": "Unknown sample."})
    return ROOT / "ubipr1" / "single_eye" / f"{SAMPLES[sid]}.{ext}"


@app.get("/api/samples/{sid}/image")
def sample_image(sid: str):
    return FileResponse(_sample_path(sid, "jpg"), media_type="image/jpeg", filename=f"{SAMPLES[sid]}.jpg")


@app.get("/api/samples/{sid}/thumb")
def sample_thumb(sid: str):
    im = cv2.imread(str(_sample_path(sid, "jpg")))
    h, w = im.shape[:2]
    # thumbnail centred on the eye (from the ground-truth mask), 3:2
    m = cv2.imread(str(_sample_path(sid, "png")), cv2.IMREAD_GRAYSCALE)
    ys, xs = np.nonzero((m == 85) | (m == 170))
    if len(ys):
        cy, cx = int(ys.mean()), int(xs.mean())
        bw = int(w * 0.62); bh = int(bw / 1.5)
        x0 = int(np.clip(cx - bw // 2, 0, w - bw)); y0 = int(np.clip(cy - bh // 2, 0, h - bh))
        im = im[y0:y0 + bh, x0:x0 + bw]
    im = cv2.resize(im, (240, 160), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", im, [cv2.IMWRITE_JPEG_QUALITY, 88])
    return Response(buf.tobytes(), media_type="image/jpeg", headers={"Cache-Control": "max-age=3600"})


@app.get("/api/samples/{sid}/mask")
def sample_mask(sid: str):
    m = ubipr_mask_to_classes(cv2.imread(str(_sample_path(sid, "png")), cv2.IMREAD_GRAYSCALE))
    ok, buf = cv2.imencode(".png", cv2.cvtColor(colour_mask(m), cv2.COLOR_RGBA2BGRA))
    return Response(buf.tobytes(), media_type="image/png")


app.mount("/figures", StaticFiles(directory=str(FIGURES)), name="figures")
app.mount("/", StaticFiles(directory=str(STATIC), html=True), name="static")


def main():
    global ENGINE, SAMPLES, REDNESS_REF
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--no-browser", action="store_true")
    a = ap.parse_args()
    print("Loading model ...", flush=True)
    ENGINE = Engine()
    SAMPLES = _pick_samples()
    REDNESS_REF = _redness_reference()
    url = f"http://{a.host}:{a.port}"
    print(f"Model: {ENGINE.model_name} ({ENGINE.ckpt_path}) on {ENGINE.device_name} [{ENGINE.device.type}]")
    print(f"Open {url}  (Ctrl+C to stop)", flush=True)
    if not a.no_browser:
        threading.Timer(1.2, lambda: webbrowser.open(url)).start()
    uvicorn.run(app, host=a.host, port=a.port, log_level="warning")


if __name__ == "__main__":
    main()
