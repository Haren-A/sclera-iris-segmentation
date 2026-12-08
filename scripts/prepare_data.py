"""Phase 2: build the uint8 caches used for training/evaluation.

Stage 'raw'  : resize every UBIPr image (pad to aspect, INTER_AREA) and mask (class IDs, NEAREST) -> memmap .npy
               + MASD (sclera-only, binary -> class 1) for the cross-dataset check.
Stage 'prep' : apply glare removal + CLAHE once to the cached raw images; also store the glare masks.
Cache dir: $CVPRO_CACHE or ~/cv_pro_cache (kept outside the OneDrive-synced project folder).
"""
import argparse
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import cv2
import numpy as np
from tqdm import tqdm

from src.data import CACHE, cache_paths
from src.cache_manifest import write_manifest
from src.preprocess import TRAIN_H, TRAIN_W, preprocess, resize_image, resize_mask, ubipr_mask_to_classes
from src.utils import ROOT

UBIPR = ROOT / "ubipr1" / "single_eye"
MASD = ROOT / "MASD"


def load_ubipr(stem):
    rgb = cv2.cvtColor(cv2.imread(str(UBIPR / f"{stem}.jpg")), cv2.COLOR_BGR2RGB)
    m = ubipr_mask_to_classes(cv2.imread(str(UBIPR / f"{stem}.png"), cv2.IMREAD_GRAYSCALE))
    return resize_image(rgb), resize_mask(m)


def masd_pairs():
    norm = lambda p: re.sub(r"\s+", "", p.stem)
    imgs = {(p.parent.name, norm(p)): p for p in (MASD / "Images").rglob("*.jpg")}
    masks = {(p.parent.name, norm(p)): p for p in (MASD / "Masks").rglob("*.png")}
    keys = sorted(set(imgs) & set(masks), key=lambda k: (int(k[0]), k[1]))
    return [(f"{k[0]}/{k[1]}", imgs[k], masks[k]) for k in keys]


def load_masd(item):
    _, ip, mp = item
    rgb = cv2.cvtColor(cv2.imread(str(ip)), cv2.COLOR_BGR2RGB)
    m = cv2.imread(str(mp), cv2.IMREAD_GRAYSCALE)
    if m.shape != rgb.shape[:2]:
        return None  # 7 size mismatches found by the audit: skipped
    vals = set(np.unique(m).tolist())
    if not vals <= {0, 255}:
        return None  # 2 masks with non-binary values: skipped
    if 255 not in vals:
        return None  # empty masks: no sclera to score
    return resize_image(rgb), resize_mask((m == 255).astype(np.uint8))


def build(name, items, loader):
    p = cache_paths(name)
    imgs = np.lib.format.open_memmap(p["img"], "w+", np.uint8, (len(items), TRAIN_H, TRAIN_W, 3))
    masks = np.lib.format.open_memmap(p["mask"], "w+", np.uint8, (len(items), TRAIN_H, TRAIN_W))
    keep = []
    with ThreadPoolExecutor(12) as ex:
        for i, r in enumerate(tqdm(ex.map(loader, items), total=len(items), desc=name)):
            if r is None:
                continue
            imgs[len(keep)], masks[len(keep)] = r
            keep.append(i)
    imgs.flush(); masks.flush(); del imgs, masks
    return keep


def stage_raw():
    stems = sorted(p.stem for p in UBIPR.glob("*.jpg"))
    build("ubipr", stems, load_ubipr)
    cache_paths("ubipr")["stems"].write_text("\n".join(stems) + "\n")
    write_manifest(cache_paths("ubipr"), "raw", [UBIPR / f"{s}.{ext}" for s in stems for ext in ("jpg", "png")])
    items = masd_pairs()
    keep = build("masd", items, load_masd)
    # trim unused rows
    p = cache_paths("masd")
    for k in ("img", "mask"):
        a = np.load(p[k], mmap_mode="r")[: len(keep)].copy()
        np.save(p[k], a)
    p["stems"].write_text("\n".join(items[i][0] for i in keep) + "\n")
    write_manifest(p, "raw", [path for i in keep for path in items[i][1:]])
    print(f"MASD kept {len(keep)}/{len(items)} pairs")


def stage_prep(name):
    p = cache_paths(name)
    raw = np.load(p["img"], mmap_mode="r")
    out = np.lib.format.open_memmap(p["prep"], "w+", np.uint8, raw.shape)
    glare = np.lib.format.open_memmap(p["glare"], "w+", np.bool_, raw.shape[:3])

    def one(i):
        o, g = preprocess(np.ascontiguousarray(raw[i]), glare=True, clahe=True)
        return i, o, g
    with ThreadPoolExecutor(12) as ex:
        for i, o, g in tqdm(ex.map(one, range(len(raw))), total=len(raw), desc=f"{name} prep"):
            out[i] = o; glare[i] = g
    out.flush(); glare.flush()
    write_manifest(p, "prep")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["raw", "prep", "all"], default="all")
    a = ap.parse_args()
    CACHE.mkdir(parents=True, exist_ok=True)
    print("cache dir:", CACHE)
    if a.stage in ("raw", "all"):
        stage_raw()
    if a.stage in ("prep", "all"):
        stage_prep("ubipr"); stage_prep("masd")
