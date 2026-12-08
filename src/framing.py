"""Original-resolution, jointly cropped images/masks for controlled robustness work.

Annotations locate crops only in training and labelled evaluation. Deployment still
receives the image alone; these functions are never used to invent an inference mask.
"""
from concurrent.futures import ThreadPoolExecutor
from collections import deque
from pathlib import Path

import cv2
import numpy as np
import torch

from src.data import cache_paths, split_indices
from src.preprocess import resize_image, resize_mask, ubipr_mask_to_classes
from src.utils import ROOT


def crop_eye(rgb, labels, context, aspect, jitter=(0.0, 0.0)):
    """Crop corresponding source pixels; preserve labels and the pupil hole."""
    if context < 1 or aspect <= 0:
        raise ValueError("Context must be at least 1 and aspect must be positive")
    yy, xx = np.nonzero(labels > 0)
    if not len(xx):
        return rgb, labels
    x0, x1, y0, y1 = xx.min(), xx.max() + 1, yy.min(), yy.max() + 1
    width, height = (x1 - x0) * context, (y1 - y0) * context
    width = max(width, height * aspect)
    height = width / aspect
    cx, cy = (x0 + x1) / 2 + jitter[0] * width, (y0 + y1) / 2 + jitter[1] * height
    left = max(0, int(np.floor(cx - width / 2)))
    right = min(rgb.shape[1], int(np.ceil(cx + width / 2)))
    top = max(0, int(np.floor(cy - height / 2)))
    bottom = min(rgb.shape[0], int(np.ceil(cy + height / 2)))
    if right <= left or bottom <= top:
        raise ValueError("Crop lies outside the image")
    return rgb[top:bottom, left:right], labels[top:bottom, left:right]


class FramingData:
    def __init__(self, split, mode="native", selected_stems=None):
        if mode not in {"native", "mixed", "close", "medium"}:
            raise ValueError(mode)
        indices, stems = split_indices(split)
        if selected_stems is not None:
            allowed = set(selected_stems)
            if not allowed <= set(stems):
                raise ValueError("Panel contains images outside the requested split")
            keep = [i for i, stem in enumerate(stems) if stem in allowed]
            indices, stems = indices[keep], [stems[i] for i in keep]
        self.indices, self.stems, self.mode = indices, stems, mode
        paths = cache_paths("ubipr")
        self.raw = np.load(paths["img"], mmap_mode="r")
        self.mask = np.load(paths["mask"], mmap_mode="r")

    def __len__(self):
        return len(self.stems)

    def sample(self, position, seed=0, epoch=0):
        # A per-image RNG makes crops independent of worker scheduling.
        rng = np.random.default_rng(np.random.SeedSequence([seed, epoch, int(position), 3708]))
        if self.mode == "native" or (self.mode == "mixed" and rng.random() < 0.5):
            index = self.indices[position]
            return np.array(self.raw[index]), np.array(self.mask[index])
        stem = self.stems[position]
        path = ROOT / "ubipr1/single_eye" / (stem + ".jpg")
        bgr = cv2.imread(str(path))
        annotation = cv2.imread(str(path.with_suffix(".png")), cv2.IMREAD_GRAYSCALE)
        if bgr is None or annotation is None:
            raise OSError(f"Cannot read image/mask for {stem}")
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        labels = ubipr_mask_to_classes(annotation)
        if self.mode == "mixed":
            context = float(np.exp(rng.uniform(np.log(1.2), np.log(5.0))))
            aspect = float(rng.uniform(1.0, 1.8))
            jitter = tuple(rng.uniform(-0.04, 0.04, 2))
        else:
            context, aspect = (1.4, 1.25) if self.mode == "close" else (2.5, 1.5)
            jitter = (0.0, 0.0)
        rgb, labels = crop_eye(rgb, labels, context, aspect, jitter)
        return resize_image(rgb), resize_mask(labels)

    def batches(self, batch_size, device, seed=0, epoch=0, shuffle=False):
        order = np.arange(len(self))
        if shuffle:
            np.random.default_rng(np.random.SeedSequence([seed, epoch, 37])).shuffle(order)
        groups = [order[start:start + batch_size] for start in range(0, len(order), batch_size)]
        # Only two batches are prepared ahead, preventing unbounded raw-image RAM use.
        with ThreadPoolExecutor(max_workers=6) as image_workers, ThreadPoolExecutor(max_workers=2) as batch_workers:
            def prepare(ids):
                pairs = list(image_workers.map(lambda i: self.sample(i, seed, epoch), ids))
                return torch.from_numpy(np.stack([p[0] for p in pairs])), torch.from_numpy(np.stack([p[1] for p in pairs]))
            waiting = deque()
            cursor = 0
            for _ in range(min(2, len(groups))):
                waiting.append(batch_workers.submit(prepare, groups[cursor])); cursor += 1
            while waiting:
                x, y = waiting.popleft().result()
                if cursor < len(groups):
                    waiting.append(batch_workers.submit(prepare, groups[cursor])); cursor += 1
                yield x.to(device), y.to(device)


def validation_panel(stems, per_subject=6):
    rng = np.random.default_rng(3708)
    groups = {}
    for stem in stems:
        groups.setdefault(stem.split("_")[0], []).append(stem)
    return [str(s) for subject in sorted(groups)
            for s in rng.choice(sorted(groups[subject]), min(per_subject, len(groups[subject])), replace=False)]
