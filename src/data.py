"""Cached uint8 data in RAM + GPU-side augmentation (no per-batch CPU work)."""
from __future__ import annotations

import math
import os
import threading
import queue
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from src.utils import DATA
from src.cache_manifest import validate_manifest

CACHE = Path(os.environ.get("CVPRO_CACHE", Path.home() / "cv_pro_cache"))
IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def cache_paths(name: str) -> dict:
    return {"img": CACHE / f"{name}_raw.npy", "prep": CACHE / f"{name}_prep.npy",
            "mask": CACHE / f"{name}_mask.npy", "glare": CACHE / f"{name}_glare.npy",
            "stems": CACHE / f"{name}_stems.txt"}


def split_indices(split: str, name: str = "ubipr") -> tuple[np.ndarray, list[str]]:
    stems = cache_paths(name)["stems"].read_text().split()
    pos = {s: i for i, s in enumerate(stems)}
    want = (DATA / "splits" / f"{split}.txt").read_text().split()
    return np.array([pos[s] for s in want]), want


def load_split(split: str, preprocessed: bool, name: str = "ubipr"):
    """Returns uint8 tensors (N,H,W,3), (N,H,W) in RAM, plus stems."""
    p = cache_paths(name)
    validate_manifest(p, preprocessed)
    idx, stems = split_indices(split, name)
    imgs = np.load(p["prep" if preprocessed else "img"], mmap_mode="r")
    masks = np.load(p["mask"], mmap_mode="r")
    order = np.argsort(idx)  # sequential reads from the memmap
    x = np.empty((len(idx),) + imgs.shape[1:], np.uint8); y = np.empty((len(idx),) + masks.shape[1:], np.uint8)
    x[order] = imgs[idx[order]]; y[order] = masks[idx[order]]
    return torch.from_numpy(x), torch.from_numpy(y), stems


def to_input(x_uint8_nhwc: torch.Tensor, device) -> torch.Tensor:
    """uint8 NHWC (cpu or cuda) -> normalised float NCHW on device, channels_last."""
    x = x_uint8_nhwc.to(device, non_blocking=True).permute(0, 3, 1, 2).float().div_(255.0)
    x = (x - IMAGENET_MEAN.to(device)) / IMAGENET_STD.to(device)
    return x.contiguous(memory_format=torch.channels_last)


class GPULoader:
    """Iterates batches from RAM tensors; a background thread pins and copies the next batch to the GPU."""

    def __init__(self, x, y, batch_size, device, shuffle=True, drop_last=True, seed=0, prefetch=3):
        self.x, self.y, self.bs, self.dev = x, y, batch_size, device
        self.shuffle, self.drop_last, self.prefetch = shuffle, drop_last, prefetch
        self.g = torch.Generator().manual_seed(seed)

    def __len__(self):
        n = len(self.x)
        return n // self.bs if self.drop_last else math.ceil(n / self.bs)

    def __iter__(self):
        n = len(self.x)
        order = torch.randperm(n, generator=self.g) if self.shuffle else torch.arange(n)
        batches = [order[i:i + self.bs] for i in range(0, n, self.bs)]
        if self.drop_last and len(batches) and len(batches[-1]) < self.bs:
            batches = batches[:-1]
        q: queue.Queue = queue.Queue(self.prefetch)
        stream = torch.cuda.Stream(device=self.dev) if self.dev.type == "cuda" else None
        stopped = threading.Event()

        def put(item):
            while not stopped.is_set():
                try:
                    q.put(item, timeout=0.1)
                    return True
                except queue.Full:
                    pass
            return False

        def worker():
            try:
                for b in batches:
                    if stopped.is_set():
                        return
                    xb, yb = self.x[b], self.y[b]
                    if stream is not None:
                        xb, yb = xb.pin_memory(), yb.pin_memory()
                        with torch.cuda.stream(stream):
                            xg = xb.to(self.dev, non_blocking=True); yg = yb.to(self.dev, non_blocking=True)
                            ev = torch.cuda.Event(); ev.record(stream)
                        # Keep pinned source tensors alive until the consumer has received the copy.
                        if not put((xg, yg, ev, xb, yb)):
                            return
                    elif not put((xb, yb, None, None, None)):
                        return
            except Exception as exc:
                put(exc)
            finally:
                put(None)

        t = threading.Thread(target=worker, daemon=True, name="cvpro-prefetch"); t.start()
        try:
            while (item := q.get()) is not None:
                if isinstance(item, Exception):
                    raise RuntimeError("Batch prefetch failed") from item
                xg, yg, ev, _, _ = item
                if ev is not None:
                    current = torch.cuda.current_stream(self.dev)
                    current.wait_event(ev)
                    xg.record_stream(current); yg.record_stream(current)
                yield xg, yg
        finally:
            stopped.set()
            t.join()
            if stream is not None:
                stream.synchronize()


class GPUAugment:
    """Joint image/mask augmentation on the GPU.
    Geometric (one affine grid per sample): h-flip (p=0.5), rotation +-15 deg, scale 0.9-1.1, shift +-6 %.
    Image: bilinear, border padding. Mask: nearest, padded with background (0).
    Photometric (image only): brightness +-0.2, contrast 0.8-1.2, saturation 0.8-1.2, hue +-0.03 turn. No vertical flip."""

    def __init__(self, rot=15.0, scale=(0.9, 1.1), shift=0.06, bright=0.2, contrast=0.2, sat=0.2, hue=0.03):
        self.rot, self.scale, self.shift = rot, scale, shift
        self.bright, self.contrast, self.sat, self.hue = bright, contrast, sat, hue

    @torch.no_grad()
    def __call__(self, x_u8_nhwc: torch.Tensor, y: torch.Tensor):
        dev = x_u8_nhwc.device
        n, h, w, _ = x_u8_nhwc.shape
        x = x_u8_nhwc.permute(0, 3, 1, 2).float().div_(255.0)
        r = lambda lo, hi: torch.empty(n, device=dev).uniform_(lo, hi)
        ang = r(-self.rot, self.rot) * math.pi / 180
        s = r(*self.scale)
        flip = torch.where(torch.rand(n, device=dev) < 0.5, -1.0, 1.0)
        tx, ty = r(-self.shift, self.shift) * 2, r(-self.shift, self.shift) * 2
        cos, sin = torch.cos(ang) / s, torch.sin(ang) / s
        ar = w / h  # rotate in pixel space, not in normalised space (keeps circles round)
        theta = torch.stack([torch.stack([cos * flip, -sin / ar, tx], 1),
                             torch.stack([sin * ar * flip, cos, ty], 1)], 1)
        grid = F.affine_grid(theta, (n, 3, h, w), align_corners=False)
        x = F.grid_sample(x, grid, mode="bilinear", padding_mode="border", align_corners=False)
        yf = F.grid_sample(y.unsqueeze(1).float(), grid, mode="nearest", padding_mode="zeros", align_corners=False)
        y = yf.squeeze(1).round().long()

        # photometric
        x = x * r(1 - self.bright, 1 + self.bright).view(n, 1, 1, 1)
        m = x.mean(dim=(1, 2, 3), keepdim=True)
        x = (x - m) * r(1 - self.contrast, 1 + self.contrast).view(n, 1, 1, 1) + m
        gray = (0.299 * x[:, 0:1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:3])
        x = (x - gray) * r(1 - self.sat, 1 + self.sat).view(n, 1, 1, 1) + gray
        x = _hue_rotate(x, r(-self.hue, self.hue) * 2 * math.pi)
        x = x.clamp_(0, 1)
        x = (x - IMAGENET_MEAN.to(dev)) / IMAGENET_STD.to(dev)
        return x.contiguous(memory_format=torch.channels_last), y


def _hue_rotate(x, ang):
    """Rotate hue by angle (radians) in YIQ space; x in [0,1], NCHW."""
    yiq = torch.tensor([[0.299, 0.587, 0.114], [0.596, -0.274, -0.322], [0.211, -0.523, 0.312]], device=x.device)
    rgb = torch.linalg.inv(yiq)
    c, s = torch.cos(ang), torch.sin(ang)
    n = x.shape[0]
    rot = torch.zeros(n, 3, 3, device=x.device)
    rot[:, 0, 0] = 1; rot[:, 1, 1] = c; rot[:, 1, 2] = -s; rot[:, 2, 1] = s; rot[:, 2, 2] = c
    mat = rgb @ rot @ yiq  # (n,3,3)
    return torch.einsum("nij,njhw->nihw", mat, x)
