"""Shared helpers: device, seeding, paths, GPU stats."""
from __future__ import annotations

import os
import random
import subprocess
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"
RUNS = ROOT / "runs"

CLASS_NAMES = ["background", "sclera", "iris"]
NUM_CLASSES = 3
FG_CLASSES = [1, 2]


def get_device(allow_cpu: bool = False) -> torch.device:
    """Return the CUDA device. Raises if CUDA is missing unless allow_cpu (app fallback only)."""
    if torch.cuda.is_available():
        dev = torch.device("cuda")
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        return dev
    if allow_cpu:
        return torch.device("cpu")
    raise RuntimeError(
        "CUDA is not available. Training/evaluation must run on the GPU. "
        f"torch={torch.__version__}, built with CUDA={torch.version.cuda}"
    )


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)


def amp_dtype() -> torch.dtype:
    if torch.cuda.is_available() and torch.cuda.is_bf16_supported():
        return torch.bfloat16
    return torch.float16


def gpu_stats() -> dict:
    """Utilisation, temperature, SM clock, power via nvidia-smi (cheap; call sparingly)."""
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=utilization.gpu,temperature.gpu,clocks.sm,power.draw,memory.used",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=5).stdout.strip().split(",")
        u, t, c, p, m = [x.strip() for x in out]
        return {"util": float(u), "temp": float(t), "sm_clock": float(c), "power": float(p), "mem_used": float(m)}
    except Exception:
        return {}


def device_banner(device: torch.device) -> str:
    if device.type == "cuda":
        p = torch.cuda.get_device_properties(device)
        return f"device=cuda:{device.index or 0} ({p.name}, {p.total_memory / 2**30:.1f} GiB), torch {torch.__version__}, CUDA {torch.version.cuda}"
    return f"device=cpu, torch {torch.__version__}"
