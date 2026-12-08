"""Phase 0: verify the CUDA build of PyTorch actually computes on the GPU. Writes results/gpu_check.txt."""
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
import torch.nn.functional as F

from src.utils import RESULTS, device_banner, get_device

lines = []
log = lambda s: (print(s), lines.append(s))

smi = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"],
                     capture_output=True, text=True).stdout.strip()
log(f"nvidia-smi: {smi}")
log(f"torch.cuda.is_available(): {torch.cuda.is_available()}")
log(f"torch {torch.__version__}, built with CUDA {torch.version.cuda}, cuDNN {torch.backends.cudnn.version()}")
dev = get_device()
log(device_banner(dev))
log(f"bf16 supported: {torch.cuda.is_bf16_supported()}")

for dtype in (torch.float32, torch.bfloat16, torch.float16):
    a = torch.randn(4096, 4096, device=dev, dtype=dtype)
    b = torch.randn(4096, 4096, device=dev, dtype=dtype)
    c = a @ b  # warm-up (cuBLAS init)
    torch.cuda.synchronize(); t = time.perf_counter()
    for _ in range(10):
        c = a @ b
    torch.cuda.synchronize(); dt = time.perf_counter() - t
    tflops = 10 * 2 * 4096 ** 3 / dt / 1e12
    x = torch.randn(16, 64, 256, 256, device=dev, dtype=dtype).to(memory_format=torch.channels_last)
    w = torch.randn(64, 64, 3, 3, device=dev, dtype=dtype)
    y = F.conv2d(x, w, padding=1)
    torch.cuda.synchronize()
    log(f"{str(dtype):15s} matmul 4096^2 x10: {dt*1000:.1f} ms ({tflops:.1f} TFLOPS), conv out {tuple(y.shape)} on {y.device}, finite={torch.isfinite(y).all().item()}")

log(f"peak memory allocated: {torch.cuda.max_memory_allocated() / 2**20:.0f} MiB")
(RESULTS).mkdir(exist_ok=True)
(RESULTS / "gpu_check.txt").write_text("\n".join(lines) + "\n")
print("saved results/gpu_check.txt")
