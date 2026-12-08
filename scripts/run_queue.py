"""Run the ablation trainings back to back. Resumes after a crash (train.py resumes from last.pt) and skips finished runs.

python scripts/run_queue.py                 # seed 0 of all five models, then seeds 1 and 2
python scripts/run_queue.py --seeds 0       # only seed 0
Model 5 (ResNet34 encoder) uses the preprocessing that won 1 vs 2 on VALIDATION (read from the seed-0 runs);
if that comparison is not available yet it is queued last within the seed.
"""
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.utils import RUNS

ABLATION = ["unet_raw", "unet_prep", "attunet_raw", "attunet_prep"]


def best_val(name, seed):
    p = RUNS / name / f"seed{seed}" / "done.json"
    return json.loads(p.read_text())["best_val_miou_fg"] if p.exists() else None


def model5_config():
    """Pick preprocessing for model 5 from mean validation mIoU of U-Net raw vs prep over finished seeds."""
    r = [best_val("unet_raw", s) for s in range(3)]; p = [best_val("unet_prep", s) for s in range(3)]
    pairs = [(a, b) for a, b in zip(r, p) if a is not None and b is not None]
    if not pairs:
        return None
    raw = sum(a for a, _ in pairs) / len(pairs); prep = sum(b for _, b in pairs) / len(pairs)
    choice = "resunet34_prep" if prep > raw else "resunet34_raw"
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results" / "model5_choice.json").write_text(json.dumps(
        {"unet_raw_val_miou": raw, "unet_prep_val_miou": prep, "seeds_used": len(pairs), "choice": choice}, indent=1))
    return choice


def run(cfg, seed, retries=2):
    for attempt in range(retries + 1):
        if (RUNS / cfg / f"seed{seed}" / "done.json").exists():
            return True
        print(f"\n=== {cfg} seed {seed} (attempt {attempt+1}) {time.strftime('%H:%M:%S')} ===", flush=True)
        t = time.time()
        r = subprocess.run([sys.executable, str(ROOT / "scripts" / "train.py"), "--config", str(ROOT / "configs" / f"{cfg}.yaml"),
                            "--seed", str(seed)])
        if r.returncode == 0:
            done = RUNS / cfg / f"seed{seed}" / "done.json"
            d = json.loads(done.read_text()); d["wall_time_s_last_attempt"] = time.time() - t
            done.write_text(json.dumps(d, indent=1))
            return True
        print(f"!!! {cfg} seed {seed} exited with {r.returncode}; retrying (resumes from last.pt)", flush=True)
    return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1])
    a = ap.parse_args()
    for seed in a.seeds:
        for cfg in ABLATION:
            run(cfg, seed)
        # fixed choice once made on seed 0 so all seeds of model 5 use the same preprocessing
        choice_file = ROOT / "results" / "model5_choice.json"
        choice = json.loads(choice_file.read_text())["choice"] if choice_file.exists() else model5_config()
        run(choice, seed)


if __name__ == "__main__":
    main()
