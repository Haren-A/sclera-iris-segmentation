"""Show project progress bars.  python scripts/progress.py   (add --watch to refresh every 30 s)"""
import argparse
import json
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "runs"; RES = ROOT / "results"
ORDER = ["unet_raw", "unet_prep", "attunet_raw", "attunet_prep", "resunet34"]
EPOCHS = 15
SEC_PER_EPOCH = {"unet": 60, "attunet": 85, "resunet34": 95}  # unthrottled estimates; replaced by measured values


def bar(frac, width=30):
    frac = max(0.0, min(1.0, frac))
    n = int(round(frac * width))
    return "[" + "#" * n + "-" * (width - n) + f"] {100*frac:5.1f}%"


def run_dir(cfg, seed):
    if cfg == "resunet34":
        for c in ("resunet34_raw", "resunet34_prep"):
            if (RUNS / c / f"seed{seed}").exists():
                return RUNS / c / f"seed{seed}"
        return None
    return RUNS / cfg / f"seed{seed}"


def epochs_done(d):
    if d is None or not (d / "log.csv").exists():
        return 0, None
    rows = (d / "log.csv").read_text().strip().splitlines()[1:]
    done = (d / "done.json").exists()
    t = [float(r.split(",")[8]) for r in rows[-3:]] if rows else []
    return (EPOCHS if done else len(rows)), (sum(t) / len(t) if t else None)


def show():
    lines = []
    total, done_ep, remaining_s = 10 * EPOCHS, 0, 0.0
    measured = {}
    status = []
    for seed in range(2):
        for cfg in ORDER:
            d = run_dir(cfg, seed)
            e, spe = epochs_done(d)
            fam = cfg.split("_")[0]
            if spe and e < EPOCHS:
                measured[fam] = spe
            elif spe and fam not in measured:
                measured[fam] = spe
            fin = d is not None and (d / "done.json").exists()
            done_ep += e
            status.append((seed, cfg, e, fin))
    for seed, cfg, e, fin in status:
        fam = cfg.split("_")[0]
        remaining_s += (EPOCHS - e) * measured.get(fam, SEC_PER_EPOCH[fam])
    train_frac = done_ep / total
    seed0 = sum(e for s, c, e, f in status if s == 0) / (5 * EPOCHS)

    phases = [("0 Environment + GPU", 1), ("1 Data audit", 1), ("2 Splits + cache", 1), ("3 Preprocessing", 1),
              ("4 Models/loss/metrics/train", 1), ("5 Training (10 runs)", train_frac),
              ("6 Evaluation", 1.0 if (RES / "ablation.csv").exists() else 0.0),
              ("7 Redness + matching", 1.0 if (RES / "matching.json").exists() else 0.0),
              ("8 Web app", 0.85 if not (ROOT / "figures/ui/ui_report.json").exists() else 1.0),
              ("9 Report + final checks", 1.0 if (RES / "final_check.md").exists() else (0.5 if (ROOT / "REPORT.md").exists() else 0.3))]
    weights = [3, 4, 3, 4, 8, 45, 10, 8, 10, 5]
    overall = sum(w * f for (_, f), w in zip(phases, weights)) / sum(weights)

    now = datetime.now()
    lines.append(f"CV_PRO - Team 37 sclera & iris segmentation       {now:%d-%m-%Y %H:%M}")
    lines.append("")
    lines.append(f"OVERALL PROJECT        {bar(overall, 40)}")
    lines.append("")
    for (name, f), w in zip(phases, weights):
        lines.append(f"  {name:28s} {bar(f)}")
    lines.append("")
    lines.append(f"TRAINING  epochs {done_ep}/{total}   seed-0 table {bar(seed0, 20)}")
    for seed in range(2):
        cells = []
        for s, cfg, e, fin in status:
            if s == seed:
                mark = "done" if fin else (f"{e:2d}/{EPOCHS}" if e else " -- ")
                cells.append(f"{cfg:12s}{mark:>6s}")
        lines.append(f"  seed {seed}: " + " | ".join(cells))
    eta = now + timedelta(seconds=remaining_s)
    lines.append("")
    lines.append(f"Training time left ~ {remaining_s/3600:.1f} h  ->  all runs finished ~ {eta:%d-%m %H:%M} "
                 f"(at the current measured speed; slower if the GPU throttles)")
    return "\n".join(lines)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--watch", action="store_true"); a = ap.parse_args()
    if not a.watch:
        print(show()); sys.exit()
    while True:
        print("\033[2J\033[H" + show(), flush=True); time.sleep(30)
