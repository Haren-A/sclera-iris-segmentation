"""Validation-only selection followed by a separate, fixed holdout comparison.

No deployment files or historical tables are overwritten. The already-inspected
external dataset must not be described as a new untouched holdout.
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import cv2
import numpy as np
import pandas as pd
import torch

from scripts.evaluate import load_model
from src.data import to_input
from src.framing import FramingData
from src.metrics import confusion_per_image, metrics_from_counts, summarize
from src.utils import amp_dtype, get_device


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf-8")


@torch.inference_mode()
def evaluate_run(run, split, tag, out, device):
    model, _, checkpoint = load_model(run, device)
    results = {}
    for view in ("native", "close", "medium"):
        data = FramingData(split, view)
        counts = []
        for images, labels in data.batches(16, device):
            with torch.autocast("cuda", dtype=amp_dtype()):
                prediction = model(to_input(images, device)).argmax(1)
            counts.append(confusion_per_image(prediction, labels.long()).cpu())
        metrics = metrics_from_counts(torch.cat(counts).numpy())
        averages = summarize(metrics)
        results[view] = {key: float(averages[key]) for key in ("miou_fg", "iou_sclera", "iou_iris", "mdice_fg")}
        frame = pd.DataFrame(metrics)
        frame.insert(0, "stem", data.stems)
        frame.to_csv(out / f"{tag}_{view}.csv", index=False)
        print(f"{split} {tag} {view}: mIoU={results[view]['miou_fg']:.5f}", flush=True)
    results["checkpoint_epoch"] = checkpoint["epoch"] + 1
    results["checkpoint_sha256"] = hashlib.sha256((run / "best.pt").read_bytes()).hexdigest()
    del model, checkpoint
    torch.cuda.empty_cache()
    return results


def stress(values):
    return (values["close"]["miou_fg"] + values["medium"]["miou_fg"]) / 2


def verify_experiment(experiment, protocol, root=ROOT):
    """Fail before evaluation if the frozen data or matched runs are incomplete."""
    settings = protocol["settings"]
    for split in ("train", "val", "test"):
        actual = hashlib.sha256((root / f"data/splits/{split}.txt").read_bytes()).hexdigest()
        if actual != protocol["split_hashes"][split]:
            raise RuntimeError(f"Frozen {split} split changed after the experiment began")
    for seed in settings["seeds"]:
        parent = root / f"runs/resunet34_raw/seed{seed}/best.pt"
        if hashlib.sha256(parent.read_bytes()).hexdigest() != protocol["source_hashes"][f"seed{seed}"]:
            raise RuntimeError(f"Baseline seed {seed} checkpoint changed after the experiment began")
        for mode in ("mixed", "native"):
            run = experiment / mode / f"seed{seed}"
            if not (run / "done.json").exists() or not (run / "best.pt").exists():
                raise RuntimeError(f"Matched experiment is incomplete: {mode} seed {seed}")
            done = json.loads((run / "done.json").read_text())
            if (done["epochs_completed"] != settings["epochs"] or done["smoke_only"]
                    or done.get("budget_reached") or done["mode"] != mode or done["seed"] != seed):
                raise RuntimeError(f"Matched experiment is incomplete or inconsistent: {mode} seed {seed}")


def selection_from_validation(results, settings):
    checks = []
    for seed in settings["seeds"]:
        baseline, mixed, control = (results[f"{mode}_seed{seed}"] for mode in ("baseline", "mixed", "native"))
        native_delta = mixed["native"]["miou_fg"] - baseline["native"]["miou_fg"]
        gain = stress(mixed) - stress(baseline)
        control_gain = stress(mixed) - stress(control)
        checks.append({"seed": seed, "native_miou_delta": native_delta, "stress_miou_gain": gain,
                       "stress_gain_vs_matched_control": control_gain,
                       "meets_requirements": native_delta >= -settings["max_native_miou_drop"]
                       and gain >= settings["min_stress_miou_gain"] and control_gain > 0})
    eligible = all(row["meets_requirements"] for row in checks)
    chosen_seed = max(settings["seeds"], key=lambda s: .5 * results[f"mixed_seed{s}"]["native"]["miou_fg"]
                      + .5 * stress(results[f"mixed_seed{s}"])) if eligible else None
    return {"eligible": eligible, "selected_seed": chosen_seed, "checks": checks,
            "selection_data": "Only complete UBIPr validation views; no test/MASD/user-image scores used.",
            "claim_limit": "Synthetic annotated crops assess framing robustness, not arbitrary real-camera correctness."}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=("validation", "holdout"), required=True)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    experiment = ROOT / "runs/robustness_20261208"
    protocol = json.loads((experiment / "protocol.json").read_text())
    settings = protocol["settings"]
    verify_experiment(experiment, protocol)
    out = ROOT / "results/robustness_20261208" / args.stage
    out.mkdir(parents=True, exist_ok=True)
    device = get_device()
    if args.stage == "validation":
        results = {}
        for seed in settings["seeds"]:
            for mode in ("baseline", "mixed", "native"):
                run = (ROOT / "runs/resunet34_raw" / f"seed{seed}" if mode == "baseline"
                       else experiment / mode / f"seed{seed}")
                tag = f"{mode}_seed{seed}"
                results[tag] = evaluate_run(run, "val", tag, out, device)
                write_json(out / "summary.json", results)
        decision = selection_from_validation(results, settings)
        if decision["eligible"]:
            decision["checkpoint"] = f"runs/robustness_20261208/mixed/seed{decision['selected_seed']}/best.pt"
            decision["checkpoint_sha256"] = results[f"mixed_seed{decision['selected_seed']}"]["checkpoint_sha256"]
        write_json(out / "selection.json", decision)
        print(json.dumps(decision, indent=2), flush=True)
    else:
        decision = json.loads((out.parent / "validation/selection.json").read_text())
        if not decision["eligible"]:
            raise RuntimeError("Validation did not qualify a candidate. Baseline stays deployed.")
        seed = decision["selected_seed"]
        candidate = ROOT / decision["checkpoint"]
        if hashlib.sha256(candidate.read_bytes()).hexdigest() != decision["checkpoint_sha256"]:
            raise RuntimeError("Selected checkpoint changed after validation")
        results = {}
        for mode, run in (("baseline", ROOT / "runs/resunet34_raw" / f"seed{seed}"),
                          ("mixed", candidate.parent), ("native", experiment / "native" / f"seed{seed}")):
            results[mode] = evaluate_run(run, "test", mode, out, device)
            write_json(out / "summary.json", results)
        print("Fixed-candidate holdout comparison complete. No test-based retuning performed.", flush=True)


if __name__ == "__main__":
    main()
