"""Finish the frozen experiment after training, stopping on any failed stage.

Does not promote a checkpoint or change the historical ablation results.
"""
import hashlib
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/robustness_20261208"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    selector = ROOT / "results/best_model.json"
    selector_hash = hashlib.sha256(selector.read_bytes()).hexdigest()
    status = {"started_utc": datetime.now(timezone.utc).isoformat(), "stages": [],
              "status": "running", "baseline_selector_sha256": selector_hash}

    def save():
        (OUT / "completion_status.json").write_text(json.dumps(status, indent=2), encoding="utf-8")

    def run(script, *args):
        command = [sys.executable, "-B", "-u", f"scripts/{script}.py", *args]
        print("Running: " + " ".join(command), flush=True)
        save()
        subprocess.run(command, cwd=ROOT, check=True)
        status["stages"].append({"script": script, "args": list(args), "status": "passed"})
        save()

    save()
    try:
        run("evaluate_robustness", "--stage", "validation")
        selection = json.loads((OUT / "validation/selection.json").read_text())
        if selection["eligible"]:
            run("evaluate_robustness", "--stage", "holdout")
            run("audit_quality_gate", "--checkpoint", selection["checkpoint"],
                "--out", str(OUT / "candidate_quality"))
            run("review_robustness_closeup")
            status["status"] = "evaluation_complete_pending_visual_review"
        else:
            status["status"] = "validation_rejected_candidate"
        if hashlib.sha256(selector.read_bytes()).hexdigest() != selector_hash:
            raise RuntimeError("The baseline app selector changed during evaluation")
    except Exception as exc:
        status["status"] = "failed"
        status["error"] = str(exc)
        raise
    finally:
        status["finished_utc"] = datetime.now(timezone.utc).isoformat()
        save()
        subprocess.run([sys.executable, "-B", "scripts/summarize_robustness.py"], cwd=ROOT, check=True)


if __name__ == "__main__":
    main()
