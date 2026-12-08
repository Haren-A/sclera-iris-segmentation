"""Verify the unattended follow-up stops on rejection/failure and records status."""
import json
import subprocess
from types import SimpleNamespace

import pytest

from scripts import complete_robustness as workflow


@pytest.mark.parametrize("eligible", [False, True])
def test_followup_only_reviews_a_validation_qualified_candidate(tmp_path, monkeypatch, eligible):
    out = tmp_path / "results/robustness_20261208"
    (out / "validation").mkdir(parents=True)
    (tmp_path / "results/best_model.json").write_text('{"checkpoint":"baseline.pt"}')
    (out / "validation/selection.json").write_text(json.dumps({"eligible": eligible, "checkpoint": "candidate.pt"}))
    monkeypatch.setattr(workflow, "ROOT", tmp_path)
    monkeypatch.setattr(workflow, "OUT", out)
    commands = []

    def run(command, **kwargs):
        commands.append(command)
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(workflow.subprocess, "run", run)
    workflow.main()
    status = json.loads((out / "completion_status.json").read_text())
    scripts = [stage["script"] for stage in status["stages"]]
    assert scripts == (["evaluate_robustness", "evaluate_robustness", "audit_quality_gate",
                        "review_robustness_closeup"] if eligible else ["evaluate_robustness"])
    assert status["status"] == ("evaluation_complete_pending_visual_review" if eligible
                                else "validation_rejected_candidate")
    assert "scripts/summarize_robustness.py" in commands[-1]
    assert json.loads((tmp_path / "results/best_model.json").read_text())["checkpoint"] == "baseline.pt"


def test_failed_validation_stops_followup_and_preserves_failure_status(tmp_path, monkeypatch):
    out = tmp_path / "results/robustness_20261208"
    out.mkdir(parents=True)
    (tmp_path / "results/best_model.json").write_text("{}")
    monkeypatch.setattr(workflow, "ROOT", tmp_path)
    monkeypatch.setattr(workflow, "OUT", out)
    commands = []

    def run(command, **kwargs):
        commands.append(command)
        if "scripts/evaluate_robustness.py" in command:
            raise subprocess.CalledProcessError(1, command)
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(workflow.subprocess, "run", run)
    with pytest.raises(subprocess.CalledProcessError):
        workflow.main()
    status = json.loads((out / "completion_status.json").read_text())
    assert status["status"] == "failed" and status["stages"] == []
    assert len(commands) == 2  # failed validation, then the status report
