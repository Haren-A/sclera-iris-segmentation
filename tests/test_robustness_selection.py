"""Keep incomplete/tampered experiments and one-seed wins out of selection."""
import copy
import hashlib
import json

import pytest

from scripts.evaluate_robustness import selection_from_validation, verify_experiment


def validation_results():
    def views(native, close, medium):
        return {name: {"miou_fg": value} for name, value in
                (("native", native), ("close", close), ("medium", medium))}
    return {f"{mode}_seed{seed}": views(*values)
            for seed in (0, 1)
            for mode, values in (("baseline", (.8, .1, .7)),
                                 ("native", (.81, .12, .72)),
                                 ("mixed", (.8 + seed * .001, .8, .8)))}


SETTINGS = {"seeds": [0, 1], "epochs": 8, "max_native_miou_drop": .005,
            "min_stress_miou_gain": .05}


def test_full_validation_requires_both_seeds_and_matched_control_improvement():
    results = validation_results()
    decision = selection_from_validation(results, SETTINGS)
    assert decision["eligible"] and decision["selected_seed"] == 1
    # A large framing improvement cannot excuse a native-domain regression.
    results["mixed_seed0"]["native"]["miou_fg"] = .79
    decision = selection_from_validation(results, SETTINGS)
    assert not decision["eligible"] and decision["selected_seed"] is None
    # Nor can a result explained entirely by continued native-only training.
    results = validation_results()
    results["native_seed1"] = copy.deepcopy(results["mixed_seed1"])
    assert not selection_from_validation(results, SETTINGS)["eligible"]


def test_full_validation_requires_minimum_framing_gain():
    results = validation_results()
    results["mixed_seed1"]["close"]["miou_fg"] = .13
    results["mixed_seed1"]["medium"]["miou_fg"] = .73
    assert not selection_from_validation(results, SETTINGS)["eligible"]


@pytest.fixture
def completed_experiment(tmp_path):
    protocol = {"settings": SETTINGS, "split_hashes": {}, "source_hashes": {}}
    experiment = tmp_path / "runs/experiment"
    for split in ("train", "val", "test"):
        path = tmp_path / f"data/splits/{split}.txt"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(split)
        protocol["split_hashes"][split] = hashlib.sha256(path.read_bytes()).hexdigest()
    for seed in SETTINGS["seeds"]:
        parent = tmp_path / f"runs/resunet34_raw/seed{seed}/best.pt"
        parent.parent.mkdir(parents=True)
        parent.write_bytes(f"baseline{seed}".encode())
        protocol["source_hashes"][f"seed{seed}"] = hashlib.sha256(parent.read_bytes()).hexdigest()
        for mode in ("mixed", "native"):
            run = experiment / mode / f"seed{seed}"
            run.mkdir(parents=True)
            (run / "best.pt").write_bytes(b"candidate")
            (run / "done.json").write_text(json.dumps({"epochs_completed": 8, "smoke_only": False,
                "budget_reached": False, "mode": mode, "seed": seed}))
    verify_experiment(experiment, protocol, tmp_path)
    return tmp_path, experiment, protocol


@pytest.mark.parametrize("changed", ["data/splits/test.txt", "runs/resunet34_raw/seed1/best.pt"])
def test_changed_frozen_artifacts_fail_before_evaluation(completed_experiment, changed):
    root, experiment, protocol = completed_experiment
    (root / changed).write_bytes(b"changed")
    with pytest.raises(RuntimeError, match="changed"):
        verify_experiment(experiment, protocol, root)


def test_incomplete_control_fails_before_evaluation(completed_experiment):
    root, experiment, protocol = completed_experiment
    done_path = experiment / "native/seed1/done.json"
    done = json.loads(done_path.read_text())
    done["epochs_completed"] = 4
    done_path.write_text(json.dumps(done))
    with pytest.raises(RuntimeError, match="incomplete"):
        verify_experiment(experiment, protocol, root)
