"""Review the locked candidate on the saved failure preview; never select from it."""
import base64
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import cv2
import torch

from app import server
from scripts.evaluate_robustness import verify_experiment


def main():
    result_root = ROOT / "results/robustness_20261208"
    selection_path = result_root / "validation/selection.json"
    selection = json.loads(selection_path.read_text())
    if not selection["eligible"]:
        raise RuntimeError("No candidate qualified on validation; do not choose one using the user image")
    experiment = ROOT / "runs/robustness_20261208"
    protocol = json.loads((experiment / "protocol.json").read_text())
    verify_experiment(experiment, protocol)
    candidate = ROOT / selection["checkpoint"]
    if hashlib.sha256(candidate.read_bytes()).hexdigest() != selection["checkpoint_sha256"]:
        raise RuntimeError("The candidate changed after validation selection")
    # This is the saved app display image, not a claim of original-upload byte identity.
    image_path = ROOT / "results/red_eye_review_20261208/original.png"
    image_bytes = image_path.read_bytes()
    rgb = server.decode_upload(image_bytes)
    baseline = json.loads((ROOT / "results/best_model.json").read_text())
    output = result_root / "closeup_review"
    output.mkdir(parents=True, exist_ok=True)
    summary = {
        "input": str(image_path.relative_to(ROOT)),
        "input_sha256": hashlib.sha256(image_bytes).hexdigest(),
        "provenance": "Saved app display preview; may differ from original uploaded bytes through re-encoding.",
        "selection_sha256": hashlib.sha256(selection_path.read_bytes()).hexdigest(),
        "limits": "Qualitative review after validation-only selection. No ground-truth mask or clinical grade. "
                  "An available or higher colour reading does not prove correct segmentation or severity.",
        "models": {},
    }
    cv2.setNumThreads(1)
    for label, checkpoint in (("deployed_baseline", ROOT / baseline["checkpoint"]), ("selected_candidate", candidate)):
        engine = server.Engine(checkpoint=checkpoint)
        response = server.clean_json(server.run_pipeline(rgb, False, engine=engine))
        folder = output / label
        folder.mkdir(exist_ok=True)
        (folder / "response.json").write_text(json.dumps(response, indent=2, allow_nan=False), encoding="utf-8")
        for name, data_url in response["images"].items():
            if data_url is not None:
                header, payload = data_url.split(",", 1)
                extension = ".jpg" if "image/jpeg" in header else ".png"
                (folder / (name + extension)).write_bytes(base64.b64decode(payload))
        summary["models"][label] = {
            "checkpoint": str(checkpoint.relative_to(ROOT)),
            "checkpoint_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
            "redness": response["redness"], "quality": response["quality"],
            "area_fraction": response["area_fraction"],
        }
        del engine
        torch.cuda.empty_cache()
    (output / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
