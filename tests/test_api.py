"""API tests. Uses results/best_model.json, or CVPRO_CKPT if set. Skipped if no checkpoint exists yet."""
import io
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "app"))
import cv2
import numpy as np
import pytest

if not (os.environ.get("CVPRO_CKPT") or (ROOT / "results" / "best_model.json").exists()):
    pytest.skip("no checkpoint yet", allow_module_level=True)

from fastapi.testclient import TestClient

import server  # app/server.py

server.ENGINE = server.Engine()
server.SAMPLES = server._pick_samples()
server.REDNESS_REF = server._redness_reference()
client = TestClient(server.app)
TEST_STEM = (ROOT / "data" / "splits" / "test.txt").read_text().split()[0]
IMG = (ROOT / "ubipr1" / "single_eye" / f"{TEST_STEM}.jpg").read_bytes()


def png(arr):
    return cv2.imencode(".png", arr)[1].tobytes()


def test_health():
    r = client.get("/api/health").json()
    assert r["status"] == "ok" and r["device"] in ("cuda", "cpu")


def test_segment_real_image():
    r = client.post("/api/segment", files={"file": ("eye.jpg", IMG, "image/jpeg")})
    assert r.status_code == 200, r.text
    d = r.json()
    for k in ("original", "preprocessed", "glare", "mask", "overlay"):
        assert d["images"][k].startswith("data:image/")
    assert 0 <= d["area_fraction"]["sclera"] <= 1 and 0 <= d["area_fraction"]["iris"] <= 1
    assert d["inference_ms"] > 0 and d["device"] in ("cuda", "cpu")


def test_segment_with_ground_truth_sample():
    s = client.get("/api/samples").json()[0]
    img = client.get(s["image"]).content
    d = client.post("/api/segment", files={"file": ("s.jpg", img, "image/jpeg")}, data={"sample_id": s["id"]}).json()
    assert "ground_truth_iou" in d and "ground_truth" in d["images"]


@pytest.mark.parametrize("payload,code", [
    (b"not an image at all", "not_image"),
    (b"", "empty"),
])
def test_bad_files(payload, code):
    r = client.post("/api/segment", files={"file": ("x.jpg", payload, "image/jpeg")})
    assert r.status_code >= 400 and r.json()["detail"]["code"] == code


def test_tiny_grey_flat_portrait():
    tiny = np.random.default_rng(0).integers(0, 255, (40, 60, 3), np.uint8)
    assert client.post("/api/segment", files={"file": ("t.png", png(tiny), "image/png")}).json()["detail"]["code"] == "too_small"
    grey = np.random.default_rng(0).integers(0, 255, (300, 450), np.uint8)
    assert client.post("/api/segment", files={"file": ("g.png", png(grey), "image/png")}).json()["detail"]["code"] == "grayscale"
    flat = np.full((300, 450, 3), 128, np.uint8)
    assert client.post("/api/segment", files={"file": ("f.png", png(flat), "image/png")}).json()["detail"]["code"] == "flat"
    portrait = np.random.default_rng(0).integers(0, 255, (600, 400, 3), np.uint8)
    assert client.post("/api/segment", files={"file": ("p.png", png(portrait), "image/png")}).json()["detail"]["code"] == "portrait"


def test_too_large():
    big = b"\xff\xd8" + b"0" * (10 * 1024 * 1024 + 10)
    assert client.post("/api/segment", files={"file": ("b.jpg", big, "image/jpeg")}).status_code == 413


def test_model_info_reads_results():
    d = client.get("/api/model-info").json()
    assert "model" in d and "figures" in d


def test_model_info_distinguishes_override_from_published_baseline(monkeypatch):
    import json
    published = json.loads((ROOT / "results/best_model.json").read_text())
    monkeypatch.setattr(server.ENGINE, "ckpt_path", ROOT / published["checkpoint"])
    assert client.get("/api/model-info").json()["baseline_results_match_active_checkpoint"] is True
    monkeypatch.setattr(server.ENGINE, "ckpt_path", ROOT / "runs/experiment/seed0/best.pt")
    response = client.get("/api/model-info").json()
    assert response["baseline_results_match_active_checkpoint"] is False
    assert response["best_model"] == published


def test_sample_binding_rejects_same_size_different_photo():
    s = client.get("/api/samples").json()[0]
    im = cv2.imdecode(np.frombuffer(client.get(s["image"]).content, np.uint8), cv2.IMREAD_COLOR)
    im = 255 - im
    r = client.post("/api/segment", files={"file": ("changed.png", png(im), "image/png")}, data={"sample_id": s["id"]})
    assert r.status_code == 422 and r.json()["detail"]["code"] == "sample_mismatch"


def test_exif_orientation_is_applied_before_aspect_check():
    from PIL import Image
    rgb = np.random.default_rng(20).integers(0, 255, (450, 300, 3), np.uint8)
    image = Image.fromarray(rgb); exif = Image.Exif(); exif[274] = 6
    buf = io.BytesIO(); image.save(buf, format="JPEG", exif=exif)
    decoded = server.decode_upload(buf.getvalue())
    assert decoded.shape == (300, 450, 3)
    raw = cv2.imdecode(np.frombuffer(buf.getvalue(), np.uint8), cv2.IMREAD_UNCHANGED)
    expected = cv2.rotate(cv2.cvtColor(raw, cv2.COLOR_BGR2RGB), cv2.ROTATE_90_CLOCKWISE)
    np.testing.assert_array_equal(decoded, expected)


def test_dimension_limit_precedes_decode(monkeypatch):
    from PIL import Image
    buf = io.BytesIO(); Image.new("RGB", (8193, 96)).save(buf, format="PNG")
    monkeypatch.setattr(cv2, "imdecode", lambda *a: pytest.fail("must reject before decoding"))
    r = client.post("/api/segment", files={"file": ("huge.png", buf.getvalue(), "image/png")})
    assert r.status_code == 413 and r.json()["detail"]["code"] == "dimensions"


def test_comparison_checkpoint_and_unknown_model():
    r = client.post("/api/segment", files={"file": ("eye.jpg", IMG, "image/jpeg")}, data={"comparison_config": "unet_prep"})
    assert r.status_code == 200, r.text
    assert r.json()["preprocessed_for_model"] is True
    assert "unet_prep" in r.json()["checkpoint"]
    r = client.post("/api/segment", files={"file": ("eye.jpg", IMG, "image/jpeg")}, data={"comparison_config": "../../bad"})
    assert r.status_code == 422


def test_cpu_pipeline(monkeypatch):
    import torch
    monkeypatch.setattr(server, "get_device", lambda **kwargs: torch.device("cpu"))
    previous_threads = torch.get_num_threads()
    try:
        torch.set_num_threads(4)
        engine = server.Engine()
        result = server.run_pipeline(server.decode_upload(IMG), False, engine=engine)
        assert result["device"] == "cpu" and result["images"]["mask"].startswith("data:image/png")
    finally:
        torch.set_num_threads(previous_threads)


def test_no_eye_pipeline_suppresses_colour(monkeypatch):
    def background_only(rgb):
        probability = np.zeros((3,) + rgb.shape[:2], np.float32); probability[0] = 1
        return probability, 1.0
    monkeypatch.setattr(server.ENGINE, "infer", background_only)
    r = client.post("/api/segment", files={"file": ("eye.jpg", IMG, "image/jpeg")})
    assert r.status_code == 200
    result = r.json()
    assert result["redness"]["sri"] is None and not result["redness"]["valid"]
    assert result["images"]["measurement"] is None and result["images"]["iris_crop"] is None
    assert result["redness"]["invalid_reasons"]


def test_fragmented_iris_withholds_colour_even_with_confident_sclera(monkeypatch):
    def fragmented(rgb):
        labels = np.zeros(rgb.shape[:2], np.uint8)
        labels[80:110, 60:90] = 1
        labels[80:110, 100:130] = 2
        labels[80:110, 150:180] = 2
        probability = np.eye(3, dtype=np.float32)[labels].transpose(2, 0, 1)
        return probability, 1.0
    monkeypatch.setattr(server.ENGINE, "infer", fragmented)
    for cleanup in ("false", "true"):
        r = client.post("/api/segment", files={"file": ("eye.jpg", IMG, "image/jpeg")},
                        data={"postprocess": cleanup})
        assert r.status_code == 200
        result = r.json()
        assert result["quality"]["large_iris_regions"] == 2
        assert result["redness"]["sclera_pixels_used"] >= 100
        assert not result["redness"]["valid"] and result["redness"]["sri"] is None
        assert result["redness"]["a_star"] is None and result["redness"]["b_star"] is None
        assert result["images"]["measurement"] is None
        assert any("fragmented" in reason for reason in result["redness"]["invalid_reasons"])
