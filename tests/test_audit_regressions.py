"""Regression coverage for confirmed December audit defects."""
import io
import threading
import numpy as np
import pytest
import torch
from PIL import Image
from src.downstream import redness, iris_crop
from src.data import GPULoader
from src.quality import assess_quality
from src.preprocess import ubipr_mask_to_classes


def test_redness_excludes_padding_glare_and_preserves_input():
    rgb = np.full((10, 20, 3), [100, 50, 50], np.uint8)
    mask = np.ones((10, 20), bool)
    valid = mask.copy(); valid[:, :5] = False
    glare = np.zeros_like(mask); glare[:, 5:7] = True
    rgb[:, :7] = [255, 0, 0]
    r = redness(rgb, mask, glare, valid=valid, min_pixels=100)
    assert r["sri"] == pytest.approx(0.5)
    assert r["n_pixels"] == 130 and mask.all()
    assert np.isnan(redness(rgb, mask, glare, valid=valid, min_pixels=131)["sri"])


def test_mask_mapping_and_unknown_value():
    assert ubipr_mask_to_classes(np.array([[0, 85, 170, 255]], np.uint8)).tolist() == [[0, 2, 1, 0]]
    with pytest.raises(ValueError):
        ubipr_mask_to_classes(np.array([[1]], np.uint8))


def test_iris_crop_excludes_pupil_and_background():
    rgb = np.full((40, 50, 3), 100, np.uint8)
    mask = np.zeros((40, 50), bool); mask[10:30, 15:35] = True; mask[18:22, 23:27] = False
    crop = iris_crop(rgb, mask, margin=0)
    assert crop.shape == (20, 20, 3)
    assert (crop[8:12, 8:12] == 0).all()
    assert np.count_nonzero(crop[..., 0]) == mask.sum()
    assert iris_crop(rgb, np.zeros_like(mask)) is None


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_prefetch_data_and_early_close(device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    x = torch.arange(400).reshape(100, 4); y = x[:, 0]
    loader = GPULoader(x, y, 7, torch.device(device), shuffle=False, drop_last=False, prefetch=1)
    assert torch.equal(torch.cat([a.cpu() for a, _ in loader]), x)
    iterator = iter(loader); next(iterator); iterator.close()
    assert not any(t.name == "cvpro-prefetch" for t in threading.enumerate())


def test_prefetch_worker_error_reaches_consumer():
    loader = GPULoader(torch.ones(4, 2), torch.ones(1), 2, torch.device("cpu"), shuffle=False)
    with pytest.raises(RuntimeError, match="prefetch failed"):
        list(loader)


def test_quality_suppresses_no_eye_and_extreme_exposure():
    rgb = np.zeros((30, 50, 3), np.uint8)
    pred = np.zeros((30, 50), np.uint8)
    prob = np.zeros((3, 30, 50), np.float32); prob[0] = 1
    q = assess_quality(rgb, pred, prob, np.ones_like(pred, bool), np.zeros_like(pred, bool))
    assert not q["colour_valid"] and len(q["colour_invalid_reasons"]) >= 2


def test_cache_manifest_detects_mutation(tmp_path):
    from src.cache_manifest import write_manifest, validate_manifest
    paths = {k: tmp_path / (k + ".txt") for k in ("img", "mask", "stems", "prep", "glare")}
    for p in paths.values():
        p.write_text("initial")
    write_manifest(paths, "raw"); write_manifest(paths, "prep")
    validate_manifest(paths, True)
    paths["prep"].write_text("changed contents")
    with pytest.raises(ValueError, match="Cache file changed"):
        validate_manifest(paths, True)


@pytest.mark.parametrize("name", ["unet", "attunet", "resunet34"])
def test_model_has_finite_gradients(name):
    from src.models import build_model
    from src.losses import DiceCELoss
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(name, base=8, pretrained=False).to(device).train()
    x = torch.randn(2, 3, 64, 96, device=device)
    y = torch.randint(0, 3, (2, 64, 96), device=device)
    DiceCELoss()(model(x), y).backward()
    gradients = [p.grad for p in model.parameters() if p.requires_grad]
    assert all(g is not None and torch.isfinite(g).all() for g in gradients)
    assert any(g.abs().sum() > 0 for g in gradients)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
def test_fp16_scaler_step_and_resume():
    model = torch.nn.Linear(4, 2).cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=.01)
    scaler = torch.amp.GradScaler("cuda")
    before = model.weight.detach().clone()
    with torch.autocast("cuda", dtype=torch.float16):
        prediction = model(torch.ones(8, 4, device="cuda"))
    loss = prediction.float().square().mean()
    scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
    assert torch.isfinite(model.weight).all()
    # An overflow may skip the first step; lower the scale and verify a finite update.
    if torch.equal(before, model.weight):
        opt.zero_grad(); scaler = torch.amp.GradScaler("cuda", init_scale=128)
        with torch.autocast("cuda", dtype=torch.float16):
            loss = model(torch.ones(8, 4, device="cuda")).float().square().mean()
        scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
    assert not torch.equal(before, model.weight)
    restored = torch.amp.GradScaler("cuda"); restored.load_state_dict(scaler.state_dict())
    assert restored.state_dict() == scaler.state_dict()
