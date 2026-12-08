import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import pytest
import torch
import torch.nn.functional as F

from src.losses import DiceCELoss
from src.metrics import confusion_per_image, metrics_from_counts, summarize
from src.models import build_model
from src.utils import DATA

DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ---------------- loss ----------------
def test_loss_perfect_prediction_is_near_zero():
    t = torch.randint(0, 3, (2, 16, 16))
    logits = F.one_hot(t, 3).permute(0, 3, 1, 2).float() * 50
    loss = DiceCELoss()
    assert loss(logits, t).item() < 1e-3


def test_loss_wrong_prediction_is_large_and_dice_handmade():
    t = torch.zeros(1, 4, 4, dtype=torch.long); t[0, :2] = 1  # half class 1, half class 0
    logits = torch.zeros(1, 3, 4, 4); logits[:, 2] = 50  # predict class 2 everywhere
    l = DiceCELoss()
    # soft dice: class0: inter 0, denom 0 (pred) + 8 (gt) -> (0+1)/(8+1); class1 same; class2: denom 16+0 -> 1/17
    d = 1 - np.mean([1 / 9, 1 / 9, 1 / 17])
    assert abs(l.dice_loss(logits, t).item() - d) < 1e-4
    assert l(logits, t).item() > 10


# ---------------- metrics ----------------
def test_metrics_handmade():
    gt = torch.tensor([[[0, 1, 1, 2],
                        [0, 1, 1, 2]]])
    pr = torch.tensor([[[0, 1, 0, 2],
                        [1, 1, 1, 0]]])
    c = confusion_per_image(pr, gt).numpy()
    # sclera(1): TP=3, FP=1 (pos (1,0)), FN=1 (pos (0,2)) -> IoU 3/5, Dice 6/8
    assert c[0, 1].tolist() == [3, 1, 1]
    # iris(2): TP=1, FP=0, FN=1 -> IoU 1/2
    assert c[0, 2].tolist() == [1, 0, 1]
    m = metrics_from_counts(c)
    assert m["iou_sclera"][0] == pytest.approx(0.6)
    assert m["dice_sclera"][0] == pytest.approx(0.75)
    assert m["iou_iris"][0] == pytest.approx(0.5)
    assert m["precision_iris"][0] == pytest.approx(1.0)
    assert m["recall_sclera"][0] == pytest.approx(0.75)
    assert m["miou_fg"][0] == pytest.approx(0.55)
    assert m["pixel_acc"][0] == pytest.approx(5 / 8)


def test_metrics_absent_class_is_nan_and_false_positive_is_zero():
    gt = torch.zeros(2, 4, 4, dtype=torch.long)
    pr = torch.zeros(2, 4, 4, dtype=torch.long); pr[1, 0, 0] = 2
    m = metrics_from_counts(confusion_per_image(pr, gt).numpy())
    assert np.isnan(m["iou_iris"][0])         # absent in both -> undefined, excluded
    assert m["iou_iris"][1] == 0.0            # predicted but absent in GT -> 0
    assert summarize(m)["iou_iris"] == 0.0


# ---------------- splits ----------------
def test_no_subject_in_two_splits():
    subj = {}
    for split in ("train", "val", "test"):
        stems = (DATA / "splits" / f"{split}.txt").read_text().split()
        assert stems, split
        subj[split] = {s.split("_")[0] for s in stems}
    assert not subj["train"] & subj["val"]
    assert not subj["train"] & subj["test"]
    assert not subj["val"] & subj["test"]
    assert len(subj["train"] | subj["val"] | subj["test"]) == 261


# ---------------- augmentation keeps image and mask aligned ----------------
def test_gpu_augment_alignment():
    from src.data import GPUAugment, IMAGENET_MEAN, IMAGENET_STD
    torch.manual_seed(0)
    h, w = 64, 96
    y = torch.zeros(8, h, w, dtype=torch.uint8); y[:, 20:40, 30:60] = 1; y[:, 25:35, 40:50] = 2
    # image encodes the mask in its red channel: class*100
    x = torch.stack([y * 100, y * 0, y * 0], -1).to(torch.uint8)
    aug = GPUAugment(bright=0, contrast=0, sat=0, hue=0)
    xa, ya = aug(x.to(DEV), y.to(DEV))
    red = (xa[:, 0] * IMAGENET_STD[0, 0, 0, 0].to(DEV) + IMAGENET_MEAN[0, 0, 0, 0].to(DEV)) * 255
    agree = ((red / 100).round().long() == ya).float().mean().item()
    assert agree > 0.97, agree
    assert set(ya.unique().tolist()) <= {0, 1, 2}


# ---------------- models ----------------
@pytest.mark.parametrize("name", ["unet", "attunet", "resunet34"])
def test_model_shapes(name):
    m = build_model(name, base=8, pretrained=False).to(DEV).eval()
    with torch.inference_mode():
        out = m(torch.randn(2, 3, 288, 416, device=DEV))
    assert out.shape == (2, 3, 288, 416)


# ---------------- post-processing ----------------
def test_postprocess_keeps_two_sclera_patches_and_pupil_hole():
    from src.postprocess import postprocess
    p = np.zeros((60, 100), np.uint8)
    p[20:40, 10:35] = 1            # left sclera patch (500 px)
    p[20:40, 65:85] = 1            # right sclera patch (400 px) - must be kept
    p[2:4, 2:4] = 1                # tiny sclera speck (4 px) - third component, removed
    p[15:45, 35:65] = 2            # iris disk
    p[26:34, 46:54] = 0            # pupil hole (64 px) - larger than HOLE_MAX, must stay background
    p[18, 40] = 0                  # 1-px hole in iris - filled
    p[50:52, 90:92] = 2            # stray iris blob - removed
    q = postprocess(p)
    assert (q[20:40, 10:35] == 1).all() and (q[20:40, 65:85] == 1).all()
    assert q[2:4, 2:4].sum() == 0 and q[50:52, 90:92].sum() == 0
    assert (q[26:34, 46:54] == 0).all()
    assert q[18, 40] == 2


def test_postprocess_drops_small_second_sclera_patch():
    from src.postprocess import postprocess
    p = np.zeros((60, 100), np.uint8)
    p[10:40, 5:45] = 1             # 1200 px
    p[10:15, 80:85] = 1            # 25 px < 10 % -> dropped
    q = postprocess(p)
    assert q[10:15, 80:85].sum() == 0 and (q[10:40, 5:45] == 1).all()


def test_mask_to_original_inverts_resize():
    from src.downstream import mask_to_original
    from src.preprocess import resize_mask
    for h, w in ((561, 813), (500, 800), (430, 492)):   # aspect equal-ish, wider, narrower
        m = np.zeros((h, w), np.uint8)
        m[h // 4: h // 2, w // 5: w // 2] = 1
        m[h // 3: 2 * h // 3, w // 2: 3 * w // 4] = 2
        back = mask_to_original(resize_mask(m), h, w)
        assert back.shape == (h, w)
        assert (back == m).mean() > 0.99
