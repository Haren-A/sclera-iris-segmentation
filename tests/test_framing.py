import numpy as np
import pytest

from src.framing import crop_eye, validation_panel
from src.preprocess import resize_image, resize_mask


@pytest.mark.parametrize("context,aspect,jitter", [(1.2, 1.0, (-.04, .04)), (2.5, 1.5, (0, 0)), (5.0, 1.8, (.04, -.04))])
def test_original_resolution_crop_preserves_label_alignment(context, aspect, jitter):
    mask = np.zeros((360, 540), np.uint8)
    mask[140:220, 170:370] = 1
    mask[135:225, 230:310] = 2
    mask[165:195, 255:285] = 0
    rgb = np.stack([mask * 100, mask * 0, mask * 0], axis=-1)
    image, labels = crop_eye(rgb, mask, context, aspect, jitter)
    assert np.array_equal(image[..., 0], labels * 100)
    assert (labels == 1).sum() == (mask == 1).sum()
    assert (labels == 2).sum() == (mask == 2).sum()
    resized, target = resize_image(image), resize_mask(labels)
    assert set(np.unique(target)) <= {0, 1, 2}
    assert (np.rint(resized[..., 0] / 100) == target).mean() > .97


def test_empty_annotation_crop_does_not_invent_foreground():
    image = np.full((50, 80, 3), 100, np.uint8)
    mask = np.zeros((50, 80), np.uint8)
    cropped, target = crop_eye(image, mask, 1.4, 1.25)
    assert np.array_equal(cropped, image) and not target.any()


def test_validation_panel_is_repeatable_and_covers_every_subject():
    stems = [f"C{s}_S1_I{i}_L" for s in range(4) for i in range(9)]
    panel = validation_panel(stems, per_subject=3)
    assert panel == validation_panel(list(reversed(stems)), per_subject=3)
    assert len(panel) == 12 and len(set(panel)) == 12
    assert {s.split("_")[0] for s in panel} == {"C0", "C1", "C2", "C3"}
