#!/usr/bin/env python

"""Tests for loss functions and IoU in `geoai.landcover_train` module."""

import unittest

import pytest
import torch
from PIL import Image

from geoai.landcover_train import (
    DiceLoss,
    FocalLoss,
    LandcoverCrossEntropyLoss,
    TverskyLoss,
    UnifiedFocalLoss,
    evaluate_sparse_iou,
    get_landcover_loss_function,
    landcover_iou,
)


class TestFocalLoss(unittest.TestCase):
    """Tests for the FocalLoss class."""

    def setUp(self):
        """Set up small test tensors."""
        self.num_classes = 3
        self.batch_size = 2
        self.h, self.w = 4, 4
        # Logits: (N, C, H, W)
        self.inputs = torch.randn(self.batch_size, self.num_classes, self.h, self.w)
        # Targets: (N, H, W)
        self.targets = torch.randint(
            0, self.num_classes, (self.batch_size, self.h, self.w)
        )

    def test_forward_returns_scalar(self):
        """Test that forward pass returns a scalar loss with mean reduction."""
        loss_fn = FocalLoss()
        loss = loss_fn(self.inputs, self.targets)
        self.assertEqual(loss.dim(), 0)

    def test_gamma_zero_approaches_ce(self):
        """Test that gamma=0 makes focal loss equivalent to CE loss."""
        focal = FocalLoss(alpha=1.0, gamma=0.0)
        ce = torch.nn.CrossEntropyLoss()
        focal_val = focal(self.inputs, self.targets)
        ce_val = ce(self.inputs, self.targets)
        self.assertAlmostEqual(focal_val.item(), ce_val.item(), places=4)

    def test_reduction_sum(self):
        """Test sum reduction returns a larger value than mean."""
        loss_mean = FocalLoss(reduction="mean")(self.inputs, self.targets)
        loss_sum = FocalLoss(reduction="sum")(self.inputs, self.targets)
        # Sum should be >= mean for positive losses
        self.assertGreaterEqual(loss_sum.item(), loss_mean.item())

    def test_reduction_none(self):
        """Test none reduction returns per-element losses."""
        loss_fn = FocalLoss(reduction="none")
        loss = loss_fn(self.inputs, self.targets)
        self.assertEqual(loss.shape, (self.batch_size, self.h, self.w))

    def test_with_class_weights(self):
        """Test focal loss with per-class weights."""
        weights = torch.tensor([1.0, 2.0, 0.5])
        loss_fn = FocalLoss(weight=weights)
        loss = loss_fn(self.inputs, self.targets)
        self.assertEqual(loss.dim(), 0)
        self.assertGreater(loss.item(), 0.0)

    def test_ignore_index(self):
        """Test focal loss ignores specified class index."""
        loss_fn = FocalLoss(ignore_index=0)
        loss = loss_fn(self.inputs, self.targets)
        self.assertEqual(loss.dim(), 0)


class TestLandcoverCrossEntropyLoss(unittest.TestCase):
    """Tests for the LandcoverCrossEntropyLoss class."""

    def setUp(self):
        """Set up test tensors."""
        self.num_classes = 3
        self.inputs = torch.randn(2, self.num_classes, 4, 4)
        self.targets = torch.randint(0, self.num_classes, (2, 4, 4))

    def test_forward_returns_scalar(self):
        """Test basic forward pass returns scalar loss with int ignore_index."""
        loss_fn = LandcoverCrossEntropyLoss(ignore_index=-100)
        loss = loss_fn(self.inputs, self.targets)
        self.assertEqual(loss.dim(), 0)
        self.assertGreater(loss.item(), 0.0)

    def test_ignore_index_int(self):
        """Test that integer ignore_index is preserved."""
        loss_fn = LandcoverCrossEntropyLoss(ignore_index=0)
        self.assertEqual(loss_fn.ignore_index, 0)

    def test_ignore_index_negative(self):
        """Test that negative ignore_index is preserved."""
        loss_fn = LandcoverCrossEntropyLoss(ignore_index=-100)
        self.assertEqual(loss_fn.ignore_index, -100)

    def test_with_class_weights(self):
        """Test loss with per-class weights and int ignore_index."""
        weights = torch.tensor([1.0, 2.0, 0.5])
        loss_fn = LandcoverCrossEntropyLoss(weight=weights, ignore_index=-100)
        loss = loss_fn(self.inputs, self.targets)
        self.assertEqual(loss.dim(), 0)


class TestDiceLoss(unittest.TestCase):
    """Tests for the DiceLoss class."""

    def setUp(self):
        """Set up small test tensors."""
        self.num_classes = 3
        self.batch_size = 2
        self.h, self.w = 4, 4
        self.inputs = torch.randn(self.batch_size, self.num_classes, self.h, self.w)
        self.targets = torch.randint(
            0, self.num_classes, (self.batch_size, self.h, self.w)
        )

    def test_forward_returns_scalar(self):
        """Test that forward pass returns a scalar loss."""
        loss_fn = DiceLoss()
        loss = loss_fn(self.inputs, self.targets)
        self.assertEqual(loss.dim(), 0)
        self.assertGreater(loss.item(), 0.0)

    def test_perfect_prediction_low_loss(self):
        """Test that near-perfect predictions yield low loss."""
        # Create one-hot logits that match targets exactly
        one_hot = (
            torch.nn.functional.one_hot(self.targets, self.num_classes)
            .permute(0, 3, 1, 2)
            .float()
        )
        logits = one_hot * 100.0  # large logits → near-1.0 softmax
        loss_fn = DiceLoss()
        loss = loss_fn(logits, self.targets)
        self.assertLess(loss.item(), 0.05)

    def test_with_class_weights(self):
        """Test Dice loss with per-class weights."""
        weights = torch.tensor([1.0, 2.0, 0.5])
        loss_fn = DiceLoss(weight=weights)
        loss = loss_fn(self.inputs, self.targets)
        self.assertEqual(loss.dim(), 0)
        self.assertGreater(loss.item(), 0.0)

    def test_ignore_index(self):
        """Test that ignored pixels do not affect the loss."""
        targets = self.targets.clone()
        targets[:, 0, :] = 255  # mark first row as ignored
        loss_fn = DiceLoss(ignore_index=255)

        loss = loss_fn(self.inputs, targets)
        self.assertEqual(loss.dim(), 0)
        self.assertTrue(torch.isfinite(loss))

        # Changing logits at ignored positions should not change the loss
        inputs_perturbed = self.inputs.clone()
        ignore_mask = (targets == 255).unsqueeze(1).expand_as(inputs_perturbed)
        inputs_perturbed[ignore_mask] = torch.randn_like(inputs_perturbed[ignore_mask])
        loss_perturbed = loss_fn(inputs_perturbed, targets)
        self.assertAlmostEqual(loss.item(), loss_perturbed.item(), places=6)


class TestTverskyLoss(unittest.TestCase):
    """Tests for the TverskyLoss class."""

    def setUp(self):
        """Set up small test tensors."""
        self.num_classes = 3
        self.batch_size = 2
        self.h, self.w = 4, 4
        self.inputs = torch.randn(self.batch_size, self.num_classes, self.h, self.w)
        self.targets = torch.randint(
            0, self.num_classes, (self.batch_size, self.h, self.w)
        )

    def test_forward_returns_scalar(self):
        """Test that forward pass returns a scalar loss."""
        loss_fn = TverskyLoss()
        loss = loss_fn(self.inputs, self.targets)
        self.assertEqual(loss.dim(), 0)
        self.assertGreater(loss.item(), 0.0)

    def test_equals_dice_when_symmetric(self):
        """Test that alpha=beta=0.5 matches DiceLoss (with smooth near zero)."""
        torch.manual_seed(42)
        inputs = torch.randn(2, self.num_classes, 4, 4)
        targets = torch.randint(0, self.num_classes, (2, 4, 4))
        eps = 1e-7
        dice_loss = DiceLoss(smooth=eps)(inputs, targets)
        tversky_loss = TverskyLoss(alpha=0.5, beta=0.5, smooth=eps)(inputs, targets)
        self.assertAlmostEqual(dice_loss.item(), tversky_loss.item(), places=4)

    def test_asymmetric_weights_differ(self):
        """Test that asymmetric alpha/beta produces different loss."""
        # Use a hand-crafted example where the difference is guaranteed:
        # logits that predict class 0 everywhere, but target has class 1,
        # so there are non-zero FP and FN that alpha/beta weigh differently.
        inputs = torch.zeros(1, self.num_classes, 4, 4)
        inputs[:, 0, :, :] = 10.0  # strongly predict class 0
        targets = torch.ones(1, 4, 4, dtype=torch.long)  # ground truth is class 1
        symmetric = TverskyLoss(alpha=0.5, beta=0.5)(inputs, targets)
        asymmetric = TverskyLoss(alpha=0.3, beta=0.7)(inputs, targets)
        self.assertNotAlmostEqual(symmetric.item(), asymmetric.item(), places=4)

    def test_ignore_index(self):
        """Test that ignored pixels do not contribute."""
        targets = self.targets.clone()
        targets[:, 0, :] = 255
        loss_fn = TverskyLoss(ignore_index=255)
        loss = loss_fn(self.inputs, targets)
        self.assertEqual(loss.dim(), 0)
        self.assertTrue(torch.isfinite(loss))

    def test_with_class_weights(self):
        """Test Tversky loss with per-class weights."""
        weights = torch.tensor([1.0, 2.0, 0.5])
        loss_fn = TverskyLoss(weight=weights)
        loss = loss_fn(self.inputs, self.targets)
        self.assertEqual(loss.dim(), 0)


class TestUnifiedFocalLoss(unittest.TestCase):
    """Tests for the UnifiedFocalLoss class."""

    def setUp(self):
        """Set up small test tensors."""
        self.num_classes = 3
        self.batch_size = 2
        self.h, self.w = 4, 4
        self.inputs = torch.randn(self.batch_size, self.num_classes, self.h, self.w)
        self.targets = torch.randint(
            0, self.num_classes, (self.batch_size, self.h, self.w)
        )

    def test_forward_returns_scalar(self):
        """Test that forward pass returns a scalar loss."""
        loss_fn = UnifiedFocalLoss()
        loss = loss_fn(self.inputs, self.targets)
        self.assertEqual(loss.dim(), 0)
        self.assertGreater(loss.item(), 0.0)

    def test_lambda_one_is_pure_distribution(self):
        """Test that lambda=1 produces only the distribution component."""
        ufl = UnifiedFocalLoss(lambda_=1.0, gamma=0.75)
        loss = ufl(self.inputs, self.targets)
        self.assertEqual(loss.dim(), 0)
        self.assertTrue(torch.isfinite(loss))

    def test_lambda_zero_is_pure_region(self):
        """Test that lambda=0 produces only the region component."""
        ufl = UnifiedFocalLoss(lambda_=0.0, gamma=0.75)
        loss = ufl(self.inputs, self.targets)
        self.assertEqual(loss.dim(), 0)
        self.assertTrue(torch.isfinite(loss))

    def test_log_cosh_stabilisation(self):
        """Test that use_log_cosh produces finite output."""
        loss_fn = UnifiedFocalLoss(use_log_cosh=True)
        loss = loss_fn(self.inputs, self.targets)
        self.assertEqual(loss.dim(), 0)
        self.assertTrue(torch.isfinite(loss))

    def test_gradient_flows(self):
        """Test that gradients flow through the loss."""
        inputs = self.inputs.clone().requires_grad_(True)
        loss_fn = UnifiedFocalLoss()
        loss = loss_fn(inputs, self.targets)
        loss.backward()
        self.assertIsNotNone(inputs.grad)
        self.assertTrue(torch.isfinite(inputs.grad).all())

    def test_ignore_index(self):
        """Test that ignored pixels do not contribute."""
        targets = self.targets.clone()
        targets[:, 0, :] = 255
        loss_fn = UnifiedFocalLoss(ignore_index=255)
        loss = loss_fn(self.inputs, targets)
        self.assertEqual(loss.dim(), 0)
        self.assertTrue(torch.isfinite(loss))

    def test_with_class_weights(self):
        """Test unified focal loss with per-class weights."""
        weights = torch.tensor([1.0, 2.0, 0.5])
        loss_fn = UnifiedFocalLoss(weight=weights)
        loss = loss_fn(self.inputs, self.targets)
        self.assertEqual(loss.dim(), 0)


class TestGetLandcoverLossFunction(unittest.TestCase):
    """Tests for the get_landcover_loss_function factory."""

    def test_crossentropy(self):
        """Test factory creates CrossEntropy loss."""
        loss_fn = get_landcover_loss_function(
            "crossentropy", device=torch.device("cpu")
        )
        self.assertIsInstance(loss_fn, LandcoverCrossEntropyLoss)

    def test_focal(self):
        """Test factory creates Focal loss."""
        loss_fn = get_landcover_loss_function("focal", device=torch.device("cpu"))
        self.assertIsInstance(loss_fn, FocalLoss)

    def test_dice(self):
        """Test factory creates Dice loss."""
        loss_fn = get_landcover_loss_function("dice", device=torch.device("cpu"))
        self.assertIsInstance(loss_fn, DiceLoss)

    def test_tversky(self):
        """Test factory creates Tversky loss."""
        loss_fn = get_landcover_loss_function("tversky", device=torch.device("cpu"))
        self.assertIsInstance(loss_fn, TverskyLoss)

    def test_unified_focal(self):
        """Test factory creates Unified Focal loss."""
        loss_fn = get_landcover_loss_function(
            "unified_focal", device=torch.device("cpu")
        )
        self.assertIsInstance(loss_fn, UnifiedFocalLoss)

    def test_ufl_alias(self):
        """Test that 'ufl' alias maps to UnifiedFocalLoss."""
        loss_fn = get_landcover_loss_function("ufl", device=torch.device("cpu"))
        self.assertIsInstance(loss_fn, UnifiedFocalLoss)


class TestLandcoverIou(unittest.TestCase):
    """Tests for the landcover_iou function."""

    def setUp(self):
        """Set up small test tensors."""
        self.num_classes = 3
        # Predictions: (N, H, W) with class indices
        self.pred = torch.tensor([[[0, 1, 2], [0, 1, 2]]])
        self.target = torch.tensor([[[0, 1, 2], [0, 1, 2]]])

    def test_mean_mode_perfect(self):
        """Test mean mode with perfect prediction returns ~1.0."""
        iou = landcover_iou(self.pred, self.target, self.num_classes, mode="mean")
        self.assertIsInstance(iou, float)
        self.assertAlmostEqual(iou, 1.0, places=3)

    def test_mean_mode_imperfect(self):
        """Test mean mode with imperfect prediction returns value in [0, 1]."""
        pred = torch.tensor([[[1, 1, 2], [0, 0, 2]]])
        iou = landcover_iou(pred, self.target, self.num_classes, mode="mean")
        self.assertGreater(iou, 0.0)
        self.assertLess(iou, 1.0)

    def test_perclass_frequency_returns_tuple(self):
        """Test perclass_frequency mode returns (weighted_iou, ious, counts)."""
        result = landcover_iou(
            self.pred, self.target, self.num_classes, mode="perclass_frequency"
        )
        self.assertIsInstance(result, tuple)
        self.assertEqual(len(result), 3)
        weighted_iou, ious, counts = result
        self.assertIsInstance(weighted_iou, float)
        self.assertIsInstance(ious, list)
        self.assertIsInstance(counts, list)

    def test_boundary_weighted_requires_weight_map(self):
        """Test that boundary_weighted mode raises error without weight map."""
        with self.assertRaises(ValueError):
            landcover_iou(
                self.pred, self.target, self.num_classes, mode="boundary_weighted"
            )

    def test_boundary_weighted_with_weight_map(self):
        """Test boundary_weighted mode with a provided weight map."""
        weight_map = torch.ones(1, 2, 3)
        iou = landcover_iou(
            self.pred,
            self.target,
            self.num_classes,
            mode="boundary_weighted",
            boundary_weight_map=weight_map,
        )
        self.assertIsInstance(iou, float)

    def test_shape_mismatch_raises_error(self):
        """Test that mismatched pred/target shapes raise ValueError."""
        pred = torch.tensor([[[0, 1], [2, 0]]])
        target = torch.tensor([[[0, 1, 2], [0, 1, 2]]])
        with self.assertRaises(ValueError):
            landcover_iou(pred, target, self.num_classes, mode="mean")

    def test_logit_input_auto_argmax(self):
        """Test that 4D logit input is auto-argmaxed to class predictions."""
        logits = torch.randn(1, self.num_classes, 2, 3)
        iou = landcover_iou(logits, self.target, self.num_classes, mode="mean")
        self.assertIsInstance(iou, float)
        self.assertGreaterEqual(iou, 0.0)

    def test_ignore_index(self):
        """Test that ignore_index excludes the specified class."""
        iou_all = landcover_iou(self.pred, self.target, self.num_classes, mode="mean")
        iou_ignore = landcover_iou(
            self.pred, self.target, self.num_classes, ignore_index=0, mode="mean"
        )
        # Both should be valid floats
        self.assertIsInstance(iou_all, float)
        self.assertIsInstance(iou_ignore, float)


@pytest.mark.parametrize("num_classes", [2, 3, 4])
def test_evaluate_sparse_iou_output_channels(tmp_path, num_classes):
    """Reject mismatched class counts and preserve IoU for matching logits."""

    class FixedLogits(torch.nn.Module):
        def forward(self, images):
            return images.new_tensor([[[[0, 1]], [[1, 0]], [[0, 0]]]])

    images_dir = tmp_path / "images"
    labels_dir = tmp_path / "labels"
    images_dir.mkdir()
    labels_dir.mkdir()
    Image.new("RGB", (2, 1)).save(images_dir / "tile.png")
    labels = Image.new("L", (2, 1))
    labels.putdata([1, 2])
    labels.save(labels_dir / "tile.png")

    def evaluate():
        return evaluate_sparse_iou(
            FixedLogits(),
            str(images_dir),
            str(labels_dir),
            num_classes=num_classes,
            device=torch.device("cpu"),
            verbose=False,
        )

    if num_classes == 3:
        assert evaluate()["mean_sparse_iou"] == pytest.approx(0.5000005)
    else:
        with pytest.raises(
            ValueError,
            match=rf"Model output channels \(3\) do not match num_classes \({num_classes}\)",
        ):
            evaluate()


def _make_dummy_tiles(tmp_path, size_wh, fill_img=255, fill_lbl=1, count=2):
    """Create minimal PNG image/label pairs for landcover training tests."""
    import numpy as np

    images_dir = tmp_path / "images"
    labels_dir = tmp_path / "labels"
    images_dir.mkdir(exist_ok=True)
    labels_dir.mkdir(exist_ok=True)
    w, h = size_wh
    for i in range(count):
        if callable(fill_img):
            arr = fill_img(h, w)
        else:
            arr = np.full((h, w, 3), fill_img, dtype=np.uint8)
        Image.fromarray(arr, mode="RGB").save(images_dir / f"tile_{i}.png")

        if callable(fill_lbl):
            lbl_arr = fill_lbl(h, w)
        else:
            lbl_arr = np.full((h, w), fill_lbl, dtype=np.uint8)
        Image.fromarray(lbl_arr, mode="L").save(labels_dir / f"tile_{i}.png")
    return str(images_dir), str(labels_dir)


@pytest.mark.parametrize(
    ("ignore_index", "pad_value"), [(0, 0), (-100, -100), (False, 0)]
)
def test_train_segmentation_landcover_resize_mode_pad(
    tmp_path, monkeypatch, ignore_index, pad_value
):
    """resize_mode='pad' should pad tiles to target_size instead of stretching."""
    import segmentation_models_pytorch as smp
    from geoai import landcover_train

    seen_inputs = []
    seen_labels = []

    class RecordingLoss(LandcoverCrossEntropyLoss):
        def forward(self, inputs, target):
            seen_labels.append(target.detach().cpu().clone())
            return super().forward(inputs, target)

    class RecordingModel(torch.nn.Module):
        def __init__(self, in_channels=3, classes=2, **_kwargs):
            super().__init__()
            self.conv = torch.nn.Conv2d(in_channels, classes, kernel_size=1)

        def forward(self, x):
            seen_inputs.append(x.detach().cpu().clone())
            return self.conv(x)

    monkeypatch.setattr(smp, "Unet", RecordingModel)
    monkeypatch.setattr(landcover_train, "LandcoverCrossEntropyLoss", RecordingLoss)

    images_dir, labels_dir = _make_dummy_tiles(tmp_path, size_wh=(50, 100))
    out_dir = tmp_path / "out"

    landcover_train.train_segmentation_landcover(
        images_dir=images_dir,
        labels_dir=labels_dir,
        output_dir=str(out_dir),
        num_channels=3,
        num_classes=2,
        batch_size=1,
        num_epochs=1,
        val_split=0.5,
        target_size=(128, 128),
        resize_mode="pad",
        ignore_index=ignore_index,
        num_workers=0,
        encoder_weights=None,
        device=torch.device("cpu"),
        verbose=False,
    )

    assert len(seen_inputs) >= 1
    batch = seen_inputs[0]
    assert batch.shape == (1, 3, 128, 128)
    # 100x50 padded symmetrically into 128x128: top=14, bottom=14, left=39, right=39
    assert torch.all(batch[:, :, :14, :] == 0.0)
    assert torch.all(batch[:, :, 114:, :] == 0.0)
    assert torch.all(batch[:, :, :, :39] == 0.0)
    assert torch.all(batch[:, :, :, 89:] == 0.0)
    assert torch.allclose(batch[:, :, 14:114, 39:89], torch.ones(1, 3, 100, 50))
    expected_labels = torch.full((1, 128, 128), pad_value)
    expected_labels[:, 14:114, 39:89] = 1
    assert len(seen_labels) == 2  # Training and validation
    assert all(torch.equal(labels, expected_labels) for labels in seen_labels)


@pytest.mark.parametrize(("resize_mode", "top"), [("crop", 48), ("pad", 0)])
def test_train_segmentation_landcover_mixed_tile_dimensions(
    tmp_path, monkeypatch, resize_mode, top
):
    """Crop or truncate oversized height and pad undersized width."""
    import numpy as np
    import segmentation_models_pytorch as smp
    from geoai.landcover_train import train_segmentation_landcover

    seen_inputs = []

    class RecordingModel(torch.nn.Module):
        def __init__(self, in_channels=3, classes=2, **_kwargs):
            super().__init__()
            self.conv = torch.nn.Conv2d(in_channels, classes, kernel_size=1)

        def forward(self, x):
            seen_inputs.append(x.detach().cpu().clone())
            return self.conv(x)

    monkeypatch.setattr(smp, "Unet", RecordingModel)

    def centered_band(h, w):
        arr = np.zeros((h, w, 3), dtype=np.uint8)
        arr[48:112, :, :] = 255
        return arr

    images_dir, labels_dir = _make_dummy_tiles(
        tmp_path, size_wh=(50, 160), fill_img=centered_band
    )
    out_dir = tmp_path / "out"

    train_segmentation_landcover(
        images_dir=images_dir,
        labels_dir=labels_dir,
        output_dir=str(out_dir),
        num_channels=3,
        num_classes=2,
        batch_size=1,
        num_epochs=1,
        val_split=0.5,
        target_size=(64, 64),
        resize_mode=resize_mode,
        num_workers=0,
        encoder_weights=None,
        device=torch.device("cpu"),
        verbose=False,
    )

    assert len(seen_inputs) >= 1
    batch = seen_inputs[0]
    assert batch.shape == (1, 3, 64, 64)
    expected = torch.zeros(1, 3, 64, 64)
    expected[:, :, 48 - top :, 7:57] = 1
    assert torch.equal(batch, expected)


def test_train_segmentation_landcover_invalid_resize_mode(tmp_path):
    """Invalid resize_mode should raise ValueError."""
    from geoai.landcover_train import train_segmentation_landcover

    images_dir, labels_dir = _make_dummy_tiles(tmp_path, size_wh=(16, 16))
    with pytest.raises(ValueError, match="resize_mode"):
        train_segmentation_landcover(
            images_dir=images_dir,
            labels_dir=labels_dir,
            output_dir=str(tmp_path / "out"),
            target_size=(32, 32),
            resize_mode="invalid",
            verbose=False,
        )


@pytest.mark.parametrize("input_format", ["COCO", None])
def test_train_segmentation_landcover_unsupported_input_format(tmp_path, input_format):
    """Unsupported input_format should raise ValueError instead of being ignored."""
    from geoai.landcover_train import train_segmentation_landcover

    images_dir, labels_dir = _make_dummy_tiles(tmp_path, size_wh=(16, 16))
    with pytest.raises(ValueError, match="input_format"):
        train_segmentation_landcover(
            images_dir=images_dir,
            labels_dir=labels_dir,
            output_dir=str(tmp_path / "out"),
            input_format=input_format,
            verbose=False,
        )


if __name__ == "__main__":
    unittest.main()
