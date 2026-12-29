#!/usr/bin/env python

"""Tests for metric and utility functions in `geoai.utils`."""

import os
import unittest

import numpy as np
import pytest
import rasterio
import torch
from rasterio.transform import from_origin

from geoai import utils


def _write_mask_raster(path, data, *, crs="EPSG:32610", transform=None):
    """Write a small raster mask for path-input metric tests."""
    if transform is None:
        transform = from_origin(500000.0, 4000000.0, 1.0, 1.0)
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        height=data.shape[0],
        width=data.shape[1],
        count=1,
        dtype=data.dtype,
        crs=crs,
        transform=transform,
    ) as dst:
        dst.write(data, 1)


def test_calc_iou_rejects_raster_transform_mismatch(tmp_path):
    """Reject same-shaped raster masks on different pixel grids."""
    data = np.array([[0, 1], [1, 0]], dtype=np.uint8)
    ground_truth = tmp_path / "ground_truth.tif"
    prediction = tmp_path / "prediction.tif"
    _write_mask_raster(ground_truth, data)
    _write_mask_raster(
        prediction,
        data,
        transform=from_origin(500001.0, 4000000.0, 1.0, 1.0),
    )

    with pytest.raises(ValueError, match="Raster transform mismatch"):
        utils.calc_iou(ground_truth, prediction)


def test_calc_f1_score_rejects_raster_crs_mismatch(tmp_path):
    """Reject same-shaped raster masks in different coordinate systems."""
    data = np.array([[0, 1], [1, 0]], dtype=np.uint8)
    ground_truth = tmp_path / "ground_truth.tif"
    prediction = tmp_path / "prediction.tif"
    _write_mask_raster(ground_truth, data, crs="EPSG:32610")
    _write_mask_raster(prediction, data, crs="EPSG:32611")

    with pytest.raises(ValueError, match="Raster CRS mismatch"):
        utils.calc_f1_score(ground_truth, prediction)
    with pytest.raises(ValueError, match="Raster CRS mismatch"):
        utils.compute_confusion_matrix_report(ground_truth, prediction)


def test_calc_segmentation_metrics_rejects_raster_mismatch(tmp_path):
    """Validate raster alignment before delegated metric calculation."""
    data = np.array([[0, 1], [1, 0]], dtype=np.uint8)
    ground_truth = tmp_path / "ground_truth.tif"
    prediction = tmp_path / "prediction.tif"
    _write_mask_raster(ground_truth, data)
    _write_mask_raster(
        prediction,
        data,
        transform=from_origin(500002.0, 4000000.0, 1.0, 1.0),
    )

    with pytest.raises(ValueError, match="Raster transform mismatch"):
        utils.calc_segmentation_metrics(ground_truth, prediction)


def test_aligned_raster_paths_keep_existing_scores(tmp_path):
    """Keep scores unchanged for aligned raster path inputs."""
    data = np.array([[0, 1], [1, 0]], dtype=np.uint8)
    ground_truth = tmp_path / "ground_truth.tif"
    prediction = tmp_path / "prediction.tif"
    _write_mask_raster(ground_truth, data)
    _write_mask_raster(prediction, data)

    assert utils.calc_iou(ground_truth, prediction) == pytest.approx(1.0)
    assert utils.calc_f1_score(ground_truth, prediction) == pytest.approx(1.0)
    assert utils.calc_segmentation_metrics(ground_truth, prediction) == {
        "iou": pytest.approx(1.0),
        "f1": pytest.approx(1.0),
    }


def test_ungeoreferenced_raster_paths_keep_existing_scores(tmp_path):
    """Keep legacy scores when either raster path has no CRS."""
    ground_truth_data = np.array([[0, 1], [1, 0]], dtype=np.uint8)
    prediction_data = np.array([[0, 1], [0, 0]], dtype=np.uint8)
    ground_truth = tmp_path / "ground_truth.tif"
    prediction = tmp_path / "prediction.tif"
    _write_mask_raster(ground_truth, ground_truth_data, crs=None)
    _write_mask_raster(prediction, prediction_data)

    expected_iou = (1.0 + 1e-6) / (2.0 + 1e-6)
    expected_f1 = (2.0 + 1e-6) / (3.0 + 1e-6)
    assert utils.calc_iou(ground_truth, prediction) == pytest.approx(expected_iou)
    assert utils.calc_segmentation_metrics(ground_truth, prediction) == {
        "iou": pytest.approx(expected_iou),
        "f1": pytest.approx(expected_f1),
    }
    with pytest.raises(ValueError, match="Raster CRS mismatch"):
        utils.compute_confusion_matrix_report(ground_truth, prediction, num_classes=2)


def test_calc_segmentation_metrics_empty_metrics_does_not_open_paths():
    """Return an empty result without opening paths when no metric is requested."""
    assert (
        utils.calc_segmentation_metrics(
            "missing_gt.tif", "missing_pred.tif", metrics=[]
        )
        == {}
    )


def test_small_pixel_geographic_raster_shift_rejected(tmp_path):
    """Reject a one-pixel shift or scale mismatch on small-pixel EPSG:4326 rasters."""
    data = np.array([[0, 1], [1, 0]], dtype=np.uint8)
    px = 5e-7
    ground_truth = tmp_path / "gt_geo.tif"
    shifted = tmp_path / "pred_shifted_geo.tif"
    rescaled = tmp_path / "pred_rescaled_geo.tif"
    aligned = tmp_path / "pred_aligned_geo.tif"

    _write_mask_raster(
        ground_truth,
        data,
        crs="EPSG:4326",
        transform=from_origin(-120.0, 35.0, px, px),
    )
    _write_mask_raster(
        shifted,
        data,
        crs="EPSG:4326",
        transform=from_origin(-120.0 + px, 35.0, px, px),
    )
    _write_mask_raster(
        rescaled,
        data,
        crs="EPSG:4326",
        transform=from_origin(-120.0, 35.0, px * 2.0, px * 2.0),
    )
    _write_mask_raster(
        aligned,
        data,
        crs="EPSG:4326",
        transform=from_origin(-120.0 + 1e-13, 35.0, px, px),
    )

    for bad_pred in (shifted, rescaled):
        with pytest.raises(ValueError, match="Raster transform mismatch"):
            utils.calc_iou(ground_truth, bad_pred)
        with pytest.raises(ValueError, match="Raster transform mismatch"):
            utils.calc_f1_score(ground_truth, bad_pred)
        with pytest.raises(ValueError, match="Raster transform mismatch"):
            utils.calc_segmentation_metrics(ground_truth, bad_pred)
        with pytest.raises(ValueError, match="Raster transform mismatch"):
            utils.compute_confusion_matrix_report(ground_truth, bad_pred, num_classes=2)

    assert utils.calc_iou(ground_truth, aligned) == pytest.approx(1.0)
    assert utils.calc_f1_score(ground_truth, aligned) == pytest.approx(1.0)
    assert utils.compute_confusion_matrix_report(ground_truth, aligned, num_classes=2)[
        "overall_accuracy"
    ] == pytest.approx(1.0)


def test_raster_paths_opened_once_per_metric_call(tmp_path):
    """Validate and read raster path pairs through the same open datasets."""
    from unittest.mock import patch

    data = np.array([[0, 1], [1, 0]], dtype=np.uint8)
    ground_truth = tmp_path / "gt.tif"
    prediction = tmp_path / "pred.tif"
    _write_mask_raster(ground_truth, data)
    _write_mask_raster(prediction, data)

    for fn in (
        lambda: utils.calc_iou(ground_truth, prediction),
        lambda: utils.calc_f1_score(ground_truth, prediction),
        lambda: utils.calc_segmentation_metrics(ground_truth, prediction),
        lambda: utils.compute_confusion_matrix_report(
            ground_truth, prediction, num_classes=2
        ),
    ):
        with patch(
            "geoai.utils.metrics.rasterio.open", wraps=rasterio.open
        ) as spy_open:
            fn()
        assert spy_open.call_count == 2


class TestCalcIou(unittest.TestCase):
    """Tests for the calc_iou function."""

    def test_binary_iou_with_known_arrays(self):
        """Test binary IoU with manually computed expected value."""
        gt = np.array([[0, 0, 1, 1], [0, 1, 1, 1]])
        pred = np.array([[0, 0, 1, 1], [0, 0, 1, 1]])
        iou = utils.calc_iou(gt, pred)
        # The function treats both 0 and 1 as boolean, so IoU considers
        # both True (foreground) and False (background) intersection/union.
        # IoU should be a float between 0 and 1.
        self.assertIsInstance(iou, float)
        self.assertGreater(iou, 0.5)
        self.assertLessEqual(iou, 1.0)

    def test_binary_iou_perfect_match(self):
        """Test binary IoU when prediction matches ground truth exactly."""
        gt = np.array([[0, 1, 1], [1, 1, 0]])
        iou = utils.calc_iou(gt, gt.copy())
        self.assertAlmostEqual(iou, 1.0, places=3)

    def test_binary_iou_no_overlap(self):
        """Test binary IoU when there is no overlap."""
        gt = np.array([[1, 1, 0, 0], [1, 1, 0, 0]])
        pred = np.array([[0, 0, 1, 1], [0, 0, 1, 1]])
        iou = utils.calc_iou(gt, pred)
        self.assertAlmostEqual(iou, 0.0, places=3)

    def test_binary_iou_all_zeros(self):
        """Test binary IoU when both masks are all zeros."""
        gt = np.zeros((4, 4), dtype=np.uint8)
        pred = np.zeros((4, 4), dtype=np.uint8)
        iou = utils.calc_iou(gt, pred)
        # Both empty => IoU = 1.0 (convention for empty masks)
        self.assertAlmostEqual(iou, 1.0, places=3)

    def test_multiclass_iou(self):
        """Test multi-class IoU returns per-class array."""
        gt = np.array([[0, 0, 1, 1], [0, 2, 2, 1]])
        pred = np.array([[0, 0, 1, 1], [0, 0, 2, 2]])
        iou = utils.calc_iou(gt, pred, num_classes=3)
        self.assertIsInstance(iou, np.ndarray)
        self.assertEqual(len(iou), 3)
        # All values should be between 0 and 1 (or nan)
        for val in iou:
            if not np.isnan(val):
                self.assertGreaterEqual(val, 0.0)
                self.assertLessEqual(val, 1.0)

    def test_multiclass_iou_with_ignore_index(self):
        """Test multi-class IoU with an ignored class."""
        gt = np.array([[0, 0, 1, 1], [0, 2, 2, 1]])
        pred = np.array([[0, 0, 1, 1], [0, 0, 2, 2]])
        iou = utils.calc_iou(gt, pred, num_classes=3, ignore_index=0)
        self.assertTrue(np.isnan(iou[0]))
        # Classes 1 and 2 should have valid IoU values
        self.assertFalse(np.isnan(iou[1]))
        self.assertFalse(np.isnan(iou[2]))

    def test_iou_shape_mismatch_raises_error(self):
        """Test that shape mismatch raises ValueError."""
        gt = np.array([[0, 1], [1, 0]])
        pred = np.array([[0, 1, 0], [1, 0, 1]])
        with self.assertRaises(ValueError):
            utils.calc_iou(gt, pred)

    def test_iou_with_torch_tensors(self):
        """Test IoU computation with PyTorch tensor inputs."""
        gt = torch.tensor([[0, 0, 1, 1], [0, 1, 1, 1]])
        pred = torch.tensor([[0, 0, 1, 1], [0, 0, 1, 1]])
        iou = utils.calc_iou(gt, pred)
        self.assertIsInstance(iou, float)
        self.assertGreater(iou, 0.0)
        self.assertLessEqual(iou, 1.0)


class TestCalcF1Score(unittest.TestCase):
    """Tests for the calc_f1_score function."""

    def test_binary_f1_with_known_arrays(self):
        """Test binary F1 with manually computed expected value."""
        gt = np.array([[0, 0, 1, 1], [0, 1, 1, 1]])
        pred = np.array([[0, 0, 1, 1], [0, 0, 1, 1]])
        f1 = utils.calc_f1_score(gt, pred)
        # TP=3, FP=1, FN=2 => precision=3/4, recall=3/5
        # F1 = 2 * (3/4 * 3/5) / (3/4 + 3/5) ≈ 0.667
        self.assertIsInstance(f1, float)
        self.assertGreater(f1, 0.5)
        self.assertLess(f1, 1.0)

    def test_binary_f1_perfect_match(self):
        """Test binary F1 when prediction matches ground truth."""
        gt = np.array([[0, 1, 1], [1, 1, 0]])
        f1 = utils.calc_f1_score(gt, gt.copy())
        self.assertAlmostEqual(f1, 1.0, places=3)

    def test_multiclass_f1(self):
        """Test multi-class F1 returns per-class array."""
        gt = np.array([[0, 0, 1, 1], [0, 2, 2, 1]])
        pred = np.array([[0, 0, 1, 1], [0, 0, 2, 2]])
        f1 = utils.calc_f1_score(gt, pred, num_classes=3)
        self.assertIsInstance(f1, np.ndarray)
        self.assertEqual(len(f1), 3)

    def test_f1_with_ignore_index(self):
        """Test F1 with an ignored class returns NaN for that class."""
        gt = np.array([[0, 0, 1, 1], [0, 2, 2, 1]])
        pred = np.array([[0, 0, 1, 1], [0, 0, 2, 2]])
        f1 = utils.calc_f1_score(gt, pred, num_classes=3, ignore_index=0)
        self.assertTrue(np.isnan(f1[0]))

    def test_f1_with_torch_tensors(self):
        """Test F1 score with PyTorch tensor inputs."""
        gt = torch.tensor([[0, 0, 1, 1], [0, 1, 1, 1]])
        pred = torch.tensor([[0, 0, 1, 1], [0, 0, 1, 1]])
        f1 = utils.calc_f1_score(gt, pred)
        self.assertIsInstance(f1, float)
        self.assertGreater(f1, 0.0)


class TestCalcSegmentationMetrics(unittest.TestCase):
    """Tests for the calc_segmentation_metrics function."""

    def test_binary_metrics_returns_dict(self):
        """Test that binary segmentation returns dict with iou and f1 keys."""
        gt = np.array([[0, 0, 1, 1], [0, 1, 1, 1]])
        pred = np.array([[0, 0, 1, 1], [0, 0, 1, 1]])
        metrics = utils.calc_segmentation_metrics(gt, pred)
        self.assertIn("iou", metrics)
        self.assertIn("f1", metrics)
        self.assertIsInstance(metrics["iou"], float)
        self.assertIsInstance(metrics["f1"], float)

    def test_multiclass_metrics_include_means(self):
        """Test that multi-class metrics include mean_iou and mean_f1."""
        gt = np.array([[0, 0, 1, 1], [0, 2, 2, 1]])
        pred = np.array([[0, 0, 1, 1], [0, 0, 2, 2]])
        metrics = utils.calc_segmentation_metrics(gt, pred, num_classes=3)
        self.assertIn("mean_iou", metrics)
        self.assertIn("mean_f1", metrics)
        self.assertIsInstance(metrics["mean_iou"], float)
        self.assertIsInstance(metrics["mean_f1"], float)

    def test_metrics_subset_iou_only(self):
        """Test requesting only IoU metric."""
        gt = np.array([[0, 0, 1, 1], [0, 1, 1, 1]])
        pred = np.array([[0, 0, 1, 1], [0, 0, 1, 1]])
        metrics = utils.calc_segmentation_metrics(gt, pred, metrics=["iou"])
        self.assertIn("iou", metrics)
        self.assertNotIn("f1", metrics)

    def test_metrics_subset_f1_only(self):
        """Test requesting only F1 metric."""
        gt = np.array([[0, 0, 1, 1], [0, 1, 1, 1]])
        pred = np.array([[0, 0, 1, 1], [0, 0, 1, 1]])
        metrics = utils.calc_segmentation_metrics(gt, pred, metrics=["f1"])
        self.assertNotIn("iou", metrics)
        self.assertIn("f1", metrics)


class TestTempFilePath(unittest.TestCase):
    """Tests for the temp_file_path function."""

    def test_extension_with_dot(self):
        """Test temp_file_path with extension that includes a dot."""
        path = utils.temp_file_path(".tif")
        self.assertTrue(path.endswith(".tif"))
        self.assertTrue(os.path.isabs(path))

    def test_extension_without_dot(self):
        """Test temp_file_path with extension lacking a dot."""
        path = utils.temp_file_path("tif")
        self.assertTrue(path.endswith(".tif"))

    def test_unique_paths(self):
        """Test that consecutive calls produce unique paths."""
        paths = {utils.temp_file_path(".tif") for _ in range(10)}
        self.assertEqual(len(paths), 10)

    def test_various_extensions(self):
        """Test temp_file_path with different file extensions."""
        for ext in [".geojson", ".shp", ".png", "csv"]:
            path = utils.temp_file_path(ext)
            expected = ext if ext.startswith(".") else f".{ext}"
            self.assertTrue(path.endswith(expected))


class TestComputeConfusionMatrixReport(unittest.TestCase):
    """Tests for compute_confusion_matrix_report."""

    def test_multiclass_confusion_matrix_and_accuracy_metrics(self):
        """Verify confusion matrix, OA, Kappa, Producer's/User's accuracy, IoU, and F1."""
        gt = np.array(
            [
                [0, 0, 1, 1],
                [0, 0, 1, 1],
                [2, 2, 2, 1],
                [2, 2, 2, 2],
            ],
            dtype=np.int64,
        )
        pred = np.array(
            [
                [0, 0, 1, 1],
                [0, 1, 1, 1],
                [2, 2, 1, 1],
                [2, 2, 2, 2],
            ],
            dtype=np.int64,
        )
        report = utils.compute_confusion_matrix_report(
            gt,
            pred,
            num_classes=3,
            class_names=["bg", "building", "water"],
            boundary_tolerance=1,
        )
        expected_cm = np.array(
            [
                [3, 1, 0],
                [0, 5, 0],
                [0, 1, 6],
            ]
        )
        np.testing.assert_array_equal(report["confusion_matrix"], expected_cm)
        self.assertEqual(report["class_names"], ["bg", "building", "water"])
        self.assertAlmostEqual(report["overall_accuracy"], 14.0 / 16.0, places=6)
        # Expected accuracy = (4*3 + 5*7 + 7*6) / 256 = (12 + 35 + 42) / 256 = 89/256
        pe = 89.0 / 256.0
        po = 14.0 / 16.0
        self.assertAlmostEqual(report["cohen_kappa"], (po - pe) / (1.0 - pe), places=6)
        np.testing.assert_allclose(report["producers_accuracy"], [0.75, 1.0, 6.0 / 7.0])
        np.testing.assert_allclose(report["users_accuracy"], [1.0, 5.0 / 7.0, 1.0])
        np.testing.assert_allclose(report["iou"], [0.75, 5.0 / 7.0, 6.0 / 7.0])
        np.testing.assert_allclose(report["f1"], [6.0 / 7.0, 5.0 / 6.0, 12.0 / 13.0])
        self.assertAlmostEqual(
            report["mean_f1"],
            float(np.mean([6.0 / 7.0, 5.0 / 6.0, 12.0 / 13.0])),
            places=6,
        )
        self.assertIn("building", report["per_class"])
        self.assertEqual(report["per_class"]["building"]["support"], 5)
        self.assertGreater(report["mean_boundary_f1"], 0.5)
        self.assertGreater(report["mean_boundary_iou"], 0.4)
        self.assertIsNone(report["ece"])

    def test_boundary_skips_absent_classes(self):
        """Boundary metrics skip classes absent from both masks instead of running EDT."""
        from unittest.mock import patch

        from geoai.utils import metrics as utils_metrics

        gt = np.array([[0, 2], [2, 0]], dtype=np.int64)
        pred = gt.copy()
        with patch(
            "geoai.utils.metrics._compute_boundary_metrics",
            wraps=utils_metrics._compute_boundary_metrics,
        ) as spy:
            report = utils.compute_confusion_matrix_report(
                gt, pred, num_classes=64, boundary_tolerance=1
            )
        self.assertEqual(spy.call_count, 2)
        self.assertTrue(np.isnan(report["boundary_f1"][1]))
        self.assertTrue(np.isnan(report["boundary_iou"][1]))
        self.assertAlmostEqual(report["boundary_f1"][0], 1.0)
        self.assertAlmostEqual(report["boundary_f1"][2], 1.0)

    def test_ignore_index_and_boundary_perfect_match(self):
        """Ignored pixels must not contribute to CM, OA, kappa, or per-class scores."""
        gt = np.array(
            [
                [255, 255, 0, 0],
                [255, 1, 1, 0],
                [1, 1, 1, 0],
                [1, 1, 0, 0],
            ],
            dtype=np.int64,
        )
        pred = gt.copy()
        pred[0, 0] = 0  # ignored pixel differs, should not hurt accuracy
        report = utils.compute_confusion_matrix_report(
            gt, pred, num_classes=2, ignore_index=255, boundary_tolerance=1
        )
        self.assertAlmostEqual(report["overall_accuracy"], 1.0)
        self.assertAlmostEqual(report["cohen_kappa"], 1.0)
        self.assertAlmostEqual(report["mean_boundary_f1"], 1.0)
        self.assertAlmostEqual(report["mean_boundary_iou"], 1.0)

    def test_ece_calibration_3d_and_binary(self):
        """Verify Expected Calibration Error calculation on 3D and 2D probabilities."""
        gt = np.array([[0, 0], [1, 1]], dtype=np.int64)
        pred = np.array([[0, 0], [1, 1]], dtype=np.int64)
        # All predictions have confidence 0.8 and accuracy 1.0 => ECE = |1.0 - 0.8| = 0.2
        probs_chw = np.array(
            [
                [[0.8, 0.8], [0.2, 0.2]],
                [[0.2, 0.2], [0.8, 0.8]],
            ],
            dtype=np.float32,
        )
        report_chw = utils.compute_confusion_matrix_report(
            gt, pred, num_classes=2, probabilities=probs_chw, n_bins=5
        )
        self.assertAlmostEqual(report_chw["ece"], 0.2, places=6)

        probs_hwc = np.moveaxis(probs_chw, 0, -1)
        report_hwc = utils.compute_confusion_matrix_report(
            gt, pred, num_classes=2, probabilities=probs_hwc, n_bins=5
        )
        self.assertAlmostEqual(report_hwc["ece"], 0.2, places=6)

        # Also test non-square (2, 3) layout for unambiguous (C, H, W) vs (H, W, C)
        gt_rect = np.array([[0, 0, 0], [1, 1, 1]], dtype=np.int64)
        pred_rect = gt_rect.copy()
        probs_rect_chw = np.array(
            [
                [[0.8, 0.8, 0.8], [0.2, 0.2, 0.2]],
                [[0.2, 0.2, 0.2], [0.8, 0.8, 0.8]],
            ],
            dtype=np.float32,
        )
        probs_rect_hwc = np.moveaxis(probs_rect_chw, 0, -1)
        report_rect_hwc = utils.compute_confusion_matrix_report(
            gt_rect, pred_rect, num_classes=2, probabilities=probs_rect_hwc, n_bins=5
        )
        self.assertAlmostEqual(report_rect_hwc["ece"], 0.2, places=6)

        # Binary (H, W) positive probabilities
        probs_hw = np.array([[0.2, 0.2], [0.8, 0.8]], dtype=np.float32)
        report_hw = utils.compute_confusion_matrix_report(
            gt, pred, num_classes=2, probabilities=probs_hw, n_bins=5
        )
        self.assertAlmostEqual(report_hw["ece"], 0.2, places=6)

    def test_raster_path_and_torch_tensor_inputs(self):
        """Support GeoTIFF file paths and PyTorch tensors."""
        import tempfile
        import rasterio
        from rasterio.transform import from_origin

        gt = np.array([[0, 1, 1], [0, 1, 0], [2, 2, 0]], dtype=np.uint8)
        pred = np.array([[0, 1, 1], [0, 0, 0], [2, 2, 0]], dtype=np.uint8)
        with tempfile.TemporaryDirectory() as tmpdir:
            gt_path = os.path.join(tmpdir, "gt.tif")
            profile = {
                "driver": "GTiff",
                "height": 3,
                "width": 3,
                "count": 1,
                "dtype": "uint8",
                "crs": "EPSG:32610",
                "transform": from_origin(0, 3, 1, 1),
            }
            with rasterio.open(gt_path, "w", **profile) as dst:
                dst.write(gt, 1)

            report = utils.compute_confusion_matrix_report(
                gt_path, torch.from_numpy(pred), num_classes=3
            )
            self.assertEqual(report["confusion_matrix"].sum(), 9)
            self.assertAlmostEqual(report["overall_accuracy"], 8.0 / 9.0, places=6)

    def test_validation_errors(self):
        """Reject mismatched shapes, negative tolerance, and incompatible probabilities."""
        gt = np.zeros((3, 3), dtype=np.int64)
        pred = np.zeros((3, 3), dtype=np.int64)
        with self.assertRaises(ValueError):
            utils.compute_confusion_matrix_report(gt, np.zeros((2, 3), dtype=np.int64))
        with self.assertRaises(ValueError):
            utils.compute_confusion_matrix_report(gt, pred, boundary_tolerance=-1)
        with self.assertRaises(ValueError):
            utils.compute_confusion_matrix_report(
                gt, pred, probabilities=np.zeros((2, 4, 4))
            )
        with self.assertRaises(ValueError):
            utils.compute_confusion_matrix_report(
                gt, pred, num_classes=2, class_names=["dup", "dup"]
            )
        with self.assertRaises(ValueError):
            utils.compute_confusion_matrix_report(
                gt, pred, num_classes=2, probabilities=np.full((3, 3), 1.2)
            )
        with self.assertRaises(ValueError):
            utils.compute_confusion_matrix_report(
                gt, pred, num_classes=3, probabilities=np.full((3, 3), 0.5)
            )

    def test_boundary_opt_out_and_ignored_center_pixel(self):
        """Skip boundaries when boundary_tolerance=None and mask ignored pixels before erosion."""
        gt = np.ones((5, 5), dtype=np.int64)
        gt[2, 2] = 255
        pred = np.ones((5, 5), dtype=np.int64)
        rep = utils.compute_confusion_matrix_report(
            gt, pred, num_classes=2, ignore_index=255, boundary_tolerance=0
        )
        self.assertAlmostEqual(rep["boundary_f1"][1], 1.0)

        rep_no_b = utils.compute_confusion_matrix_report(
            gt, pred, num_classes=2, ignore_index=255, boundary_tolerance=None
        )
        self.assertTrue(np.all(np.isnan(rep_no_b["boundary_f1"])))

    def test_raster_grid_mismatch_rejected_and_prob_channel_axis(self):
        """Reject mismatched raster CRS/transforms and support explicit prob_channel_axis."""
        import tempfile
        import rasterio
        from rasterio.transform import from_origin

        arr = np.array([[0, 1], [1, 0]], dtype=np.uint8)
        with tempfile.TemporaryDirectory() as tmpdir:
            p1 = os.path.join(tmpdir, "a.tif")
            p2 = os.path.join(tmpdir, "b.tif")
            with rasterio.open(
                p1,
                "w",
                driver="GTiff",
                height=2,
                width=2,
                count=1,
                dtype="uint8",
                crs="EPSG:32610",
                transform=from_origin(0, 2, 1, 1),
            ) as dst:
                dst.write(arr, 1)
            with rasterio.open(
                p2,
                "w",
                driver="GTiff",
                height=2,
                width=2,
                count=1,
                dtype="uint8",
                crs="EPSG:32610",
                transform=from_origin(100, 2, 1, 1),
            ) as dst:
                dst.write(arr, 1)
            with self.assertRaisesRegex(ValueError, "Raster transform mismatch"):
                utils.compute_confusion_matrix_report(p1, p2, num_classes=2)

        # Tied (2, 2, 2) HWC probabilities should require or honor prob_channel_axis
        gt_tie = np.array([[0, 1], [0, 1]], dtype=np.int64)
        pred_tie = np.array([[0, 1], [1, 0]], dtype=np.int64)
        probs_tie = np.array(
            [[[0.9, 0.1], [0.4, 0.6]], [[0.1, 0.9], [0.6, 0.4]]],
            dtype=np.float64,
        )
        with self.assertRaises(ValueError):
            utils.compute_confusion_matrix_report(
                gt_tie, pred_tie, num_classes=2, probabilities=probs_tie
            )
        rep_hwc = utils.compute_confusion_matrix_report(
            gt_tie,
            pred_tie,
            num_classes=2,
            probabilities=probs_tie,
            prob_channel_axis=-1,
        )
        self.assertAlmostEqual(rep_hwc["ece"], 0.25, places=6)

        # Invalid probability shape must raise even when all pixels are ignored
        with self.assertRaises(ValueError):
            utils.compute_confusion_matrix_report(
                np.array([[255]], dtype=np.int64),
                np.array([[0]], dtype=np.int64),
                num_classes=2,
                ignore_index=255,
                probabilities=np.array([0.5]),
            )

        # 2D binary tie rule at 0.5 selects class 0 (matching HWC [0.5, 0.5] argmax)
        gt_bin = np.array([[0, 0]], dtype=np.int64)
        pred_bin = np.array([[0, 0]], dtype=np.int64)
        p2d = np.array([[0.5, 0.25]], dtype=np.float64)
        p3d = np.array([[[0.5, 0.5], [0.75, 0.25]]], dtype=np.float64)
        r2d = utils.compute_confusion_matrix_report(
            gt_bin, pred_bin, num_classes=2, probabilities=p2d, n_bins=1
        )
        r3d = utils.compute_confusion_matrix_report(
            gt_bin,
            pred_bin,
            num_classes=2,
            probabilities=p3d,
            n_bins=1,
            prob_channel_axis=-1,
        )
        self.assertAlmostEqual(r2d["ece"], r3d["ece"], places=6)

        # Candidate layout validation selects sole valid HWC layout before agreement tiebreak
        hwc_only_valid = np.array(
            [[[0.8008, 0.2], [0.8, 0.2]], [[0.2004, 0.7996], [0.2, 0.8]]],
            dtype=np.float64,
        )
        r_sole = utils.compute_confusion_matrix_report(
            np.array([[0, 1], [0, 1]], dtype=np.int64),
            np.array([[0, 1], [0, 1]], dtype=np.int64),
            num_classes=2,
            probabilities=hwc_only_valid,
        )
        self.assertIsNotNone(r_sole["ece"])


class TestEvaluateVectorPredictions(unittest.TestCase):
    """Tests for evaluate_vector_predictions."""

    def test_perfect_match_and_hausdorff_shift(self):
        """Verify exact match metrics and exact Hausdorff distance for shifted polygons."""
        import geopandas as gpd
        from shapely.geometry import box

        gt = gpd.GeoDataFrame(
            geometry=[box(0, 0, 10, 10), box(20, 0, 30, 10)], crs="EPSG:32610"
        )
        exact = utils.evaluate_vector_predictions(gt, gt, iou_threshold=0.5)
        self.assertEqual(exact["tp"], 2)
        self.assertEqual(exact["fp"], 0)
        self.assertEqual(exact["fn"], 0)
        self.assertAlmostEqual(exact["f1"], 1.0)
        self.assertAlmostEqual(exact["mean_matched_iou"], 1.0)
        self.assertAlmostEqual(exact["over_segmentation_error"], 0.0)
        self.assertAlmostEqual(exact["under_segmentation_error"], 0.0)
        self.assertEqual(exact["split_count"], 0)
        self.assertEqual(exact["merge_count"], 0)
        self.assertAlmostEqual(exact["mean_hausdorff_distance"], 0.0)

        # Shift predictions by +2 in x: inter = 8*10 = 80, union = 100+100-80 = 120, IoU = 2/3
        # Hausdorff distance between [0,10]x[0,10] and [2,12]x[0,10] is 2.0
        pred = gpd.GeoDataFrame(
            geometry=[box(2, 0, 12, 10), box(22, 0, 32, 10)], crs="EPSG:32610"
        )
        shifted = utils.evaluate_vector_predictions(
            pred, gt, iou_threshold=0.5, return_matches=True
        )
        self.assertEqual(shifted["tp"], 2)
        self.assertAlmostEqual(shifted["mean_matched_iou"], 2.0 / 3.0, places=6)
        self.assertAlmostEqual(shifted["over_segmentation_error"], 0.2, places=6)
        self.assertAlmostEqual(shifted["under_segmentation_error"], 0.2, places=6)
        self.assertAlmostEqual(shifted["mean_hausdorff_distance"], 2.0, places=6)
        self.assertEqual(len(shifted["matches"]), 2)

    def test_split_and_merge_detection(self):
        """Detect over-segmentation (splits) and under-segmentation (merges)."""
        import geopandas as gpd
        from shapely.geometry import box

        # Split: 1 GT polygon split into 2 predictions
        gt_split = gpd.GeoDataFrame(geometry=[box(0, 0, 10, 10)], crs="EPSG:32610")
        pred_split = gpd.GeoDataFrame(
            geometry=[box(0, 0, 6, 10), box(6, 0, 10, 10)], crs="EPSG:32610"
        )
        res_split = utils.evaluate_vector_predictions(
            pred_split, gt_split, iou_threshold=0.5
        )
        self.assertEqual(res_split["tp"], 1)
        self.assertEqual(res_split["fp"], 1)
        self.assertEqual(res_split["split_count"], 1)
        self.assertEqual(res_split["merge_count"], 0)
        self.assertAlmostEqual(res_split["over_segmentation_error"], 0.4, places=6)

        # Merge: 2 GT polygons merged into 1 prediction
        gt_merge = gpd.GeoDataFrame(
            geometry=[box(0, 0, 6, 10), box(6, 0, 10, 10)], crs="EPSG:32610"
        )
        pred_merge = gpd.GeoDataFrame(geometry=[box(0, 0, 10, 10)], crs="EPSG:32610")
        res_merge = utils.evaluate_vector_predictions(
            pred_merge, gt_merge, iou_threshold=0.5
        )
        self.assertEqual(res_merge["tp"], 1)
        self.assertEqual(res_merge["fn"], 1)
        self.assertEqual(res_merge["split_count"], 0)
        self.assertEqual(res_merge["merge_count"], 1)
        self.assertAlmostEqual(res_merge["under_segmentation_error"], 0.4, places=6)

    def test_class_aware_and_crs_reprojection(self):
        """Enforce class equality when class_col is set and reproject mismatched CRSs."""
        import geopandas as gpd
        from shapely.geometry import box

        gt = gpd.GeoDataFrame(
            {"cls": ["building", "water"]},
            geometry=[
                box(500000, 4000000, 500020, 4000020),
                box(500040, 4000000, 500060, 4000020),
            ],
            crs="EPSG:32610",
        )
        # Reproject predictions to EPSG:4326 and swap second polygon's class
        pred = gt.to_crs("EPSG:4326").copy()
        pred["cls"] = ["building", "building"]

        res = utils.evaluate_vector_predictions(
            pred, gt, iou_threshold=0.5, class_col="cls"
        )
        self.assertEqual(res["tp"], 1)
        self.assertEqual(res["fp"], 1)
        self.assertEqual(res["fn"], 1)
        self.assertEqual(res["per_class"]["building"]["tp"], 1)
        self.assertEqual(res["per_class"]["building"]["fp"], 1)
        self.assertEqual(res["per_class"]["water"]["fn"], 1)

    def test_hausdorff_prefers_projected_crs(self):
        """Report Hausdorff distances in meters when only the GT is geographic."""
        import warnings

        import geopandas as gpd
        from shapely.geometry import box

        pred = gpd.GeoDataFrame(
            geometry=[box(500000, 4000000, 500020, 4000020)], crs="EPSG:32610"
        )
        shifted = gpd.GeoDataFrame(
            geometry=[box(500002, 4000000, 500022, 4000020)], crs="EPSG:32610"
        )
        gt = shifted.to_crs("EPSG:4326")

        with warnings.catch_warnings():
            warnings.simplefilter("error")
            res = utils.evaluate_vector_predictions(pred, gt, iou_threshold=0.5)
        self.assertEqual(res["tp"], 1)
        self.assertAlmostEqual(res["mean_hausdorff_distance"], 2.0, places=3)

        with self.assertWarns(UserWarning):
            utils.evaluate_vector_predictions(
                pred.to_crs("EPSG:4326"), gt, iou_threshold=0.5
            )

    def test_empty_and_invalid_inputs(self):
        """Handle empty GeoDataFrames and reject invalid thresholds."""
        import geopandas as gpd
        from shapely.geometry import box

        gt = gpd.GeoDataFrame(geometry=[box(0, 0, 10, 10)], crs="EPSG:32610")
        empty = gpd.GeoDataFrame(geometry=[], crs="EPSG:32610")

        res = utils.evaluate_vector_predictions(empty, gt)
        self.assertEqual(res["tp"], 0)
        self.assertEqual(res["fn"], 1)
        self.assertIsNone(res["mean_hausdorff_distance"])

        with self.assertRaises(ValueError):
            utils.evaluate_vector_predictions(gt, gt, iou_threshold=0.0)
        with self.assertRaises(ValueError):
            utils.evaluate_vector_predictions(gt, gt, iou_threshold=1.5)

        # Reject single-CRS input (one has CRS, other is None)
        no_crs = gpd.GeoDataFrame(geometry=[box(0, 0, 10, 10)])
        with self.assertRaises(ValueError):
            utils.evaluate_vector_predictions(no_crs, gt)

        # Reject missing class values
        gt_nan_cls = gpd.GeoDataFrame(
            {"cls": [np.nan]}, geometry=[box(0, 0, 10, 10)], crs="EPSG:32610"
        )
        with self.assertRaises(ValueError):
            utils.evaluate_vector_predictions(gt_nan_cls, gt_nan_cls, class_col="cls")

    def test_positional_match_indices_and_make_valid_polygonal_filter(self):
        """Preserve original input row indices in matches and drop dangling lines after make_valid."""
        import geopandas as gpd
        from shapely.geometry import Polygon, box

        # Row 0 is empty, row 1 matches GT row 1
        gt = gpd.GeoDataFrame(
            {"cls": ["a", "b"]},
            geometry=[box(100, 100, 110, 110), box(0, 0, 10, 10)],
            crs="EPSG:32610",
        )
        # Bowtie/self-intersecting polygon with dangling edge -> make_valid produces GeometryCollection
        pred = gpd.GeoDataFrame(
            {"cls": ["b", "b"]},
            geometry=[None, Polygon([(0, 0), (10, 0), (10, 10), (0, 10), (0, 0)])],
            crs="EPSG:32610",
        )
        res = utils.evaluate_vector_predictions(
            pred, gt, iou_threshold=0.5, class_col="cls", return_matches=True
        )
        self.assertEqual(res["tp"], 1)
        self.assertEqual(res["matches"][0]["pred_index"], 1)
        self.assertEqual(res["matches"][0]["gt_index"], 1)

    def test_repaired_spike_and_overlapping_parts(self):
        """Drop a repaired zero-width spike and dissolve overlapping polygon parts."""
        import geopandas as gpd
        from shapely.geometry import GeometryCollection, Polygon, box

        gt = gpd.GeoDataFrame(geometry=[box(0, 0, 10, 10)], crs="EPSG:32610")
        spike = Polygon([(0, 0), (10, 0), (10, 5), (20, 5), (10, 5), (10, 10), (0, 10)])
        self.assertFalse(spike.is_valid)
        pred = gpd.GeoDataFrame(geometry=[spike], crs="EPSG:32610")
        res = utils.evaluate_vector_predictions(pred, gt, iou_threshold=0.5)
        self.assertEqual(res["tp"], 1)
        self.assertAlmostEqual(res["mean_hausdorff_distance"], 0.0)

        overlapping = GeometryCollection([box(0, 0, 6, 10), box(4, 0, 10, 10)])
        merged = utils.metrics._extract_polygonal_geometry(overlapping)
        self.assertTrue(merged.is_valid)
        self.assertAlmostEqual(merged.area, 100.0)


class TestLegacyMaskedArrayAndReportGuards(unittest.TestCase):
    """Tests for MaskedArray support, ignored prediction pixels, non-2D ECE, and sparse class limits."""

    def test_masked_array_iou_and_f1(self):
        """Masked pixels in NumPy MaskedArrays should be excluded in calc_iou and calc_f1_score."""
        gt = np.ma.masked_array([[0, 1], [1, 0]], mask=[[0, 0], [0, 1]])
        pred = np.ma.masked_array([[0, 1], [1, 1]], mask=[[0, 0], [0, 1]])
        self.assertAlmostEqual(utils.calc_iou(gt, pred), 1.0)
        self.assertAlmostEqual(utils.calc_f1_score(gt, pred), 1.0)

    def test_ignored_pred_nan_non2d_ece_and_sparse_limit(self):
        """Skip validation on ignored prediction pixels, reject non-2D ECE, and guard dense CM size."""
        gt = np.array([[255, 0], [1, 1]], dtype=np.int64)
        pred = np.array([[np.nan, 0.0], [1.0, 1.0]], dtype=np.float32)
        rep = utils.compute_confusion_matrix_report(
            gt, pred, num_classes=2, ignore_index=255, boundary_tolerance=None
        )
        self.assertAlmostEqual(rep["overall_accuracy"], 1.0)

        # Non-2D masks with explicit prob_channel_axis must raise ValueError (not IndexError)
        with self.assertRaises(ValueError):
            utils.compute_confusion_matrix_report(
                np.array([0, 1], dtype=np.int64),
                np.array([0, 1], dtype=np.int64),
                num_classes=2,
                probabilities=np.zeros((2, 2, 1), dtype=np.float64),
                prob_channel_axis=0,
                boundary_tolerance=None,
            )

        # Sparse class ID exceeding MAX_CONFUSION_MATRIX_CLASSES must raise clear ValueError
        with self.assertRaises(ValueError):
            utils.compute_confusion_matrix_report(
                np.array([[0, 100000]], dtype=np.int64),
                np.array([[0, 100000]], dtype=np.int64),
            )


class TestRasterGridAlignment(unittest.TestCase):
    """Tests for raster grid checks in compute_confusion_matrix_report."""

    def test_rejects_one_pixel_shift_at_projected_origin(self):
        """Reject rasters offset by one pixel even at large projected origins."""
        import tempfile

        import rasterio
        from rasterio.transform import from_origin

        data = np.array([[0, 1, 1, 0]], dtype=np.uint8)
        with tempfile.TemporaryDirectory() as tmp:
            paths = {}
            for name, x0 in (("a", 500000.0), ("b", 500000.0), ("c", 500001.0)):
                paths[name] = os.path.join(tmp, f"{name}.tif")
                with rasterio.open(
                    paths[name],
                    "w",
                    driver="GTiff",
                    height=1,
                    width=4,
                    count=1,
                    dtype="uint8",
                    crs="EPSG:32610",
                    transform=from_origin(x0, 4000000.0, 1.0, 1.0),
                ) as dst:
                    dst.write(data, 1)
            report = utils.compute_confusion_matrix_report(paths["a"], paths["b"])
            self.assertEqual(report["overall_accuracy"], 1.0)
            with self.assertRaises(ValueError):
                utils.compute_confusion_matrix_report(paths["a"], paths["c"])

    def test_raster_nodata_is_ignored(self):
        """Exclude raster NoData pixels for both raster and mixed inputs."""
        import tempfile

        import rasterio
        from rasterio.transform import from_origin

        gt = np.array([[0, 1, 255, 1]], dtype=np.uint8)
        pred = np.array([[0, 1, 255, 1]], dtype=np.uint8)
        with tempfile.TemporaryDirectory() as tmp:
            paths = []
            for name, data in (("gt", gt), ("pred", pred)):
                path = os.path.join(tmp, f"{name}.tif")
                with rasterio.open(
                    path,
                    "w",
                    driver="GTiff",
                    height=1,
                    width=4,
                    count=1,
                    dtype="uint8",
                    nodata=255,
                    crs="EPSG:32610",
                    transform=from_origin(500000.0, 4000000.0, 1.0, 1.0),
                ) as dst:
                    dst.write(data, 1)
                paths.append(path)
            labels = np.array([[0, 1, 0, 1]], dtype=np.uint8)
            for inputs, num_classes in (
                (paths, None),
                ((paths[0], labels), None),
                ((torch.from_numpy(labels), paths[1]), 2),
            ):
                with self.subTest(inputs=inputs):
                    report = utils.compute_confusion_matrix_report(
                        *inputs, num_classes=num_classes
                    )
                    np.testing.assert_array_equal(
                        report["confusion_matrix"], [[1, 0], [0, 2]]
                    )
                    self.assertEqual(report["overall_accuracy"], 1.0)

    def test_numpy_integer_num_classes(self):
        """Accept NumPy integer class counts without overflow."""
        mask = np.zeros((2, 2), dtype=np.uint8)
        report = utils.compute_confusion_matrix_report(
            mask, mask, num_classes=np.int8(16)
        )
        self.assertEqual(np.asarray(report["confusion_matrix"]).shape, (16, 16))
        skipped = utils.compute_confusion_matrix_report(
            mask, mask, num_classes=2, boundary_tolerance=None
        )
        self.assertIsNone(skipped["mean_boundary_f1"])
        self.assertIsNone(skipped["mean_boundary_iou"])


class TestCalcRegressionMetrics(unittest.TestCase):
    """Tests for continuous regression evaluation in geoai.utils.metrics."""

    def test_perfect_prediction(self):
        gt = np.array([1.0, 2.0, 3.0, 4.0, 5.0], dtype=np.float64)
        res = utils.calc_regression_metrics(gt, gt)
        self.assertEqual(res["count"], 5)
        self.assertAlmostEqual(res["rmse"], 0.0)
        self.assertAlmostEqual(res["mae"], 0.0)
        self.assertAlmostEqual(res["mse"], 0.0)
        self.assertAlmostEqual(res["bias"], 0.0)
        self.assertAlmostEqual(res["ubrmse"], 0.0)
        self.assertAlmostEqual(res["r2"], 1.0)
        self.assertAlmostEqual(res["pearson_r"], 1.0)
        self.assertAlmostEqual(res["ccc"], 1.0)
        self.assertTrue(np.isinf(res["rpd"]) and res["rpd"] > 0)
        self.assertTrue(np.isinf(res["rpiq"]) and res["rpiq"] > 0)
        self.assertAlmostEqual(res["nrmse"], 0.0)

    def test_analytical_values_and_nrmse_modes(self):
        gt = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float64)
        pred = np.array([1.5, 1.5, 4.0, 3.5], dtype=np.float64)
        # diff = [0.5, -0.5, 1.0, -0.5]
        # bias = 0.125, mse = 1.75 / 4 = 0.4375, rmse = sqrt(0.4375), mae = 0.625
        res_range = utils.calc_regression_metrics(gt, pred, nrmse_norm="range", ddof=0)
        self.assertEqual(res_range["count"], 4)
        self.assertAlmostEqual(res_range["bias"], 0.125)
        self.assertAlmostEqual(res_range["mse"], 0.4375)
        self.assertAlmostEqual(res_range["rmse"], np.sqrt(0.4375))
        self.assertAlmostEqual(res_range["mae"], 0.625)
        self.assertAlmostEqual(
            res_range["rmse"] ** 2,
            res_range["bias"] ** 2 + res_range["ubrmse"] ** 2,
            places=12,
        )
        # ss_tot = 5.0, ss_res = 1.75 -> r2 = 1 - 1.75/5.0 = 0.65
        self.assertAlmostEqual(res_range["r2"], 0.65)
        sd_pop = np.std(gt, ddof=0)
        sd_samp = np.std(gt, ddof=1)
        expected_r = np.corrcoef(gt, pred)[0, 1]
        expected_ccc = (
            2.0
            * np.mean((gt - gt.mean()) * (pred - pred.mean()))
            / (np.var(gt) + np.var(pred) + (gt.mean() - pred.mean()) ** 2)
        )
        iqr = np.percentile(gt, 75.0) - np.percentile(gt, 25.0)
        self.assertAlmostEqual(res_range["pearson_r"], expected_r)
        self.assertAlmostEqual(res_range["ccc"], expected_ccc)
        self.assertAlmostEqual(res_range["rpd"], sd_pop / np.sqrt(0.4375))
        self.assertAlmostEqual(res_range["rpiq"], iqr / np.sqrt(0.4375))
        self.assertAlmostEqual(res_range["nrmse"], np.sqrt(0.4375) / 3.0)

        res_std = utils.calc_regression_metrics(gt, pred, nrmse_norm="std", ddof=1)
        self.assertAlmostEqual(res_std["rpd"], sd_samp / np.sqrt(0.4375))
        self.assertAlmostEqual(res_std["nrmse"], np.sqrt(0.4375) / sd_samp)

        res_mean = utils.calc_regression_metrics(gt, pred, nrmse_norm="mean")
        self.assertAlmostEqual(res_mean["nrmse"], np.sqrt(0.4375) / np.mean(gt))

        res_iqr = utils.calc_regression_metrics(gt, pred, nrmse_norm="iqr")
        self.assertAlmostEqual(res_iqr["nrmse"], np.sqrt(0.4375) / iqr)

    def test_constant_offset_separates_bias_and_correlation(self):
        gt = np.array([10.0, 20.0, 30.0, 40.0], dtype=np.float64)
        pred = gt + 5.0
        res = utils.calc_regression_metrics(gt, pred)
        self.assertAlmostEqual(res["bias"], 5.0)
        self.assertAlmostEqual(res["rmse"], 5.0)
        self.assertAlmostEqual(res["ubrmse"], 0.0)
        self.assertAlmostEqual(res["pearson_r"], 1.0)
        self.assertLess(res["ccc"], 1.0)

    def test_masks_nan_inf_masked_array_nodata_and_tensors(self):
        gt = np.array([[1.0, 2.0, np.nan], [3.0, -9999.0, 4.0]], dtype=np.float64)
        pred = np.array([[1.0, 2.0, 99.0], [np.inf, 5.0, 4.0]], dtype=np.float64)
        res = utils.calc_regression_metrics(gt, pred, nodata=-9999.0)
        self.assertEqual(res["count"], 3)
        self.assertAlmostEqual(res["rmse"], 0.0)
        self.assertAlmostEqual(res["r2"], 1.0)

        gt_ma = np.ma.array(gt, mask=[[False, False, False], [False, True, False]])
        pred_ma = np.ma.array(pred, mask=[[False, False, False], [True, False, False]])
        res_ma = utils.calc_regression_metrics(gt_ma, pred_ma)
        self.assertEqual(res_ma["count"], 3)
        self.assertAlmostEqual(res_ma["r2"], 1.0)

        gt_t = torch.tensor([1.0, 2.0, 3.0, 4.0], dtype=torch.float32)
        pred_t = torch.tensor([1.0, 2.0, 3.0, 5.0], dtype=torch.float32)
        res_t = utils.calc_regression_metrics(gt_t, pred_t)
        self.assertEqual(res_t["count"], 4)
        self.assertAlmostEqual(res_t["mae"], 0.25)
        self.assertAlmostEqual(res_t["rmse"], 0.5)

    def test_degenerate_edge_cases(self):
        # All invalid pixels -> count=0, all metrics NaN
        res_empty = utils.calc_regression_metrics(
            np.array([np.nan, -9999.0]), np.array([1.0, 2.0]), nodata=-9999.0
        )
        self.assertEqual(res_empty["count"], 0)
        for k, v in res_empty.items():
            if k != "count":
                self.assertTrue(np.isnan(v), f"Expected NaN for {k}, got {v!r}")

        # Constant ground truth: exact match vs mismatch
        const_gt = np.array([3.0, 3.0, 3.0], dtype=np.float64)
        res_const_ok = utils.calc_regression_metrics(const_gt, const_gt)
        self.assertEqual(res_const_ok["r2"], 1.0)
        self.assertEqual(res_const_ok["ccc"], 1.0)
        self.assertTrue(np.isnan(res_const_ok["pearson_r"]))
        self.assertTrue(np.isnan(res_const_ok["rpd"]))
        self.assertTrue(np.isnan(res_const_ok["rpiq"]))
        self.assertTrue(np.isnan(res_const_ok["nrmse"]))

        res_const_bad = utils.calc_regression_metrics(
            const_gt, np.array([4.0, 4.0, 4.0], dtype=np.float64)
        )
        self.assertAlmostEqual(res_const_bad["rmse"], 1.0)
        self.assertTrue(np.isnan(res_const_bad["r2"]))
        self.assertAlmostEqual(res_const_bad["ccc"], 0.0)

        # Single valid pixel with ddof=0 and ddof=1
        res_one_0 = utils.calc_regression_metrics(
            np.array([2.0]), np.array([2.0]), ddof=0
        )
        self.assertEqual(res_one_0["count"], 1)
        self.assertEqual(res_one_0["r2"], 1.0)
        self.assertTrue(np.isnan(res_one_0["rpd"]))
        res_one_1 = utils.calc_regression_metrics(
            np.array([2.0]), np.array([3.0]), ddof=1
        )
        self.assertEqual(res_one_1["count"], 1)
        self.assertAlmostEqual(res_one_1["rmse"], 1.0)
        self.assertTrue(np.isnan(res_one_1["rpd"]))

    def test_geotiff_paths_alignment_multiband_and_nodata(self):
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            gt_path = os.path.join(tmp, "gt.tif")
            pred_path = os.path.join(tmp, "pred.tif")
            bad_crs_path = os.path.join(tmp, "bad_crs.tif")
            bad_tf_path = os.path.join(tmp, "bad_tf.tif")
            tf = from_origin(500000.0, 4000000.0, 10.0, 10.0)

            gt_b1 = np.array([[1.0, 2.0], [3.0, -9999.0]], dtype=np.float32)
            gt_b2 = np.array([[10.0, 20.0], [30.0, 40.0]], dtype=np.float32)
            pred_b1 = np.array([[1.0, 2.0], [3.0, 0.0]], dtype=np.float32)
            pred_b2 = np.array([[11.0, 21.0], [31.0, 41.0]], dtype=np.float32)

            for path, b1, b2, crs, transform in (
                (gt_path, gt_b1, gt_b2, "EPSG:32610", tf),
                (pred_path, pred_b1, pred_b2, "EPSG:32610", tf),
                (bad_crs_path, pred_b1, pred_b2, "EPSG:32611", tf),
                (
                    bad_tf_path,
                    pred_b1,
                    pred_b2,
                    "EPSG:32610",
                    from_origin(500005.0, 4000000.0, 10.0, 10.0),
                ),
            ):
                with rasterio.open(
                    path,
                    "w",
                    driver="GTiff",
                    height=2,
                    width=2,
                    count=2,
                    dtype="float32",
                    nodata=-9999.0,
                    crs=crs,
                    transform=transform,
                ) as dst:
                    dst.write(b1, 1)
                    dst.write(b2, 2)

            res_b1 = utils.calc_regression_metrics(gt_path, pred_path, band=1)
            self.assertEqual(res_b1["count"], 3)
            self.assertAlmostEqual(res_b1["rmse"], 0.0)

            res_b2 = utils.calc_regression_metrics(gt_path, pred_path, band=2)
            self.assertEqual(res_b2["count"], 4)
            self.assertAlmostEqual(res_b2["bias"], 1.0)
            self.assertAlmostEqual(res_b2["rmse"], 1.0)

            with self.assertRaisesRegex(ValueError, "Raster CRS mismatch"):
                utils.calc_regression_metrics(gt_path, bad_crs_path)
            with self.assertRaisesRegex(ValueError, "Raster transform mismatch"):
                utils.calc_regression_metrics(gt_path, bad_tf_path)

    def test_invalid_arguments_and_shape_mismatch(self):
        arr = np.array([1.0, 2.0, 3.0])
        with self.assertRaisesRegex(ValueError, "Shape mismatch"):
            utils.calc_regression_metrics(arr, np.array([1.0, 2.0]))
        with self.assertRaisesRegex(ValueError, "nrmse_norm"):
            utils.calc_regression_metrics(arr, arr, nrmse_norm="max")
        with self.assertRaisesRegex(ValueError, "ddof"):
            utils.calc_regression_metrics(arr, arr, ddof=2)
        with self.assertRaisesRegex(ValueError, "ddof"):
            utils.calc_regression_metrics(arr, arr, ddof=True)
        with self.assertRaisesRegex(ValueError, "band"):
            utils.calc_regression_metrics(arr, arr, band=0)
        with self.assertRaisesRegex(ValueError, "band"):
            utils.calc_regression_metrics(arr, arr, band=True)
        with self.assertRaisesRegex(ValueError, "nodata"):
            utils.calc_regression_metrics(arr, arr, nodata=True)

    def test_lazy_export_surface(self):
        import geoai

        self.assertIn("calc_regression_metrics", geoai._LAZY_SYMBOL_MAP)
        self.assertIn("calc_regression_metrics", geoai.utils.__all__)
        self.assertIs(
            geoai.calc_regression_metrics, geoai.utils.calc_regression_metrics
        )

    def test_native_dtype_nodata_matching(self):
        # float32 sentinel matching before float64 upcast
        gt_f32 = np.array([-3.4028235e38, 1.0, 2.0], dtype=np.float32)
        pred_f32 = np.array([0.0, 1.0, 2.0], dtype=np.float32)
        res_max = utils.calc_regression_metrics(gt_f32, pred_f32, nodata=-3.4028235e38)
        self.assertEqual(res_max["count"], 2)
        self.assertAlmostEqual(res_max["rmse"], 0.0)

        gt_p1 = np.array([0.1, 1.0, 2.0], dtype=np.float32)
        pred_p1 = np.array([9.0, 1.0, 2.0], dtype=np.float32)
        res_p1 = utils.calc_regression_metrics(gt_p1, pred_p1, nodata=0.1)
        self.assertEqual(res_p1["count"], 2)
        self.assertAlmostEqual(res_p1["rmse"], 0.0)

        # Out-of-range and fractional sentinels on uint8 must not raise OverflowError
        gt_u8 = np.array([10, 20, 30], dtype=np.uint8)
        res_oob = utils.calc_regression_metrics(gt_u8, gt_u8, nodata=-9999.0)
        self.assertEqual(res_oob["count"], 3)
        res_frac = utils.calc_regression_metrics(gt_u8, gt_u8, nodata=0.5)
        self.assertEqual(res_frac["count"], 3)

        # Exact int64 sentinel matching (beyond float64 53-bit precision)
        sentinel_i64 = 2**54 + 1
        gt_i64 = np.array([sentinel_i64, 10, 20], dtype=np.int64)
        pred_i64 = np.array([0, 10, 20], dtype=np.int64)
        res_i64 = utils.calc_regression_metrics(gt_i64, pred_i64, nodata=sentinel_i64)
        self.assertEqual(res_i64["count"], 2)
        self.assertAlmostEqual(res_i64["rmse"], 0.0)

    def test_exact_constancy_with_float_rounding_values(self):
        gt_const = np.full(3, 0.1, dtype=np.float64)
        res_same = utils.calc_regression_metrics(gt_const, gt_const)
        self.assertEqual(res_same["r2"], 1.0)
        self.assertEqual(res_same["ccc"], 1.0)
        for key in ("pearson_r", "rpd", "rpiq", "nrmse"):
            self.assertTrue(np.isnan(res_same[key]), f"{key}={res_same[key]!r}")
        for norm in ("std", "iqr"):
            res_n = utils.calc_regression_metrics(gt_const, gt_const, nrmse_norm=norm)
            self.assertTrue(np.isnan(res_n["nrmse"]))

        pred_diff = np.full(3, 1.1, dtype=np.float64)
        res_diff = utils.calc_regression_metrics(gt_const, pred_diff, nrmse_norm="std")
        self.assertAlmostEqual(res_diff["rmse"], 1.0)
        self.assertEqual(res_diff["ccc"], 0.0)
        for key in ("r2", "pearson_r", "rpd", "rpiq", "nrmse"):
            self.assertTrue(np.isnan(res_diff[key]), f"{key}={res_diff[key]!r}")

    def test_extreme_scales_no_overflow_or_underflow(self):
        import math
        import warnings

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", RuntimeWarning)
            for scale in (1e-100, 1e100):
                arr = np.array([0.0, scale, 2.0 * scale], dtype=np.float64)
                res = utils.calc_regression_metrics(arr, arr)
                self.assertAlmostEqual(res["pearson_r"], 1.0)
                self.assertAlmostEqual(res["ccc"], 1.0)
                self.assertAlmostEqual(res["r2"], 1.0)
                self.assertAlmostEqual(res["rmse"], 0.0)

            res_big_rmse = utils.calc_regression_metrics(
                np.array([0.0]), np.array([1e200])
            )
            self.assertAlmostEqual(res_big_rmse["rmse"], 1e200, delta=1e185)
            self.assertTrue(math.isinf(res_big_rmse["mse"]))

            res_big_ubrmse = utils.calc_regression_metrics(
                np.array([0.0, 0.0]), np.array([1e200, 0.0])
            )
            self.assertAlmostEqual(res_big_ubrmse["ubrmse"], 5e199, delta=1e185)
        self.assertEqual(caught, [])

    def test_overflow_safe_means_and_mse(self):
        import math
        import warnings

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", RuntimeWarning)

            res_mean = utils.calc_regression_metrics(
                np.zeros(3, dtype=np.float64), np.full(3, 1e308, dtype=np.float64)
            )
            self.assertAlmostEqual(res_mean["bias"], 1e308, delta=1e294)
            self.assertAlmostEqual(res_mean["mae"], 1e308, delta=1e294)
            self.assertAlmostEqual(res_mean["rmse"], 1e308, delta=1e294)
            self.assertEqual(res_mean["ubrmse"], 0.0)
            self.assertTrue(math.isinf(res_mean["mse"]))

            arr_huge = np.array([8e307, 9e307, 1e308], dtype=np.float64)
            res_corr = utils.calc_regression_metrics(arr_huge, arr_huge)
            self.assertAlmostEqual(res_corr["pearson_r"], 1.0)
            self.assertAlmostEqual(res_corr["ccc"], 1.0)
            self.assertEqual(res_corr["r2"], 1.0)
            self.assertEqual(res_corr["rmse"], 0.0)

            res_mse = utils.calc_regression_metrics(
                np.zeros(3, dtype=np.float64), np.full(3, 1e154, dtype=np.float64)
            )
            self.assertTrue(math.isfinite(res_mse["mse"]))
            self.assertAlmostEqual(res_mse["mse"], 1e308, delta=1e294)
            self.assertAlmostEqual(res_mse["rmse"], 1e154, delta=1e140)
        self.assertEqual(caught, [])

    def test_prescaled_difference_avoids_overflow(self):
        import math
        import warnings

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", RuntimeWarning)

            gt = np.array([-1e308, 0.0, 0.0], dtype=np.float64)
            pred = np.array([1e308, 0.0, 0.0], dtype=np.float64)
            res = utils.calc_regression_metrics(gt, pred)
            self.assertAlmostEqual(
                res["rmse"], (2.0 / math.sqrt(3.0)) * 1e308, delta=1e294
            )
            self.assertAlmostEqual(res["bias"], (2.0 / 3.0) * 1e308, delta=1e294)
            self.assertAlmostEqual(res["mae"], (2.0 / 3.0) * 1e308, delta=1e294)
            self.assertAlmostEqual(
                res["ubrmse"], math.sqrt(8.0 / 9.0) * 1e308, delta=1e294
            )
            self.assertAlmostEqual(res["r2"], -5.0, places=12)
            self.assertAlmostEqual(res["pearson_r"], -1.0, places=12)
            for k in ("rmse", "bias", "mae", "ubrmse", "r2", "pearson_r", "ccc"):
                self.assertTrue(math.isfinite(res[k]), f"{k}={res[k]!r}")

            gt_alt = np.array([-1e308, 1e308, 0.0, 0.0], dtype=np.float64)
            pred_alt = np.array([1e308, -1e308, 0.0, 0.0], dtype=np.float64)
            res_alt = utils.calc_regression_metrics(gt_alt, pred_alt)
            self.assertAlmostEqual(res_alt["rmse"], math.sqrt(2.0) * 1e308, delta=1e294)
            self.assertAlmostEqual(res_alt["bias"], 0.0, delta=1e294)
            self.assertAlmostEqual(res_alt["mae"], 1e308, delta=1e294)
            self.assertAlmostEqual(
                res_alt["ubrmse"], math.sqrt(2.0) * 1e308, delta=1e294
            )
            self.assertAlmostEqual(res_alt["r2"], -3.0, places=12)
            self.assertAlmostEqual(res_alt["pearson_r"], -1.0, places=12)
            for k in ("rmse", "bias", "mae", "ubrmse", "r2", "pearson_r", "ccc"):
                self.assertTrue(math.isfinite(res_alt[k]), f"{k}={res_alt[k]!r}")
        self.assertEqual(caught, [])

    def test_ccc_subnormal_identical_inputs(self):
        import warnings

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", RuntimeWarning)
            a = np.array([0.0, np.nextafter(0.0, 1.0)], dtype=np.float64)
            res = utils.calc_regression_metrics(a, a)
            self.assertAlmostEqual(res["ccc"], 1.0)
            self.assertAlmostEqual(res["pearson_r"], 1.0)
            self.assertEqual(res["r2"], 1.0)
            self.assertEqual(res["rmse"], 0.0)
        self.assertEqual(caught, [])

    def test_imprecise_64bit_integers_rejected_after_masking(self):
        # Distinct int64 values that round identically in float64 must fail loudly.
        with self.assertRaisesRegex(ValueError, "exact float64 range"):
            utils.calc_regression_metrics(
                np.array([2**60], dtype=np.int64),
                np.array([2**60 + 1], dtype=np.int64),
            )
        with self.assertRaisesRegex(ValueError, "exact float64 range"):
            utils.calc_regression_metrics(
                np.array([np.iinfo(np.int64).min, 0], dtype=np.int64),
                np.array([0, 0], dtype=np.int64),
            )
        with self.assertRaisesRegex(ValueError, "exact float64 range"):
            utils.calc_regression_metrics(
                np.array([2**60, 1], dtype=np.uint64),
                np.array([2**60, 1], dtype=np.uint64),
            )

        # Boundary +/- 2**53 remain exact in float64 and succeed.
        bound = 2**53
        res_bound = utils.calc_regression_metrics(
            np.array([-bound, bound], dtype=np.int64),
            np.array([-bound, bound], dtype=np.int64),
        )
        self.assertEqual(res_bound["count"], 2)
        self.assertEqual(res_bound["r2"], 1.0)

        # Out-of-range int64 pixels excluded by explicit nodata or mask are allowed.
        gt_nd = np.array([2**60, 10, 20], dtype=np.int64)
        pred_nd = np.array([2**60 + 1, 10, 20], dtype=np.int64)
        res_nd = utils.calc_regression_metrics(gt_nd, pred_nd, nodata=2**60)
        self.assertEqual(res_nd["count"], 2)
        self.assertEqual(res_nd["rmse"], 0.0)

        gt_ma = np.ma.array([2**60, 10, 20], mask=[True, False, False], dtype=np.int64)
        pred_ma = np.array([0, 10, 20], dtype=np.int64)
        res_ma = utils.calc_regression_metrics(gt_ma, pred_ma)
        self.assertEqual(res_ma["count"], 2)
        self.assertEqual(res_ma["rmse"], 0.0)

    def test_cancellation_per_side_scaling_subnormal_ccc_and_ratios(self):
        import math
        import warnings

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", RuntimeWarning)

            # 1. Cancellation-aware mean retains tiny residual after large terms cancel.
            a = np.array([1e200, -1e200, 1e-200], dtype=np.float64)
            res_cancel = utils.calc_regression_metrics(np.zeros(3), a)
            self.assertAlmostEqual(res_cancel["bias"], 1e-200 / 3.0, delta=1e-212)
            res_cancel_self = utils.calc_regression_metrics(a, a, nrmse_norm="mean")
            self.assertEqual(res_cancel_self["nrmse"], 0.0)

            # 2. Independent per-side scaling preserves subnormal reference alongside huge pred.
            s = np.nextafter(0.0, 1.0)
            gt_tiny = np.array([0.0, s, 2.0 * s], dtype=np.float64)
            pred_huge = np.array([0.0, 5e307, 1e308], dtype=np.float64)
            res_mixed = utils.calc_regression_metrics(gt_tiny, pred_huge)
            self.assertAlmostEqual(res_mixed["pearson_r"], 1.0)
            self.assertTrue(math.isinf(res_mixed["r2"]) and res_mixed["r2"] < 0)
            self.assertTrue(math.isinf(res_mixed["nrmse"]) and res_mixed["nrmse"] > 0)

            # 3. Separate deviation exponents prevent CCC covariance underflow.
            res_ccc1 = utils.calc_regression_metrics(
                np.array([0.0, 1e-323, 2e-323], dtype=np.float64),
                np.array([-1.0, 0.0, 1.0], dtype=np.float64),
            )
            self.assertGreater(res_ccc1["ccc"], 0.0)
            self.assertTrue(math.isclose(res_ccc1["ccc"], 2e-323, rel_tol=0.25))

            res_ccc2 = utils.calc_regression_metrics(
                np.array([1.0, 1.5, 2.0], dtype=np.float64),
                np.array([0.0, 1e-322, 2e-322], dtype=np.float64),
            )
            self.assertGreater(res_ccc2["ccc"], 0.0)
            self.assertTrue(math.isclose(res_ccc2["ccc"], 3e-323, rel_tol=0.25))

            # 4. Normalized ratio division prevents premature RPIQ/NRMSE/RPD overflow.
            gt_r = np.r_[np.tile([-1e307, 1e307], 50), 0.0]
            pred_r = gt_r.copy()
            pred_r[-1] = float(2**332)
            res_r = utils.calc_regression_metrics(gt_r, pred_r)
            self.assertTrue(math.isfinite(res_r["rpiq"]))
            self.assertTrue(
                math.isclose(res_r["rpiq"], 2.29737622377926e208, rel_tol=1e-12)
            )
            self.assertTrue(math.isfinite(res_r["rpd"]))
            self.assertTrue(math.isfinite(res_r["nrmse"]))
        self.assertEqual(caught, [])

    def test_subnormal_residual_centering_and_mixed_magnitude_residuals(self):
        import math
        import warnings

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", RuntimeWarning)

            # 1. Subnormal residual centering must not leave residual uncentered.
            s = np.nextafter(0.0, 1.0)
            res_sub = utils.calc_regression_metrics(
                np.zeros(3, dtype=np.float64),
                np.array([0.0, 0.0, s], dtype=np.float64),
            )
            self.assertEqual(res_sub["ubrmse"], 0.0)
            self.assertEqual(res_sub["bias"], 0.0)
            self.assertEqual(res_sub["mae"], 0.0)
            self.assertEqual(res_sub["rmse"], s)

            # 2. Large operands with representable tiny residual keep exact residual.
            res_tiny = utils.calc_regression_metrics(
                np.array([1e308, 0.0], dtype=np.float64),
                np.array([1e308, 1e-323], dtype=np.float64),
            )
            self.assertEqual(res_tiny["bias"], 5e-324)
            self.assertEqual(res_tiny["mae"], 5e-324)
            self.assertEqual(res_tiny["ubrmse"], 5e-324)
            self.assertEqual(res_tiny["rmse"], 5e-324)

            # 3. Mixed overflowing-cancelling and tiny finite residual preserves bias.
            res_mix = utils.calc_regression_metrics(
                np.array([-1e308, 1e308, 0.0], dtype=np.float64),
                np.array([1e308, -1e308, 1e-323], dtype=np.float64),
            )
            self.assertEqual(res_mix["bias"], 5e-324)
            self.assertTrue(
                math.isclose(res_mix["mae"], (4.0 / 3.0) * 1e308, rel_tol=1e-12)
            )
            expected_rms = math.sqrt(8.0 / 3.0) * 1e308
            self.assertTrue(math.isclose(res_mix["rmse"], expected_rms, rel_tol=1e-12))
            self.assertTrue(
                math.isclose(res_mix["ubrmse"], expected_rms, rel_tol=1e-12)
            )

            # 4. Constant overflowing difference keeps ubrmse == 0.0.
            res_const_ov = utils.calc_regression_metrics(
                np.array([-1e308, -1e308], dtype=np.float64),
                np.array([1e308, 1e308], dtype=np.float64),
            )
            self.assertEqual(res_const_ov["ubrmse"], 0.0)
            self.assertTrue(
                math.isinf(res_const_ov["bias"]) and res_const_ov["bias"] > 0
            )
            self.assertTrue(math.isinf(res_const_ov["mae"]) and res_const_ov["mae"] > 0)
            self.assertTrue(
                math.isinf(res_const_ov["rmse"]) and res_const_ov["rmse"] > 0
            )
        self.assertEqual(caught, [])

    def test_cross_group_cancellation_large_offset_centering_and_iqr(self):
        import math
        import warnings

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", RuntimeWarning)

            # 1. Exact cancellation across overflowing and finite residual groups.
            gt_cg = np.array([-1e308, 0.0, 0.0, 0.0], dtype=np.float64)
            pred_cg = np.array([1e308, -1e308, -1e308, 1.0], dtype=np.float64)
            res_cg = utils.calc_regression_metrics(gt_cg, pred_cg)
            self.assertEqual(res_cg["bias"], 0.25)
            self.assertTrue(math.isclose(res_cg["mae"], 1e308, rel_tol=1e-12))
            expected_rmse_cg = math.sqrt(1.5) * 1e308
            self.assertTrue(
                math.isclose(res_cg["rmse"], expected_rmse_cg, rel_tol=1e-12)
            )
            self.assertTrue(
                math.isclose(res_cg["ubrmse"], expected_rmse_cg, rel_tol=1e-12)
            )

            # 2. Large-offset operand centering and offset-adjusted IQR.
            gt_off = np.array([1e16, 1e16 + 2.0], dtype=np.float64)
            pred_off = np.array([1e16 + 2.0, 1e16], dtype=np.float64)
            res_range = utils.calc_regression_metrics(
                gt_off, pred_off, nrmse_norm="range"
            )
            self.assertAlmostEqual(res_range["pearson_r"], -1.0)
            self.assertAlmostEqual(res_range["ccc"], -1.0)
            self.assertAlmostEqual(res_range["r2"], -3.0)
            self.assertAlmostEqual(res_range["rpd"], 0.5)
            self.assertAlmostEqual(res_range["rpiq"], 0.5)
            self.assertAlmostEqual(res_range["nrmse"], 1.0)
            res_std = utils.calc_regression_metrics(gt_off, pred_off, nrmse_norm="std")
            self.assertAlmostEqual(res_std["nrmse"], 2.0)
            res_iqr = utils.calc_regression_metrics(gt_off, pred_off, nrmse_norm="iqr")
            self.assertAlmostEqual(res_iqr["nrmse"], 2.0)

            # 3. Large-offset residual centering preserves ubrmse.
            res_ub = utils.calc_regression_metrics(
                np.array([0.0, 0.0], dtype=np.float64),
                np.array([1e16, 1e16 + 2.0], dtype=np.float64),
            )
            self.assertAlmostEqual(res_ub["ubrmse"], 1.0)

            # 4. Non-zero mean offset around large coordinates preserves CCC.
            res_shift = utils.calc_regression_metrics(
                np.array([1e16, 1e16 + 2.0], dtype=np.float64),
                np.array([1e16 + 2.0, 1e16 + 4.0], dtype=np.float64),
            )
            self.assertAlmostEqual(res_shift["pearson_r"], 1.0)
            self.assertAlmostEqual(res_shift["bias"], 2.0)
            self.assertAlmostEqual(res_shift["ubrmse"], 0.0)
            self.assertAlmostEqual(res_shift["ccc"], 1.0 / 3.0)
        self.assertEqual(caught, [])


if __name__ == "__main__":
    unittest.main()
