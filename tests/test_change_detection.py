#!/usr/bin/env python

"""Tests for `geoai.change_detection` module."""

import inspect
import os
import tempfile
import unittest
from unittest.mock import MagicMock, patch

import numpy as np

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


class _FakeAnyChange:
    """Mimics torchange's AnyChange hyperparameter storage.

    ``set_hyperparameters`` assigns every argument unconditionally, exactly
    like the upstream implementation, and ``bitemporal_match`` is stored as
    ``use_bitemporal_match``.
    """

    def __init__(self, *args, **kwargs):
        pass

    def make_mask_generator(self, **kwargs):
        pass

    def set_hyperparameters(
        self,
        change_confidence_threshold=155,
        auto_threshold=False,
        use_normalized_feature=True,
        area_thresh=0.8,
        match_hist=False,
        object_sim_thresh=60,
        bitemporal_match=True,
    ):
        self.area_thresh = area_thresh
        self.match_hist = match_hist
        self.change_confidence_threshold = change_confidence_threshold
        self.auto_threshold = auto_threshold
        self.use_normalized_feature = use_normalized_feature
        self.object_sim_thresh = object_sim_thresh
        self.use_bitemporal_match = bitemporal_match


def _create_test_geotiff(path, width=64, height=64, bands=3, dtype="uint8"):
    """Create a minimal GeoTIFF for testing."""
    import rasterio
    from rasterio.transform import from_bounds

    data = np.random.randint(0, 256, (bands, height, width), dtype=np.uint8)
    if dtype != "uint8":
        data = data.astype(dtype)
    transform = from_bounds(-77.05, 38.88, -77.04, 38.89, width, height)

    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        height=height,
        width=width,
        count=bands,
        dtype=dtype,
        crs="EPSG:4326",
        transform=transform,
    ) as dst:
        dst.write(data)
    return data


# ---------------------------------------------------------------------------
# Import tests
# ---------------------------------------------------------------------------


class TestChangeDetectionImport(unittest.TestCase):
    def test_module_imports(self):
        import geoai.change_detection

        self.assertTrue(hasattr(geoai.change_detection, "ChangeDetection"))

    def test_changestar_detection_exists(self):
        from geoai.change_detection import ChangeStarDetection

        self.assertTrue(callable(ChangeStarDetection))

    def test_list_changestar_models_exists(self):
        from geoai.change_detection import list_changestar_models

        self.assertTrue(callable(list_changestar_models))

    def test_download_checkpoint_exists(self):
        from geoai.change_detection import download_checkpoint

        self.assertTrue(callable(download_checkpoint))


# ---------------------------------------------------------------------------
# Init tests
# ---------------------------------------------------------------------------


class TestChangeDetectionInit(unittest.TestCase):
    @patch("geoai.change_detection.AnyChange", None)
    def test_init_raises_without_torchange(self):
        from geoai.change_detection import ChangeDetection

        with self.assertRaises(ImportError) as ctx:
            ChangeDetection()
        self.assertIn("torchange", str(ctx.exception))

    @patch("geoai.change_detection.download_checkpoint")
    @patch("geoai.change_detection.AnyChange")
    def test_init_with_mocked_torchange(self, mock_anychange, mock_download):
        mock_model = MagicMock()
        mock_anychange.return_value = mock_model
        mock_download.return_value = "/fake/checkpoint.pth"

        from geoai.change_detection import ChangeDetection

        detector = ChangeDetection()
        self.assertIsNotNone(detector.model)
        mock_anychange.assert_called_once()
        mock_model.make_mask_generator.assert_called_once()
        mock_model.set_hyperparameters.assert_called_once()

    @patch("geoai.change_detection.download_checkpoint")
    @patch("geoai.change_detection.AnyChange")
    def test_init_with_custom_checkpoint(self, mock_anychange, mock_download):
        mock_model = MagicMock()
        mock_anychange.return_value = mock_model

        from geoai.change_detection import ChangeDetection

        detector = ChangeDetection(sam_checkpoint="/custom/ckpt.pth")
        self.assertEqual(detector.sam_checkpoint, "/custom/ckpt.pth")
        mock_download.assert_not_called()

    @patch("geoai.change_detection.download_checkpoint")
    @patch("geoai.change_detection.AnyChange")
    def test_init_model_types(self, mock_anychange, mock_download):
        mock_model = MagicMock()
        mock_anychange.return_value = mock_model
        mock_download.return_value = "/fake/ckpt.pth"

        from geoai.change_detection import ChangeDetection

        for model_type in ["vit_h", "vit_l", "vit_b"]:
            detector = ChangeDetection(sam_model_type=model_type)
            self.assertEqual(detector.sam_model_type, model_type)


# ---------------------------------------------------------------------------
# set_hyperparameters / set_mask_generator_params
# ---------------------------------------------------------------------------


class TestSetHyperparameters(unittest.TestCase):
    @patch("geoai.change_detection.download_checkpoint")
    @patch("geoai.change_detection.AnyChange")
    def setUp(self, mock_anychange, mock_download):
        self.mock_model = MagicMock()
        mock_anychange.return_value = self.mock_model
        mock_download.return_value = "/fake/ckpt.pth"

        from geoai.change_detection import ChangeDetection

        self.detector = ChangeDetection()

    def test_set_hyperparameters_delegates(self):
        self.detector.set_hyperparameters(change_confidence_threshold=200)
        # Called during init + explicit call
        self.assertGreaterEqual(self.mock_model.set_hyperparameters.call_count, 2)

    def test_set_hyperparameters_passes_kwargs(self):
        self.detector.set_hyperparameters(
            change_confidence_threshold=180,
            auto_threshold=True,
            bitemporal_match=False,
        )
        call_kwargs = self.mock_model.set_hyperparameters.call_args[1]
        self.assertEqual(call_kwargs["change_confidence_threshold"], 180)
        self.assertTrue(call_kwargs["auto_threshold"])
        self.assertFalse(call_kwargs["bitemporal_match"])

    def test_set_hyperparameters_noop_without_model(self):
        self.detector.model = None
        # Should not raise
        self.detector.set_hyperparameters()

    def test_set_mask_generator_params_delegates(self):
        self.detector.set_mask_generator_params(
            points_per_side=16, stability_score_thresh=0.9
        )
        self.assertGreaterEqual(self.mock_model.make_mask_generator.call_count, 2)

    def test_set_mask_generator_params_noop_without_model(self):
        self.detector.model = None
        self.detector.set_mask_generator_params()


class TestSetHyperparametersPreservesUnspecified(unittest.TestCase):
    """Regression tests for issue #844: set_hyperparameters() must not reset
    parameters the caller did not pass."""

    @patch("geoai.change_detection.download_checkpoint")
    @patch("geoai.change_detection.AnyChange", _FakeAnyChange)
    def setUp(self, mock_download):
        mock_download.return_value = "/fake/ckpt.pth"

        from geoai.change_detection import ChangeDetection

        self.detector = ChangeDetection()

    def test_init_defaults_applied(self):
        self.assertEqual(self.detector.model.change_confidence_threshold, 145)
        self.assertTrue(self.detector.model.use_normalized_feature)
        self.assertTrue(self.detector.model.use_bitemporal_match)

    def test_updating_one_param_preserves_others(self):
        self.detector.set_hyperparameters(area_thresh=0.9)
        self.assertEqual(self.detector.model.area_thresh, 0.9)
        # Threshold must stay at the init value (145), not reset to
        # torchange's default (155).
        self.assertEqual(self.detector.model.change_confidence_threshold, 145)
        self.assertEqual(self.detector.model.object_sim_thresh, 60)
        self.assertTrue(self.detector.model.use_bitemporal_match)

    def test_no_args_is_a_noop(self):
        self.detector.set_hyperparameters(change_confidence_threshold=170)
        self.detector.set_hyperparameters()
        self.assertEqual(self.detector.model.change_confidence_threshold, 170)

    def test_noop_without_model_even_with_args(self):
        self.detector.model = None
        # Should not raise
        self.detector.set_hyperparameters(area_thresh=0.9)

    def test_bitemporal_match_maps_to_model_attribute(self):
        self.detector.set_hyperparameters(bitemporal_match=False)
        self.assertFalse(self.detector.model.use_bitemporal_match)
        self.detector.set_hyperparameters(match_hist=True)
        self.assertFalse(self.detector.model.use_bitemporal_match)

    def test_false_and_zero_values_are_forwarded(self):
        self.detector.set_hyperparameters(
            use_normalized_feature=False, object_sim_thresh=0
        )
        self.assertFalse(self.detector.model.use_normalized_feature)
        self.assertEqual(self.detector.model.object_sim_thresh, 0)


# ---------------------------------------------------------------------------
# Signature tests
# ---------------------------------------------------------------------------


class TestChangeDetectionSignatures(unittest.TestCase):
    def test_change_detection_init_params(self):
        from geoai.change_detection import ChangeDetection

        sig = inspect.signature(ChangeDetection.__init__)
        self.assertIn("sam_model_type", sig.parameters)
        self.assertIn("sam_checkpoint", sig.parameters)

    def test_set_hyperparameters_params(self):
        from geoai.change_detection import ChangeDetection

        sig = inspect.signature(ChangeDetection.set_hyperparameters)
        expected = [
            "change_confidence_threshold",
            "auto_threshold",
            "use_normalized_feature",
            "area_thresh",
            "match_hist",
            "object_sim_thresh",
            "bitemporal_match",
        ]
        for p in expected:
            self.assertIn(p, sig.parameters)

    def test_set_mask_generator_params_signature(self):
        from geoai.change_detection import ChangeDetection

        sig = inspect.signature(ChangeDetection.set_mask_generator_params)
        expected = [
            "points_per_side",
            "points_per_batch",
            "pred_iou_thresh",
            "stability_score_thresh",
            "box_nms_thresh",
            "min_mask_region_area",
        ]
        for p in expected:
            self.assertIn(p, sig.parameters)

    def test_detect_changes_params(self):
        from geoai.change_detection import ChangeDetection

        sig = inspect.signature(ChangeDetection.detect_changes)
        expected = [
            "image1_path",
            "image2_path",
            "output_path",
            "target_size",
            "return_results",
            "export_probability",
            "return_detailed_results",
        ]
        for p in expected:
            self.assertIn(p, sig.parameters)


# ---------------------------------------------------------------------------
# _read_and_align_images
# ---------------------------------------------------------------------------


class TestReadAndAlignImages(unittest.TestCase):
    @patch("geoai.change_detection.download_checkpoint")
    @patch("geoai.change_detection.AnyChange")
    def setUp(self, mock_anychange, mock_download):
        mock_model = MagicMock()
        mock_anychange.return_value = mock_model
        mock_download.return_value = "/fake/ckpt.pth"

        from geoai.change_detection import ChangeDetection

        self.detector = ChangeDetection()

    def test_read_and_align_overlapping_images(self):
        with tempfile.TemporaryDirectory() as td:
            path1 = os.path.join(td, "img1.tif")
            path2 = os.path.join(td, "img2.tif")
            _create_test_geotiff(path1, width=64, height=64, bands=3)
            _create_test_geotiff(path2, width=64, height=64, bands=3)

            img1, img2, transform, crs, orig_shape = (
                self.detector._read_and_align_images(path1, path2, target_size=32)
            )
            self.assertEqual(img1.shape, (32, 32, 3))
            self.assertEqual(img2.shape, (32, 32, 3))
            self.assertIsNotNone(transform)
            self.assertIsNotNone(crs)

    def test_read_and_align_no_resize_needed(self):
        with tempfile.TemporaryDirectory() as td:
            path1 = os.path.join(td, "img1.tif")
            path2 = os.path.join(td, "img2.tif")
            _create_test_geotiff(path1, width=32, height=32, bands=3)
            _create_test_geotiff(path2, width=32, height=32, bands=3)

            img1, img2, _, _, _ = self.detector._read_and_align_images(
                path1, path2, target_size=32
            )
            # Shape should be roughly target_size (may differ slightly due to alignment)
            self.assertEqual(img1.ndim, 3)

    def test_read_and_align_non_overlapping_raises(self):
        """Images with non-overlapping bounds should raise ValueError."""
        import rasterio
        from rasterio.transform import from_bounds

        with tempfile.TemporaryDirectory() as td:
            path1 = os.path.join(td, "img1.tif")
            path2 = os.path.join(td, "img2.tif")

            # First image at one location
            data = np.random.randint(0, 256, (3, 32, 32), dtype=np.uint8)
            t1 = from_bounds(0, 0, 1, 1, 32, 32)
            with rasterio.open(
                path1,
                "w",
                driver="GTiff",
                height=32,
                width=32,
                count=3,
                dtype="uint8",
                crs="EPSG:4326",
                transform=t1,
            ) as dst:
                dst.write(data)

            # Second image at distant location
            t2 = from_bounds(100, 100, 101, 101, 32, 32)
            with rasterio.open(
                path2,
                "w",
                driver="GTiff",
                height=32,
                width=32,
                count=3,
                dtype="uint8",
                crs="EPSG:4326",
                transform=t2,
            ) as dst:
                dst.write(data)

            with self.assertRaises(ValueError) as ctx:
                self.detector._read_and_align_images(path1, path2)
            self.assertIn("overlap", str(ctx.exception).lower())

    def test_read_and_align_multiband_truncation(self):
        """Images with >3 bands should be truncated to RGB."""
        with tempfile.TemporaryDirectory() as td:
            path1 = os.path.join(td, "img1.tif")
            path2 = os.path.join(td, "img2.tif")
            _create_test_geotiff(path1, width=32, height=32, bands=6)
            _create_test_geotiff(path2, width=32, height=32, bands=6)

            img1, img2, _, _, _ = self.detector._read_and_align_images(
                path1, path2, target_size=32
            )
            self.assertEqual(img1.shape[2], 3)
            self.assertEqual(img2.shape[2], 3)

    def test_read_and_align_float_images(self):
        """Float dtype images should be normalized to uint8."""
        with tempfile.TemporaryDirectory() as td:
            path1 = os.path.join(td, "img1.tif")
            path2 = os.path.join(td, "img2.tif")
            _create_test_geotiff(path1, width=32, height=32, bands=3, dtype="float32")
            _create_test_geotiff(path2, width=32, height=32, bands=3, dtype="float32")

            img1, img2, _, _, _ = self.detector._read_and_align_images(
                path1, path2, target_size=32
            )
            self.assertEqual(img1.dtype, np.uint8)
            self.assertEqual(img2.dtype, np.uint8)


class TestReadAndAlignNoDataAndCRS(unittest.TestCase):
    """Tests for NoData/NaN normalization, CRS validation, and fractional windows."""

    def setUp(self):
        from geoai.change_detection import ChangeDetection, ChangeStarDetection

        self._tmpdir = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmpdir.cleanup)
        self.cd = ChangeDetection.__new__(ChangeDetection)
        self.cs = ChangeStarDetection.__new__(ChangeStarDetection)

    def _write_raster(
        self,
        name,
        data,
        *,
        crs="EPSG:32618",
        transform=None,
        nodata=None,
    ):
        import rasterio
        from rasterio.transform import Affine

        path = os.path.join(self._tmpdir.name, name)
        c, h, w = data.shape
        if transform is None:
            transform = Affine(1.0, 0.0, 500000.0, 0.0, -1.0, 4500000.0)
        with rasterio.open(
            path,
            "w",
            driver="GTiff",
            height=h,
            width=w,
            count=c,
            dtype=data.dtype,
            crs=crs,
            transform=transform,
            nodata=nodata,
        ) as dst:
            dst.write(data)
        return path

    def test_nan_nodata_preserves_valid_contrast(self):
        """A NaN pixel must not wipe float32 satellite imagery to all zeros."""
        arr = np.linspace(0.1, 0.9, 3 * 32 * 32, dtype=np.float32).reshape(3, 32, 32)
        arr[:, 0, 0] = np.nan
        p1 = self._write_raster("nan1.tif", arr, nodata=np.nan)
        p2 = self._write_raster("nan2.tif", arr, nodata=np.nan)

        for img in (
            self.cd._read_and_align_images(p1, p2, target_size=32)[0],
            self.cs._read_and_align_images(p1, p2)[0],
            self.cs._read_geotiff(p1)[0],
        ):
            self.assertEqual(img.dtype, np.uint8)
            self.assertTrue(np.all(img[0, 0] == 0))
            self.assertEqual(int(img.max()), 255)
            self.assertGreater(int(img[16, 16, 1]), 100)

    def test_numeric_nodata_excluded_from_scaling(self):
        """Numeric NoData (-9999) must not crush valid reflectance dynamic range."""
        arr = np.linspace(0.1, 0.9, 3 * 32 * 32, dtype=np.float32).reshape(3, 32, 32)
        arr[:, 0, 0] = -9999.0
        p1 = self._write_raster("nd1.tif", arr, nodata=-9999.0)
        p2 = self._write_raster("nd2.tif", arr, nodata=-9999.0)

        for img in (
            self.cd._read_and_align_images(p1, p2, target_size=32)[0],
            self.cs._read_and_align_images(p1, p2)[0],
        ):
            self.assertTrue(np.all(img[0, 0] == 0))
            valid = img[1:, :, :]
            self.assertLess(int(valid.min()), 10)
            self.assertEqual(int(valid.max()), 255)

    def test_constant_and_all_nan_float_return_zeros_without_warning(self):
        """Constant or all-NaN float rasters return clean uint8 zeros."""
        import warnings

        const = np.full((3, 16, 16), 0.5, dtype=np.float32)
        all_nan = np.full((3, 16, 16), np.nan, dtype=np.float32)
        p_const = self._write_raster("const.tif", const)
        p_nan = self._write_raster("all_nan.tif", all_nan, nodata=np.nan)

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", RuntimeWarning)
            img_c1, img_c2, _, _, _ = self.cd._read_and_align_images(
                p_const, p_const, target_size=16
            )
            img_n1, img_n2, _, _, _ = self.cd._read_and_align_images(
                p_nan, p_nan, target_size=16
            )
        self.assertEqual(caught, [])
        self.assertTrue(np.all(img_c1 == 0))
        self.assertTrue(np.all(img_c2 == 0))
        self.assertTrue(np.all(img_n1 == 0))
        self.assertTrue(np.all(img_n2 == 0))

    def test_change_detection_rejects_mismatched_crs(self):
        """ChangeDetection must raise ValueError when CRS differs or one is missing."""
        arr = np.full((3, 32, 32), 100, dtype=np.uint8)
        p_z18 = self._write_raster("z18.tif", arr, crs="EPSG:32618")
        p_z19 = self._write_raster("z19.tif", arr, crs="EPSG:32619")
        p_none = self._write_raster("none_crs.tif", arr, crs=None)

        with self.assertRaisesRegex(ValueError, "CRS mismatch"):
            self.cd._read_and_align_images(p_z18, p_z19, target_size=32)
        with self.assertRaisesRegex(ValueError, "CRS mismatch"):
            self.cd._read_and_align_images(p_z18, p_none, target_size=32)

    def test_fractional_overlap_window_transform_matches_extent(self):
        """Fractional overlap windows scale output transform to the read array shape."""
        from rasterio.transform import Affine

        p1 = self._write_raster(
            "t1.tif",
            np.full((3, 100, 100), 100, dtype=np.uint8),
            transform=Affine(1.0, 0.0, 0.0, 0.0, -1.0, 100.0),
        )
        p2 = self._write_raster(
            "t2.tif",
            np.full((3, 100, 100), 120, dtype=np.uint8),
            transform=Affine(1.0, 0.0, 20.6, 0.0, -1.0, 80.4),
        )
        img1, _, transform, _, shape = self.cs._read_and_align_images(p1, p2)
        h, w = shape
        self.assertEqual(img1.shape[:2], (h, w))
        self.assertEqual((h, w), (80, 79))
        # Upper-left and lower-right corners of the output array match intersection bounds
        self.assertAlmostEqual(transform.c, 20.6, places=6)
        self.assertAlmostEqual(transform.f, 80.4, places=6)
        right_x = transform.c + transform.a * w + transform.b * h
        bottom_y = transform.f + transform.d * w + transform.e * h
        self.assertAlmostEqual(right_x, 100.0, places=6)
        self.assertAlmostEqual(bottom_y, 0.0, places=6)

    def test_uint8_nodata_and_explicit_mask_precedence(self):
        """uint8 NoData pixels are zeroed; explicit raster masks override nodata."""
        import rasterio
        from rasterio.transform import Affine

        # uint8 with nodata=255 zeros masked corner while preserving valid pixels
        arr_u8 = np.full((3, 16, 16), 120, dtype=np.uint8)
        arr_u8[:, 0, 0] = 255
        p_u8 = self._write_raster("u8_nd.tif", arr_u8, nodata=255)
        img_u8, _, _, _ = self.cs._read_geotiff(p_u8)
        self.assertTrue(np.all(img_u8[0, 0] == 0))
        self.assertTrue(np.all(img_u8[1:, :, :] == 120))

        # Tuple window still works with _read_geotiff
        sub, _, _, shape = self.cs._read_geotiff(p_u8, window=((2, 10), (4, 12)))
        self.assertEqual(shape, (8, 8))
        self.assertEqual(sub.shape, (8, 8, 3))

        # uint16 with nodata=0 but an explicit all-valid internal mask keeps 0 valid
        arr_u16 = np.full((3, 8, 8), 200, dtype=np.uint16)
        arr_u16[:, 0, 0] = 0
        arr_u16[:, 0, 1] = 100
        p_mask = os.path.join(self._tmpdir.name, "explicit_mask.tif")
        with rasterio.open(
            p_mask,
            "w",
            driver="GTiff",
            height=8,
            width=8,
            count=3,
            dtype="uint16",
            crs="EPSG:32618",
            transform=Affine(1.0, 0.0, 500000.0, 0.0, -1.0, 4500000.0),
            nodata=0,
        ) as dst:
            dst.write(arr_u16)
            dst.write_mask(np.full((8, 8), 255, dtype=np.uint8))
        img_u16, _, _, _ = self.cs._read_geotiff(p_mask)
        # With 0 kept in range [0, 200], 100 scales to ~128 (not crushed to 0)
        self.assertTrue(np.all(img_u16[0, 0] == 0))
        self.assertGreater(int(img_u16[0, 1, 0]), 100)
        self.assertEqual(int(img_u16[1, 1, 0]), 255)

    def test_uint8_single_band_nodata_value_stays_valid(self):
        """A uint8 pixel is NoData only when every band holds the NoData value."""
        for nodata in (0, 255):
            with self.subTest(nodata=nodata):
                before = np.full((3, 16, 16), 100, dtype=np.uint8)
                before[0, :, 8:] = nodata  # e.g. dark water or a saturated roof
                before[:, 0, 0] = nodata
                after = np.full((3, 16, 16), 180, dtype=np.uint8)
                p1 = self._write_raster(f"b_{nodata}.tif", before, nodata=nodata)
                p2 = self._write_raster(f"a_{nodata}.tif", after, nodata=nodata)
                for img1, img2 in (
                    self.cd._read_and_align_images(p1, p2, target_size=16)[:2],
                    self.cs._read_and_align_images(p1, p2)[:2],
                ):
                    self.assertEqual(img1[4, 12].tolist(), [nodata, 100, 100])
                    self.assertEqual(img2[4, 12].tolist(), [180, 180, 180])
                    self.assertTrue(np.all(img1[0, 0] == 0))
                    self.assertTrue(np.all(img2[0, 0] == 0))

    def test_masked_resize_and_uint64_precision(self):
        """Masked pixels do not darken valid neighbors, zero jointly, and uint64/complex work."""
        arr_masked = np.full((3, 16, 16), 120, dtype=np.uint8)
        arr_masked[:, :8, :8] = 255
        arr_clean = np.full((3, 16, 16), 120, dtype=np.uint8)
        p_masked = self._write_raster("masked_u8.tif", arr_masked, nodata=255)
        p_clean = self._write_raster("clean_u8.tif", arr_clean)

        img_m, img_c, _, _, _ = self.cd._read_and_align_images(
            p_masked, p_clean, target_size=8
        )
        # Valid region adjacent to masked quadrant stays 120 (no zero-bleeding halo)
        self.assertTrue(np.all(img_m[4:, :, :] == 120))
        self.assertTrue(np.all(img_m[:, 4:, :] == 120))
        self.assertTrue(np.all(img_m[:4, :4, :] == 0))
        # Joint validity zeroes the masked quadrant in both images so no fake change occurs
        self.assertTrue(np.array_equal(img_m, img_c))

        # High-baseline uint64 retains full dynamic range without float64 cancellation
        base = np.uint64(1 << 60)
        vals = base + np.arange(3 * 8 * 8, dtype=np.uint64).reshape(3, 8, 8)
        p_u64 = self._write_raster("u64.tif", vals)
        img_u64, _, _, _ = self.cs._read_geotiff(p_u64)
        self.assertEqual(int(img_u64.min()), 0)
        self.assertEqual(int(img_u64.max()), 255)

        # Complex64 SAR imagery scales by magnitude cleanly without crashing
        real_part = np.linspace(0.0, 3.0, 3 * 8 * 8, dtype=np.float32)
        imag_part = np.linspace(0.0, 4.0, 3 * 8 * 8, dtype=np.float32)
        cplx = (real_part + 1j * imag_part).astype(np.complex64).reshape(3, 8, 8)
        p_cplx = self._write_raster("cplx.tif", cplx)
        img_cplx, _, _, _ = self.cs._read_geotiff(p_cplx)
        self.assertEqual(img_cplx.dtype, np.uint8)
        self.assertEqual(int(img_cplx.min()), 0)
        self.assertEqual(int(img_cplx.max()), 255)

        # Asymmetric mask on uint16 excludes the outlier from BOTH images' stretches
        row = np.array([1, 2, 3, 100], dtype=np.uint16)
        u16_pair = np.broadcast_to(row, (3, 4, 4)).copy()
        p_u16_m = self._write_raster("u16_asym_m.tif", u16_pair, nodata=100)
        p_u16_c = self._write_raster("u16_asym_c.tif", u16_pair)
        a1, a2, _, _, _ = self.cs._read_and_align_images(p_u16_m, p_u16_c)
        self.assertTrue(np.array_equal(a1, a2))
        self.assertEqual(a1[0, :, 0].tolist(), [0, 128, 255, 0])

        # Complementary masks before downsampling produce identical zero outputs
        alt = np.tile(np.array([10, 200], dtype=np.uint8), (3, 8, 4))
        p_comp1 = self._write_raster("comp1.tif", alt, nodata=200)
        p_comp2 = self._write_raster("comp2.tif", alt, nodata=10)
        c1, c2, _, _, _ = self.cd._read_and_align_images(
            p_comp1, p_comp2, target_size=4
        )
        self.assertTrue(np.all(c1 == 0))
        self.assertTrue(np.all(c2 == 0))

        # Differing band counts (1-band masked vs 3-band) combine without IndexError
        p_1b = self._write_raster(
            "oneband.tif", np.full((1, 8, 8), 50, dtype=np.uint8), nodata=50
        )
        p_3b = self._write_raster(
            "threeband.tif", np.full((3, 8, 8), 80, dtype=np.uint8)
        )
        b1, b2, _, _, _ = self.cs._read_and_align_images(p_1b, p_3b)
        self.assertEqual(b1.shape, (8, 8, 1))
        self.assertEqual(b2.shape, (8, 8, 3))
        self.assertTrue(np.all(b1 == 0))
        self.assertTrue(np.all(b2 == 0))

        # Mixed-resolution upsampled mask preserves full invalid pixel footprint
        from rasterio.transform import Affine

        fine = np.full((3, 16, 16), 20, dtype=np.uint16)
        fine[:, 0, 0] = 10
        fine[:, 4:8, 4:8] = 1000  # falls inside coarse (1, 1) masked pixel
        coarse = np.full((3, 4, 4), 20, dtype=np.uint16)
        coarse[:, 1, 1] = 9999
        p_fine = self._write_raster(
            "fine16.tif", fine, transform=Affine(1.0, 0.0, 0.0, 0.0, -1.0, 16.0)
        )
        p_coarse = self._write_raster(
            "coarse4.tif",
            coarse,
            transform=Affine(4.0, 0.0, 0.0, 0.0, -4.0, 16.0),
            nodata=9999,
        )
        f_img, c_img, _, _, _ = self.cs._read_and_align_images(p_fine, p_coarse)
        # Outlier 1000 inside coarse masked footprint must be excluded from fine stretch
        # and the full 4x4 upsampled NoData footprint must stay zero in both outputs
        self.assertTrue(np.all(f_img[4:8, 4:8, :] == 0))
        self.assertTrue(np.all(c_img[4:8, 4:8, :] == 0))
        self.assertEqual(int(f_img[0, 1, 0]), 255)

        # Mixed-resolution mask combination is order-independent and preserves isolated valid pixels
        r_fine = np.tile(
            np.array([10, 10, 20, 20, 30, 30, 0, 1000], dtype=np.uint16), (3, 8, 1)
        )
        r_coarse = np.tile(np.array([10, 20, 0, 30], dtype=np.uint16), (3, 4, 1))
        p_rf = self._write_raster(
            "ord_fine.tif",
            r_fine,
            transform=Affine(1.0, 0.0, 0.0, 0.0, -1.0, 8.0),
            nodata=0,
        )
        p_rc = self._write_raster(
            "ord_coarse.tif",
            r_coarse,
            transform=Affine(2.0, 0.0, 0.0, 0.0, -2.0, 8.0),
            nodata=0,
        )
        ab1, ab2, _, _, _ = self.cd._read_and_align_images(p_rf, p_rc, target_size=8)
        ba1, ba2, _, _, _ = self.cd._read_and_align_images(p_rc, p_rf, target_size=8)
        self.assertTrue(np.array_equal(ab1, ba2))
        self.assertTrue(np.array_equal(ab2, ba1))

        iso4 = np.zeros((3, 4, 4), dtype=np.uint8)
        iso4[:, 1, 1] = 100
        full5 = np.full((3, 5, 5), 100, dtype=np.uint8)
        full5[:, 4, 4] = 0  # unrelated corner NoData must not erode valid (1, 1)
        p_iso4 = self._write_raster(
            "iso4.tif",
            iso4,
            transform=Affine(5.0, 0.0, 0.0, 0.0, -5.0, 20.0),
            nodata=0,
        )
        p_full5 = self._write_raster(
            "full5.tif",
            full5,
            transform=Affine(4.0, 0.0, 0.0, 0.0, -4.0, 20.0),
            nodata=0,
        )
        i1, i2, _, _, _ = self.cs._read_and_align_images(p_iso4, p_full5)
        self.assertEqual(int(i1[1, 1, 0]), 100)
        self.assertEqual(int(i2[1, 1, 0]), 100)

        # Fine-only mask whose coarse block is rejected also excludes the fine outlier
        fine_only = np.full((3, 16, 16), 20, dtype=np.uint16)
        fine_only[:, 0, 0] = 10
        fine_only[:, 4:8, 4:8] = 0
        # 1/16 valid in coarse block -> rejected on coarse grid
        fine_only[:, 4, 4] = 1000
        coarse_clean = np.full((3, 4, 4), 20, dtype=np.uint16)
        coarse_clean[:, 0, 0] = 10
        p_fo = self._write_raster(
            "fine_only.tif",
            fine_only,
            transform=Affine(1.0, 0.0, 0.0, 0.0, -1.0, 16.0),
            nodata=0,
        )
        p_cc = self._write_raster(
            "coarse_clean.tif",
            coarse_clean,
            transform=Affine(4.0, 0.0, 0.0, 0.0, -4.0, 16.0),
        )
        fo_img, cc_img, _, _, _ = self.cs._read_and_align_images(p_fo, p_cc)
        self.assertEqual(int(fo_img[0, 6, 0]), 255)
        self.assertEqual(int(cc_img[0, 6, 0]), 255)

        # Exact footprint coverage rejects a fully masked 30x30 block on 120x120 -> 4x4
        f120 = np.full((3, 120, 120), 20, dtype=np.uint16)
        f120[:, 0, 0] = 10
        f120[:, 30:60, 30:60] = 0
        c4 = np.full((3, 4, 4), 20, dtype=np.uint16)
        c4[:, 0, 0] = 10
        c4[:, 1, 1] = 1000
        p_f120 = self._write_raster(
            "f120.tif",
            f120,
            transform=Affine(1.0, 0.0, 0.0, 0.0, -1.0, 120.0),
            nodata=0,
        )
        p_c4 = self._write_raster(
            "c4.tif",
            c4,
            transform=Affine(30.0, 0.0, 0.0, 0.0, -30.0, 120.0),
        )
        out_f120, out_c4, _, _, _ = self.cs._read_and_align_images(p_f120, p_c4)
        self.assertEqual(int(out_f120[0, 45, 0]), 255)
        self.assertEqual(int(out_c4[0, 45, 0]), 255)
        self.assertTrue(np.all(out_c4[30:60, 30:60, :] == 0))

        # Mixed-axis (16x4 vs 4x16) excludes unsupported isolated row from both stretches
        thin1 = np.zeros((3, 16, 4), dtype=np.uint16)
        thin1[:, 4, :] = 1000
        thin1[:, 8:12, :] = 10
        thin1[:, 12:16, :] = 20
        thin2 = np.full((3, 4, 16), 20, dtype=np.uint16)
        thin2[:, 2, :] = 10
        p_t1 = self._write_raster(
            "thin1.tif",
            thin1,
            transform=Affine(4.0, 0.0, 0.0, 0.0, -1.0, 16.0),
            nodata=0,
        )
        p_t2 = self._write_raster(
            "thin2.tif",
            thin2,
            transform=Affine(1.0, 0.0, 0.0, 0.0, -4.0, 16.0),
        )
        t1_out, t2_out, _, _, _ = self.cs._read_and_align_images(p_t1, p_t2)
        self.assertEqual(int(t1_out[15, 2, 0]), 255)
        self.assertGreater(int(t2_out[15, 2, 0]), 150)
        self.assertTrue(np.all(t1_out[4, :, :] == 0))
        self.assertTrue(np.all(t2_out[4, :, :] == 0))

        # Complementary masks inside one downsampled 2x2 block stay zeroed
        m_a = np.full((3, 4, 4), 100, dtype=np.uint8)
        m_a[:, :2, 0] = 0
        m_b = np.full((3, 4, 4), 100, dtype=np.uint8)
        m_b[:, :2, 1] = 0
        p_ma = self._write_raster("comp_blk_a.tif", m_a, nodata=0)
        p_mb = self._write_raster("comp_blk_b.tif", m_b, nodata=0)
        qa, qb, _, _, _ = self.cd._read_and_align_images(p_ma, p_mb, target_size=2)
        self.assertTrue(np.all(qa[0, 0] == 0))
        self.assertTrue(np.all(qb[0, 0] == 0))

        # Unsupported coarse pixel at non-integer ratio (5x5 vs 6x6) excluded from stretch
        g5 = np.zeros((3, 5, 5), dtype=np.uint16)
        g5[:, 1, 1] = 1000
        g5[:, 4, :2] = 10
        g5[:, 4, 2:] = 20
        g6 = np.full((3, 6, 6), 20, dtype=np.uint16)
        g6[:, 1, 1] = 0
        g6[:, 5, :2] = 10
        p_g5 = self._write_raster(
            "g5.tif",
            g5,
            transform=Affine(6.0, 0.0, 0.0, 0.0, -6.0, 30.0),
            nodata=0,
        )
        p_g6 = self._write_raster(
            "g6.tif",
            g6,
            transform=Affine(5.0, 0.0, 0.0, 0.0, -5.0, 30.0),
            nodata=0,
        )
        o5, o6, _, _, _ = self.cs._read_and_align_images(p_g5, p_g6)
        self.assertEqual(int(o5[4, 4, 0]), 255)
        self.assertEqual(int(o6[4, 4, 0]), 255)

        # Mixed-resolution complementary masks downsampled to 2x2 stay zeroed
        mix4 = np.full((3, 4, 4), 120, dtype=np.uint8)
        mix4[:, :, 0] = 0
        mix8 = np.full((3, 8, 8), 120, dtype=np.uint8)
        mix8[:, :, 2:4] = 0
        p_m4 = self._write_raster(
            "mix4.tif",
            mix4,
            transform=Affine(2.0, 0.0, 0.0, 0.0, -2.0, 8.0),
            nodata=0,
        )
        p_m8 = self._write_raster(
            "mix8.tif",
            mix8,
            transform=Affine(1.0, 0.0, 0.0, 0.0, -1.0, 8.0),
            nodata=0,
        )
        m4_out, m8_out, _, _, _ = self.cd._read_and_align_images(
            p_m4, p_m8, target_size=2
        )
        self.assertTrue(np.all(m4_out[:, 0, :] == 0))
        self.assertTrue(np.all(m8_out[:, 0, :] == 0))

        # RGBA with nodata=255 still honors alpha transparency (not inverted by nodata)
        import rasterio
        from rasterio.enums import ColorInterp

        rgba = np.full((4, 8, 8), 200, dtype=np.uint8)
        rgba[3, :, :] = 255
        rgba[3, 0, 0] = 0
        p_rgba = os.path.join(self._tmpdir.name, "rgba_nd255.tif")
        with rasterio.open(
            p_rgba,
            "w",
            driver="GTiff",
            height=8,
            width=8,
            count=4,
            dtype="uint8",
            crs="EPSG:32618",
            transform=Affine(1.0, 0.0, 500000.0, 0.0, -1.0, 4500000.0),
            nodata=255,
        ) as dst:
            dst.write(rgba)
            dst.colorinterp = [
                ColorInterp.red,
                ColorInterp.green,
                ColorInterp.blue,
                ColorInterp.alpha,
            ]
        rgba_out, _, _, _ = self.cs._read_geotiff(p_rgba)
        self.assertTrue(np.all(rgba_out[0, 0] == 0))
        self.assertTrue(np.all(rgba_out[1:, :, :] == 200))

        # Mixed-resolution downsampling uses joint coverage (not pixels under coarse NoData)
        f8 = np.tile(np.array([100, 0, 100, 100], dtype=np.uint8), (3, 8, 2))
        c4_half = np.tile(np.array([100, 0], dtype=np.uint8), (3, 4, 2))
        p_f8 = self._write_raster(
            "f8_joint.tif",
            f8,
            transform=Affine(1.0, 0.0, 0.0, 0.0, -1.0, 8.0),
            nodata=0,
        )
        p_c4h = self._write_raster(
            "c4_joint.tif",
            c4_half,
            transform=Affine(2.0, 0.0, 0.0, 0.0, -2.0, 8.0),
            nodata=0,
        )
        j1, j2, _, _, _ = self.cd._read_and_align_images(p_f8, p_c4h, target_size=2)
        self.assertTrue(np.all(j1 == 0))
        self.assertTrue(np.all(j2 == 0))

        # ChangeDetection at target_size=4 also preserves isolated coarse valid pixel
        cd_i1, cd_i2, _, _, _ = self.cd._read_and_align_images(
            p_iso4, p_full5, target_size=4
        )
        self.assertEqual(int(cd_i1[1, 1, 0]), 100)
        self.assertEqual(int(cd_i2[1, 1, 0]), 100)

        # RGBA float raster with opaque RGB NoData (-9999) excludes -9999 from stretch
        rgba_f = np.full((4, 8, 8), 20.0, dtype=np.float32)
        rgba_f[:3, 0, 0] = 10.0
        rgba_f[:3, 0, 1] = -9999.0
        rgba_f[3, :, :] = 1.0
        rgba_f[3, 0, 2] = 0.0
        p_rgbaf = os.path.join(self._tmpdir.name, "rgba_float_nd.tif")
        with rasterio.open(
            p_rgbaf,
            "w",
            driver="GTiff",
            height=8,
            width=8,
            count=4,
            dtype="float32",
            crs="EPSG:32618",
            transform=Affine(1.0, 0.0, 500000.0, 0.0, -1.0, 4500000.0),
            nodata=-9999.0,
        ) as dst:
            dst.write(rgba_f)
            dst.colorinterp = [
                ColorInterp.red,
                ColorInterp.green,
                ColorInterp.blue,
                ColorInterp.alpha,
            ]
        rgbaf_out, _, _, _ = self.cs._read_geotiff(p_rgbaf)
        self.assertTrue(np.all(rgbaf_out[0, 0] == 0))
        self.assertTrue(np.all(rgbaf_out[0, 1] == 0))
        self.assertTrue(np.all(rgbaf_out[0, 2] == 0))
        self.assertEqual(int(rgbaf_out[1, 1, 0]), 255)

        # Mixed-axis orthogonal 50% masks (8x4 rows vs 4x8 cols) have 25% joint coverage -> 0
        mx_r = np.zeros((3, 8, 4), dtype=np.uint8)
        mx_r[:, ::2, :] = 100
        mx_c = np.zeros((3, 4, 8), dtype=np.uint8)
        mx_c[:, :, ::2] = 100
        p_mxr = self._write_raster(
            "mx_r.tif",
            mx_r,
            transform=Affine(2.0, 0.0, 0.0, 0.0, -1.0, 8.0),
            nodata=0,
        )
        p_mxc = self._write_raster(
            "mx_c.tif",
            mx_c,
            transform=Affine(1.0, 0.0, 0.0, 0.0, -2.0, 8.0),
            nodata=0,
        )
        mr_out, mc_out, _, _, _ = self.cd._read_and_align_images(
            p_mxr, p_mxc, target_size=4
        )
        self.assertTrue(np.all(mr_out == 0))
        self.assertTrue(np.all(mc_out == 0))

        # Grayscale + alpha with nodata=255 must not treat opaque alpha=255 as NoData
        ga = np.zeros((2, 4, 4), dtype=np.uint8)
        ga[0] = 60
        ga[1] = 255
        ga[1, 0, 0] = 0
        p_ga = os.path.join(self._tmpdir.name, "gray_alpha.tif")
        with rasterio.open(
            p_ga,
            "w",
            driver="GTiff",
            height=4,
            width=4,
            count=2,
            dtype="uint8",
            crs="EPSG:32618",
            transform=Affine(1.0, 0.0, 500000.0, 0.0, -1.0, 4500000.0),
            nodata=255,
            alpha="yes",
        ) as dst:
            dst.write(ga)
        ga_out, _, _, _ = self.cs._read_geotiff(p_ga)
        self.assertEqual(int(ga_out[0, 0, 0]), 0)
        self.assertEqual(int(ga_out[1, 1, 0]), 60)

        # Intermediate target resolution (3 between 2 and 6) rejects unsupported middle col
        mid2 = np.tile(np.array([0, 100], dtype=np.uint8), (3, 2, 1))
        mid6 = np.tile(np.array([120, 0, 120, 0, 120, 120], dtype=np.uint8), (3, 6, 1))
        p_mid2 = self._write_raster(
            "mid2.tif",
            mid2,
            transform=Affine(3.0, 0.0, 0.0, 0.0, -3.0, 6.0),
            nodata=0,
        )
        p_mid6 = self._write_raster(
            "mid6.tif",
            mid6,
            transform=Affine(1.0, 0.0, 0.0, 0.0, -1.0, 6.0),
            nodata=0,
        )
        m2_out, m6_out, _, _, _ = self.cd._read_and_align_images(
            p_mid2, p_mid6, target_size=3
        )
        self.assertTrue(np.all(m2_out[:, 1, :] == 0))
        self.assertTrue(np.all(m6_out[:, 1, :] == 0))

        # Extreme float64 ranges (tiny ~1e-310 and huge ±1e308) preserve contrast cleanly
        import warnings

        tiny = np.tile(np.array([0.0, 1e-310, 2e-310], dtype=np.float64), (3, 4, 2))
        huge = np.tile(np.array([-1e308, 0.0, 1e308], dtype=np.float64), (3, 4, 2))
        p_tiny = self._write_raster("tiny_f64.tif", tiny)
        p_huge = self._write_raster("huge_f64.tif", huge)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", RuntimeWarning)
            t_img, _, _, _ = self.cs._read_geotiff(p_tiny)
            h_img, _, _, _ = self.cs._read_geotiff(p_huge)
        self.assertEqual(caught, [])
        self.assertEqual(t_img[0, :3, 0].tolist(), [0, 128, 255])
        self.assertEqual(h_img[0, :3, 0].tolist(), [0, 128, 255])


# ---------------------------------------------------------------------------
# detect_changes
# ---------------------------------------------------------------------------


class TestDetectChanges(unittest.TestCase):
    @patch("geoai.change_detection.download_checkpoint")
    @patch("geoai.change_detection.AnyChange")
    def setUp(self, mock_anychange, mock_download):
        self.mock_model = MagicMock()
        mock_anychange.return_value = self.mock_model
        mock_download.return_value = "/fake/ckpt.pth"

        from geoai.change_detection import ChangeDetection

        self.detector = ChangeDetection()

    def test_detect_changes_returns_tuple(self):
        """With return_results=True, should return (masks, img1, img2)."""
        with tempfile.TemporaryDirectory() as td:
            path1 = os.path.join(td, "img1.tif")
            path2 = os.path.join(td, "img2.tif")
            _create_test_geotiff(path1)
            _create_test_geotiff(path2)

            mock_masks = MagicMock()
            self.mock_model.forward.return_value = (mock_masks, None, None)

            result = self.detector.detect_changes(path1, path2, return_results=True)
            self.assertIsNotNone(result)
            self.assertEqual(len(result), 3)

    def test_detect_changes_returns_none(self):
        """With return_results=False and no detail, should return None."""
        with tempfile.TemporaryDirectory() as td:
            path1 = os.path.join(td, "img1.tif")
            path2 = os.path.join(td, "img2.tif")
            _create_test_geotiff(path1)
            _create_test_geotiff(path2)

            mock_masks = MagicMock()
            self.mock_model.forward.return_value = (mock_masks, None, None)

            result = self.detector.detect_changes(
                path1, path2, return_results=False, return_detailed_results=False
            )
            self.assertIsNone(result)

    def test_detect_changes_export_probability_requires_path(self):
        """export_probability=True without path should raise ValueError."""
        with tempfile.TemporaryDirectory() as td:
            path1 = os.path.join(td, "img1.tif")
            path2 = os.path.join(td, "img2.tif")
            _create_test_geotiff(path1)
            _create_test_geotiff(path2)

            mock_masks = MagicMock()
            self.mock_model.forward.return_value = (mock_masks, None, None)

            with self.assertRaises(ValueError):
                self.detector.detect_changes(path1, path2, export_probability=True)

    def test_detect_changes_export_instances_requires_path(self):
        """export_instance_masks=True without path should raise ValueError."""
        with tempfile.TemporaryDirectory() as td:
            path1 = os.path.join(td, "img1.tif")
            path2 = os.path.join(td, "img2.tif")
            _create_test_geotiff(path1)
            _create_test_geotiff(path2)

            mock_masks = MagicMock()
            self.mock_model.forward.return_value = (mock_masks, None, None)

            with self.assertRaises(ValueError):
                self.detector.detect_changes(path1, path2, export_instance_masks=True)


# ---------------------------------------------------------------------------
# Comprehensive report edge cases
# ---------------------------------------------------------------------------


class TestComprehensiveReport(unittest.TestCase):
    @patch("geoai.change_detection.download_checkpoint")
    @patch("geoai.change_detection.AnyChange")
    def setUp(self, mock_anychange, mock_download):
        mock_model = MagicMock()
        mock_anychange.return_value = mock_model
        mock_download.return_value = "/fake/ckpt.pth"

        from geoai.change_detection import ChangeDetection

        self.detector = ChangeDetection()

    def test_report_with_empty_results(self):
        """Should handle None/empty results gracefully."""
        # Should not raise
        self.detector.create_comprehensive_report(None)
        self.detector.create_comprehensive_report({})
        self.detector.create_comprehensive_report({"other_key": 42})


# ---------------------------------------------------------------------------
# Change confidence normalization (issue #840)
# ---------------------------------------------------------------------------


class TestNormalizeChangeConfidence(unittest.TestCase):
    """Raw change confidence is a negative cosine similarity in [-1, 1]."""

    def test_threshold_maps_to_half(self):
        import math

        from geoai.change_detection import _normalize_change_confidence

        for threshold in [60.0, 145.0, 155.0]:
            threshold_cos = math.cos(math.radians(threshold))
            self.assertAlmostEqual(
                _normalize_change_confidence(threshold_cos, threshold), 0.5
            )

    def test_endpoints(self):
        from geoai.change_detection import _normalize_change_confidence

        self.assertAlmostEqual(_normalize_change_confidence(-1.0, 145.0), 0.0)
        self.assertAlmostEqual(_normalize_change_confidence(1.0, 145.0), 1.0)

    def test_monotonic_over_full_range(self):
        from geoai.change_detection import _normalize_change_confidence

        values = [
            _normalize_change_confidence(c, 145.0) for c in np.linspace(-1, 1, 41)
        ]
        self.assertTrue(all(a < b for a, b in zip(values, values[1:])))
        self.assertTrue(all(0.0 <= v <= 1.0 for v in values))

    def test_kept_masks_score_above_half(self):
        """Masks surviving torchange's filter (conf > cos(threshold)) map above 0.5."""
        from geoai.change_detection import _normalize_change_confidence

        # cos(145 degrees) is about -0.819; kept masks exceed it
        for conf in [-0.8, -0.5, 0.0, 0.5, 0.9]:
            self.assertGreater(_normalize_change_confidence(conf, 145.0), 0.5)

    def test_out_of_range_input_clamped(self):
        from geoai.change_detection import _normalize_change_confidence

        self.assertAlmostEqual(_normalize_change_confidence(-2.0, 145.0), 0.0)
        self.assertAlmostEqual(_normalize_change_confidence(2.0, 145.0), 1.0)

    def test_degenerate_threshold_angles(self):
        """Threshold angles at 0/180 degrees must not divide by zero."""
        from geoai.change_detection import _normalize_change_confidence

        for threshold in [0.0, 180.0]:
            for conf in [-1.0, 0.0, 1.0]:
                value = _normalize_change_confidence(conf, threshold)
                self.assertTrue(0.0 <= value <= 1.0)


class TestGetChangeConfidenceThreshold(unittest.TestCase):
    @patch("geoai.change_detection.download_checkpoint")
    @patch("geoai.change_detection.AnyChange")
    def test_reads_threshold_from_model(self, mock_anychange, mock_download):
        mock_model = MagicMock()
        mock_anychange.return_value = mock_model
        mock_download.return_value = "/fake/ckpt.pth"

        from geoai.change_detection import ChangeDetection

        detector = ChangeDetection()
        detector.model.change_confidence_threshold = 155
        self.assertEqual(detector._get_change_confidence_threshold(), 155.0)

    @patch("geoai.change_detection.download_checkpoint")
    @patch("geoai.change_detection.AnyChange")
    def test_falls_back_to_default(self, mock_anychange, mock_download):
        mock_model = MagicMock(spec=[])  # no change_confidence_threshold attribute
        mock_anychange.return_value = mock_model
        mock_download.return_value = "/fake/ckpt.pth"

        from geoai.change_detection import ChangeDetection

        detector = ChangeDetection.__new__(ChangeDetection)
        detector.model = mock_model
        self.assertEqual(detector._get_change_confidence_threshold(), 145.0)


class TestChangeStarSmallImages(unittest.TestCase):
    """ChangeStar must pad images that fit in one tile to a valid square."""

    def _detector(self, num_classes=1):
        from geoai.change_detection import ChangeStarDetection

        detector = ChangeStarDetection.__new__(ChangeStarDetection)
        detector.tile_shapes = []

        def fake_predict_tile(img1, img2):
            h, w = img1.shape[:2]
            detector.tile_shapes.append((h, w))
            if h != w or h % 32 != 0:
                raise AssertionError(f"invalid ChangeStar input {h}x{w}")
            sem_shape = (h, w) if num_classes == 1 else (num_classes, h, w)
            return {
                "change_map": np.ones((h, w), dtype=np.uint8),
                "change_prob": np.full((h, w), 0.9, dtype=np.float32),
                "t1_semantic": np.ones((h, w), dtype=np.uint8),
                "t2_semantic": np.ones((h, w), dtype=np.uint8),
                "t1_semantic_prob": np.full(sem_shape, 0.9, dtype=np.float32),
                "t2_semantic_prob": np.full(sem_shape, 0.9, dtype=np.float32),
                "num_semantic_classes": num_classes,
            }

        detector._predict_tile = fake_predict_tile
        return detector

    def test_non_square_image_is_padded_and_cropped(self):
        detector = self._detector()
        img = np.random.randint(0, 256, (50, 70, 3), dtype=np.uint8)

        result = detector._predict_single_tile(img, img.copy())

        self.assertEqual(detector.tile_shapes, [(96, 96)])
        for key in ("change_map", "change_prob", "t1_semantic_prob"):
            self.assertEqual(result[key].shape, (50, 70))

    def test_multiclass_outputs_are_cropped(self):
        detector = self._detector(num_classes=3)
        img = np.random.randint(0, 256, (40, 33, 3), dtype=np.uint8)

        result = detector._predict_single_tile(img, img.copy())

        self.assertEqual(detector.tile_shapes, [(64, 64)])
        self.assertEqual(result["t1_semantic_prob"].shape, (3, 40, 33))
        self.assertEqual(result["num_semantic_classes"], 3)

    def test_valid_square_image_is_not_padded(self):
        detector = self._detector()
        img = np.random.randint(0, 256, (64, 64, 3), dtype=np.uint8)

        detector._predict_single_tile(img, img.copy())

        self.assertEqual(detector.tile_shapes, [(64, 64)])

    def test_predict_writes_small_non_square_image(self):
        import rasterio

        detector = self._detector()
        with tempfile.TemporaryDirectory() as tmpdir:
            path1 = os.path.join(tmpdir, "t1.tif")
            path2 = os.path.join(tmpdir, "t2.tif")
            output = os.path.join(tmpdir, "change.tif")
            _create_test_geotiff(path1, width=70, height=50)
            _create_test_geotiff(path2, width=70, height=50)

            result = detector.predict(path1, path2, output_change=output)

            self.assertEqual(result["change_map"].shape, (50, 70))
            with rasterio.open(output) as src:
                self.assertEqual((src.height, src.width), (50, 70))

    def test_tile_size_must_be_multiple_of_32(self):
        detector = self._detector()
        img = np.zeros((100, 100, 3), dtype=np.uint8)

        with self.assertRaisesRegex(ValueError, "multiple of 32"):
            detector._predict_tiled(img, img, tile_size=48, overlap=8)


class TestTorchJitScriptShim(unittest.TestCase):
    def test_installs_noop_script_when_missing(self):
        import sys
        import types
        from geoai.change_detection import _ensure_torch_jit_script

        fake_jit = types.SimpleNamespace()
        fake_torch = types.ModuleType("torch")
        fake_torch.jit = fake_jit

        with patch.dict(sys.modules, {"torch": fake_torch}):
            _ensure_torch_jit_script()

        self.assertTrue(hasattr(fake_jit, "script"))

        def sample(x):
            return x + 1

        self.assertIs(fake_jit.script(sample), sample)
        self.assertIs(fake_jit.script()(sample), sample)

    def test_preserves_existing_torch_jit_script(self):
        import sys
        import types
        from geoai.change_detection import _ensure_torch_jit_script

        existing = object()
        fake_jit = types.SimpleNamespace(script=existing)
        fake_torch = types.ModuleType("torch")
        fake_torch.jit = fake_jit

        with patch.dict(sys.modules, {"torch": fake_torch}):
            _ensure_torch_jit_script()

        self.assertIs(fake_jit.script, existing)


class TestMissingPixelsInOutputs(unittest.TestCase):
    """Outputs must mark pixels with no data in either input (issue #1206)."""

    def setUp(self):
        from geoai.change_detection import ChangeDetection, ChangeStarDetection

        self._tmpdir = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmpdir.cleanup)
        self.cd = ChangeDetection.__new__(ChangeDetection)
        self.cd.model = MagicMock()

        self.cs = ChangeStarDetection.__new__(ChangeStarDetection)

        def fake_predict_tile(img1, img2):
            """Report change everywhere, including on blanked pixels."""
            ones = np.ones(img1.shape[:2], dtype=np.float32)
            return {
                "change_prob": ones,
                "t1_semantic_prob": ones,
                "t2_semantic_prob": ones,
                "num_semantic_classes": 1,
            }

        self.cs._predict_tile = fake_predict_tile

    def _path(self, name):
        """Return a path in the temporary folder."""
        return os.path.join(self._tmpdir.name, name)

    def _write(self, name, valid, res=1.0, left=0.0, top=100.0):
        """Write a uint8 RGB raster with nodata 0 where *valid* is False."""
        import rasterio
        from rasterio.transform import Affine

        path = self._path(name)
        data = np.random.default_rng(0).integers(50, 200, (3, *valid.shape))
        data = np.where(valid, data, 0).astype(np.uint8)
        with rasterio.open(
            path,
            "w",
            driver="GTiff",
            height=valid.shape[0],
            width=valid.shape[1],
            count=3,
            dtype="uint8",
            crs="EPSG:32618",
            transform=Affine(res, 0.0, left, 0.0, -res, top),
            nodata=0,
        ) as dst:
            dst.write(data)
        return path

    def _detect(self, path1, path2, target_size, rles=None):
        """Run detect_changes with a model reporting change everywhere."""
        if rles is None:
            n = target_size
            rles = [{"size": [n, n], "counts": [0, n * n]}]
        self.cd.model.change_confidence_threshold = 145.0
        self.cd.model.forward.return_value = ({"rles": rles}, None, None)
        out = {
            "change": self._path("change.tif"),
            "prob": self._path("prob.tif"),
            "inst": self._path("inst.tif"),
            "scores": self._path("inst_scores.tif"),
        }
        self.cd.detect_changes(
            path1,
            path2,
            output_path=out["change"],
            target_size=target_size,
            export_probability=True,
            probability_output_path=out["prob"],
            export_instance_masks=True,
            instance_masks_output_path=out["inst"],
        )
        return out

    def _predict(self, path1, path2, **kwargs):
        """Run ChangeStar and return its raster paths."""
        out = {k: self._path(f"cs_{k}.tif") for k in ("change", "t1", "t2")}
        self.cs.predict(
            path1,
            path2,
            output_change=out["change"],
            output_t1_semantic=out["t1"],
            output_t2_semantic=out["t2"],
            **kwargs,
        )
        return out

    def _assert_masked(self, paths, valid):
        """Check that each raster is masked exactly where *valid* is False."""
        import rasterio

        for name, path in paths.items():
            with self.subTest(output=name), rasterio.open(path) as src:
                np.testing.assert_array_equal(src.read_masks(1) > 0, valid)
                band = src.read(1, masked=True)
                np.testing.assert_array_equal(~np.ma.getmaskarray(band), valid)
                # Stored values under the mask are the model result, unchanged.
                self.assertTrue(np.all(band.data > 0))
                self.assertIsNone(src.nodata)
                self.assertEqual(src.compression.name, "lzw")
                self.assertFalse(os.path.exists(path + ".msk"))

    def _split_inputs(self):
        """Write two images whose nodata areas differ, and the joint validity.

        The block edges fall on model pixel edges for a target size of 32.
        """
        valid1 = np.ones((48, 40), dtype=bool)
        valid2 = valid1.copy()
        valid1[:9, :] = False
        valid2[21:30, 5:20] = False
        return (
            self._write("a.tif", valid1),
            self._write("b.tif", valid2),
            valid1 & valid2,
        )

    def test_anychange_outputs_mask_nodata_of_either_input(self):
        p1, p2, valid = self._split_inputs()
        for target_size in (32, 64):
            with self.subTest(target_size=target_size):
                self._assert_masked(self._detect(p1, p2, target_size), valid)

    def test_changestar_outputs_mask_nodata_of_either_input(self):
        p1, p2, valid = self._split_inputs()
        self._assert_masked(self._predict(p1, p2), valid)
        self._assert_masked(self._predict(p1, p2, tile_size=32, overlap=8), valid)

    def test_changestar_polygons_exclude_missing_pixels(self):
        import geopandas as gpd

        p1, p2, valid = self._split_inputs()
        vector = self._path("changes.gpkg")
        self.cs.predict(p1, p2, output_vector=vector)
        self.assertEqual(gpd.read_file(vector).area.sum(), valid.sum())

    def test_fully_valid_inputs_write_no_mask(self):
        import rasterio
        from rasterio.enums import MaskFlags

        full = np.ones((48, 40), dtype=bool)
        p1, p2 = self._write("a.tif", full), self._write("b.tif", full)
        outputs = [*self._detect(p1, p2, 32).values(), *self._predict(p1, p2).values()]
        for path in outputs:
            with rasterio.open(path) as src:
                self.assertEqual(src.mask_flag_enums, ([MaskFlags.all_valid],))
            self.assertFalse(os.path.exists(path + ".msk"))

    def test_mask_follows_ground_position_across_grids(self):
        """Differing resolutions and a fractional overlap keep the mask in place."""
        import rasterio

        valid_fine = np.ones((60, 60), dtype=bool)
        valid_coarse = np.ones((30, 30), dtype=bool)
        valid_coarse[8:16, 10:20] = False
        left, top = 10.6, 90.7
        fine = self._write("fine.tif", valid_fine)
        coarse = self._write("coarse.tif", valid_coarse, res=2.0, left=left, top=top)
        # Ground extent of the nodata block
        x0, x1, y1, y0 = left + 20, left + 40, top - 16, top - 32

        for p1, p2 in ((fine, coarse), (coarse, fine)):
            outputs = {**self._detect(p1, p2, 32), **self._predict(p1, p2)}
            for name, path in outputs.items():
                with (
                    self.subTest(first=os.path.basename(p1), output=name),
                    rasterio.open(path) as src,
                ):
                    self.assertAlmostEqual(src.bounds.left, left, places=6)
                    self.assertAlmostEqual(src.bounds.top, top, places=6)
                    cols, rows = np.meshgrid(
                        np.arange(src.width), np.arange(src.height)
                    )
                    t = src.transform
                    x = t.c + t.a * (cols + 0.5)
                    y = t.f + t.e * (rows + 0.5)
                    # Signed distance inside the block; the edge is one pixel wide
                    depth = np.minimum.reduce([x - x0, x1 - x, y - y0, y1 - y])
                    missing = src.read_masks(1) == 0
                    self.assertTrue(np.all(missing[depth > 1.0]))
                    self.assertFalse(np.any(missing[depth < -1.0]))

    def test_valid_slivers_the_model_never_saw_are_missing(self):
        """Pixels blanked by the resize to the model size were not compared."""
        import rasterio

        valid = np.ones((64, 64), dtype=bool)
        valid[:32] = np.arange(32)[:, np.newaxis] % 4 == 0
        path = self._write("stripes.tif", valid)
        expected = np.ones((64, 64), dtype=bool)
        expected[:32] = False
        for out in self._detect(path, path, 16).values():
            with rasterio.open(out) as src:
                np.testing.assert_array_equal(src.read_masks(1) > 0, expected)

    def test_raster_to_vector_skips_missing_pixels(self):
        from geoai.utils.raster import raster_to_vector

        p1, p2, valid = self._split_inputs()
        gdf = raster_to_vector(self._detect(p1, p2, 32)["inst"], min_area=0)
        self.assertEqual(gdf.area.sum(), valid.sum())

    def test_readers_ignore_missing_pixels(self):
        import matplotlib.pyplot as plt

        self.addCleanup(plt.close, "all")
        self.addCleanup(os.chdir, os.getcwd())
        os.chdir(self._tmpdir.name)  # visualize_results saves to the working folder

        p1, p2, valid = self._split_inputs()
        out = self._detect(p1, p2, 32)
        with patch("geoai.change_detection.plt.show"):
            stats = self.cd.analyze_instances(out["inst"], out["scores"])
            self.cd.visualize_results(p1, p2, out["change"], out["prob"])
        self.assertEqual([s["area"] for s in stats], [valid.sum()])
        self.assertAlmostEqual(float(stats[0]["score"]), 0.5, places=5)
        titles = [ax.get_title() for ax in plt.gcf().axes]
        pixels = valid[12:36, 10:30].sum()
        self.assertIn(f"Probability Distribution\n({pixels:,} pixels)", titles)

    def test_readers_accept_outputs_without_valid_change(self):
        import matplotlib.pyplot as plt

        self.addCleanup(plt.close, "all")
        self.addCleanup(os.chdir, os.getcwd())
        os.chdir(self._tmpdir.name)

        path = self._write("empty.tif", np.zeros((48, 40), dtype=bool))
        out = self._detect(path, path, 32)
        with patch("geoai.change_detection.plt.show"):
            self.assertEqual(self.cd.analyze_instances(out["inst"], out["scores"]), [])
            self.cd.visualize_results(path, path, out["change"], out["prob"])

    def test_embedding_change_mask_marks_invalid_pixels(self):
        import rasterio
        from geoai.change_detection import embedding_change_detection

        t1 = np.ones((3, 16, 16), dtype=np.float32)
        t2 = -t1
        t1[:, :4] = np.nan
        path = self._path("embedding_mask.tif")
        embedding_change_detection(t1, t2, threshold=0.5, mask_output_path=path)
        with rasterio.open(path) as src:
            np.testing.assert_array_equal(src.read_masks(1)[:4], 0)
            np.testing.assert_array_equal(src.read_masks(1)[4:], 255)


class TestEmbeddingChangeParquetOutput(unittest.TestCase):
    """Tests for the output format of embedding_change_detection."""

    def test_parquet_extensions_write_geoparquet(self):
        import geopandas as gpd
        from geoai.change_detection import embedding_change_detection

        t1 = np.ones((3, 16, 16), dtype=np.float32)
        t2 = t1.copy()
        t2[0, 4:12, 4:12] = -5.0

        with tempfile.TemporaryDirectory() as d:
            for name in ("a.parquet", "b.pq", "c.geoparquet", "d.GeoParquet"):
                with self.subTest(name=name):
                    path = os.path.join(d, name)
                    embedding_change_detection(t1, t2, vector_output_path=path)
                    self.assertTrue(os.path.isfile(path))
                    self.assertEqual(len(gpd.read_parquet(path)), 1)


if __name__ == "__main__":
    unittest.main()
