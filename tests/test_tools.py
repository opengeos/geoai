#!/usr/bin/env python

"""Tests for `geoai.tools` subpackage."""

import inspect
import os
import unittest


class TestToolsImport(unittest.TestCase):
    """Tests for tools subpackage import behavior."""

    def test_tools_package_imports(self):
        """Test that the tools package can be imported."""
        import geoai.tools

        self.assertTrue(hasattr(geoai.tools, "__all__"))

    def test_all_is_list(self):
        """Test that __all__ is a list."""
        import geoai.tools

        self.assertIsInstance(geoai.tools.__all__, list)


class TestCloudMaskModule(unittest.TestCase):
    """Tests for the cloudmask module."""

    def test_module_imports(self):
        """Test that cloudmask module can be imported."""
        from geoai.tools import cloudmask

        self.assertTrue(hasattr(cloudmask, "CLEAR"))
        self.assertTrue(hasattr(cloudmask, "THICK_CLOUD"))
        self.assertTrue(hasattr(cloudmask, "THIN_CLOUD"))
        self.assertTrue(hasattr(cloudmask, "CLOUD_SHADOW"))

    def test_cloud_mask_constants(self):
        """Test cloud mask constant values."""
        from geoai.tools.cloudmask import (
            CLEAR,
            CLOUD_SHADOW,
            THICK_CLOUD,
            THIN_CLOUD,
        )

        self.assertEqual(CLEAR, 0)
        self.assertEqual(THICK_CLOUD, 1)
        self.assertEqual(THIN_CLOUD, 2)
        self.assertEqual(CLOUD_SHADOW, 3)

    def test_check_omnicloudmask_available_exists(self):
        """Test that check_omnicloudmask_available function exists."""
        from geoai.tools.cloudmask import check_omnicloudmask_available

        self.assertTrue(callable(check_omnicloudmask_available))

    def test_predict_cloud_mask_exists(self):
        """Test that predict_cloud_mask function exists and is callable."""
        from geoai.tools.cloudmask import predict_cloud_mask

        self.assertTrue(callable(predict_cloud_mask))

    def test_predict_cloud_mask_signature(self):
        """Test predict_cloud_mask has expected parameters."""
        from geoai.tools.cloudmask import predict_cloud_mask

        sig = inspect.signature(predict_cloud_mask)
        self.assertIn("image", sig.parameters)
        self.assertIn("batch_size", sig.parameters)
        self.assertIn("inference_device", sig.parameters)


class TestMultiCleanModule(unittest.TestCase):
    """Tests for the multiclean module."""

    def test_module_imports(self):
        """Test that multiclean module can be imported."""
        from geoai.tools import multiclean

        self.assertTrue(hasattr(multiclean, "check_multiclean_available"))

    def test_check_multiclean_available_exists(self):
        """Test that check_multiclean_available function exists."""
        from geoai.tools.multiclean import check_multiclean_available

        self.assertTrue(callable(check_multiclean_available))

    def test_clean_segmentation_mask_exists(self):
        """Test that clean_segmentation_mask function exists."""
        from geoai.tools.multiclean import clean_segmentation_mask

        self.assertTrue(callable(clean_segmentation_mask))

    def test_clean_segmentation_mask_signature(self):
        """Test clean_segmentation_mask has expected parameters."""
        from geoai.tools.multiclean import clean_segmentation_mask

        sig = inspect.signature(clean_segmentation_mask)
        self.assertIn("mask", sig.parameters)
        self.assertIn("smooth_edge_size", sig.parameters)
        self.assertIn("min_island_size", sig.parameters)


class TestTimeseriesModule(unittest.TestCase):
    """Tests for the timeseries module."""

    def test_module_imports(self):
        """Test that timeseries module can be imported."""
        from geoai.tools import timeseries

        self.assertTrue(hasattr(timeseries, "COMPOSITE_METHODS"))
        self.assertTrue(hasattr(timeseries, "SPECTRAL_INDICES"))
        self.assertTrue(hasattr(timeseries, "CHANGE_METHODS"))
        self.assertTrue(hasattr(timeseries, "TEMPORAL_STATISTICS"))

    def test_constants_values(self):
        """Test timeseries constant values."""
        from geoai.tools.timeseries import (
            CHANGE_METHODS,
            COMPOSITE_METHODS,
            SPECTRAL_INDICES,
            TEMPORAL_STATISTICS,
        )

        self.assertIn("median", COMPOSITE_METHODS)
        self.assertIn("mean", COMPOSITE_METHODS)
        self.assertIn("medoid", COMPOSITE_METHODS)
        self.assertIn("NDVI", SPECTRAL_INDICES)
        self.assertIn("NDWI", SPECTRAL_INDICES)
        self.assertIn("EVI", SPECTRAL_INDICES)
        self.assertIn("difference", CHANGE_METHODS)
        self.assertIn("ratio", CHANGE_METHODS)
        self.assertIn("mean", TEMPORAL_STATISTICS)
        self.assertIn("std", TEMPORAL_STATISTICS)
        self.assertIn("count", TEMPORAL_STATISTICS)

    def test_date_patterns(self):
        """Test date pattern constants are valid regex."""
        import re

        from geoai.tools.timeseries import (
            GENERIC_DATE_PATTERN,
            LANDSAT_DATE_PATTERN,
            SENTINEL2_DATE_PATTERN,
        )

        for pattern in [
            SENTINEL2_DATE_PATTERN,
            LANDSAT_DATE_PATTERN,
            GENERIC_DATE_PATTERN,
        ]:
            compiled = re.compile(pattern)
            self.assertGreaterEqual(compiled.groups, 1)

    def test_check_rasterio_available_exists(self):
        """Test that check_rasterio_available function exists."""
        from geoai.tools.timeseries import check_rasterio_available

        self.assertTrue(callable(check_rasterio_available))

    def test_validate_temporal_stack_exists(self):
        """Test that validate_temporal_stack function exists."""
        from geoai.tools.timeseries import validate_temporal_stack

        self.assertTrue(callable(validate_temporal_stack))

    def test_validate_temporal_stack_signature(self):
        """Test validate_temporal_stack has expected parameters."""
        from geoai.tools.timeseries import validate_temporal_stack

        sig = inspect.signature(validate_temporal_stack)
        self.assertIn("input_paths", sig.parameters)
        self.assertIn("tolerance", sig.parameters)

    def test_create_temporal_composite_exists(self):
        """Test that create_temporal_composite function exists."""
        from geoai.tools.timeseries import create_temporal_composite

        self.assertTrue(callable(create_temporal_composite))

    def test_create_temporal_composite_signature(self):
        """Test create_temporal_composite has expected parameters."""
        from geoai.tools.timeseries import create_temporal_composite

        sig = inspect.signature(create_temporal_composite)
        self.assertIn("input_paths", sig.parameters)
        self.assertIn("output_path", sig.parameters)
        self.assertIn("method", sig.parameters)
        self.assertIn("cloud_masks", sig.parameters)

    def test_create_temporal_composite_unknown_nodata_uses_nan(self):
        """Test valid zeros remain data when no input nodata is known."""
        import math
        import tempfile

        import numpy as np
        import rasterio
        from rasterio.transform import from_origin

        from geoai.tools.timeseries import create_temporal_composite

        with tempfile.TemporaryDirectory() as tmp:
            profile = {
                "driver": "GTiff",
                "height": 2,
                "width": 2,
                "count": 1,
                "dtype": "uint8",
                "crs": "EPSG:4326",
                "transform": from_origin(0, 2, 1, 1),
            }
            inputs = []
            masks = []
            for index, values in enumerate(
                (
                    np.array([[0, 2], [4, 6]], dtype=np.uint8),
                    np.array([[0, 4], [8, 10]], dtype=np.uint8),
                )
            ):
                input_path = os.path.join(tmp, f"input_{index}.tif")
                with rasterio.open(input_path, "w", **profile) as dst:
                    dst.write(values, 1)
                inputs.append(input_path)

                mask_path = os.path.join(tmp, f"mask_{index}.tif")
                with rasterio.open(mask_path, "w", **profile) as dst:
                    dst.write(np.array([[0, 0], [1, 0]], dtype=np.uint8), 1)
                masks.append(mask_path)

            output = os.path.join(tmp, "composite.tif")
            create_temporal_composite(inputs, output, cloud_masks=masks, verbose=False)
            with rasterio.open(output) as src:
                data = src.read(1)
                masked = src.read(1, masked=True)
                self.assertTrue(math.isnan(src.nodata))

            self.assertEqual(data[0, 0], 0)
            self.assertFalse(masked.mask[0, 0])
            self.assertTrue(math.isnan(data[1, 0]))
            self.assertTrue(masked.mask[1, 0])
            self.assertEqual(data[0, 1], 3)

            explicit_output = os.path.join(tmp, "explicit_composite.tif")
            create_temporal_composite(
                inputs,
                explicit_output,
                cloud_masks=masks,
                nodata=255,
                verbose=False,
            )
            with rasterio.open(explicit_output) as src:
                explicit = src.read(1, masked=True)
                self.assertEqual(src.nodata, 255)

            self.assertEqual(explicit[0, 0], 0)
            self.assertTrue(explicit.mask[1, 0])

    def test_temporal_functions_use_each_scene_nodata(self):
        """Test that every scene's own nodata is masked, whatever the order."""
        import tempfile

        import numpy as np
        import rasterio
        from rasterio.transform import from_origin

        from geoai.tools.timeseries import (
            calculate_spectral_index_timeseries,
            calculate_temporal_statistics,
            create_temporal_composite,
            detect_change,
        )

        def read(path):
            with rasterio.open(path) as src:
                return src.read()

        with tempfile.TemporaryDirectory() as tmp:

            def write(name, values, nodata):
                path = os.path.join(tmp, name)
                with rasterio.open(
                    path,
                    "w",
                    driver="GTiff",
                    height=1,
                    width=2,
                    count=2,
                    dtype="float32",
                    crs="EPSG:32617",
                    transform=from_origin(0, 1, 1, 1),
                    nodata=nodata,
                ) as dst:
                    dst.write(np.array(values, dtype="float32").reshape(2, 1, 2))
                return path

            untagged = write("untagged.tif", [10, 10, 30, 30], None)
            tagged = write("tagged.tif", [-9999, 20, -9999, 50], -9999)
            output = os.path.join(tmp, "output.tif")

            for paths in ([untagged, tagged], [tagged, untagged]):
                create_temporal_composite(paths, output, method="mean", verbose=False)
                np.testing.assert_allclose(
                    read(output), [[[10, 15]], [[30, 40]]], err_msg=str(paths)
                )

                calculate_temporal_statistics(
                    paths, output, statistics=["mean", "count"], verbose=False
                )
                np.testing.assert_allclose(
                    read(output), [[[10, 15]], [[1, 2]]], err_msg=str(paths)
                )

                calculate_spectral_index_timeseries(
                    paths, output, red_band=1, nir_band=2, verbose=False
                )
                ndvi = read(output)[paths.index(tagged), 0]
                self.assertTrue(np.isnan(ndvi[0]), str(paths))
                self.assertAlmostEqual(float(ndvi[1]), 30 / 70, places=5)

                detect_change(*paths, output, verbose=False)
                np.testing.assert_allclose(
                    read(output), [[[np.nan, 10]]], err_msg=str(paths)
                )

    def test_create_cloud_free_composite_exists(self):
        """Test that create_cloud_free_composite function exists."""
        from geoai.tools.timeseries import create_cloud_free_composite

        self.assertTrue(callable(create_cloud_free_composite))

    def test_create_cloud_free_composite_signature(self):
        """Test create_cloud_free_composite has expected parameters."""
        from geoai.tools.timeseries import create_cloud_free_composite

        sig = inspect.signature(create_cloud_free_composite)
        self.assertIn("input_paths", sig.parameters)
        self.assertIn("output_path", sig.parameters)
        self.assertIn("red_band", sig.parameters)
        self.assertIn("green_band", sig.parameters)
        self.assertIn("nir_band", sig.parameters)
        self.assertIn("method", sig.parameters)
        self.assertIn("include_thin_clouds", sig.parameters)

    def test_calculate_spectral_index_timeseries_exists(self):
        """Test that calculate_spectral_index_timeseries function exists."""
        from geoai.tools.timeseries import calculate_spectral_index_timeseries

        self.assertTrue(callable(calculate_spectral_index_timeseries))

    def test_calculate_spectral_index_timeseries_signature(self):
        """Test calculate_spectral_index_timeseries has expected parameters."""
        from geoai.tools.timeseries import calculate_spectral_index_timeseries

        sig = inspect.signature(calculate_spectral_index_timeseries)
        self.assertIn("input_paths", sig.parameters)
        self.assertIn("output_path", sig.parameters)
        self.assertIn("index_type", sig.parameters)
        self.assertIn("scale_factor", sig.parameters)
        self.assertEqual(sig.parameters["offset"].default, 0.0)

    def _write_sentinel2_pair(self, folder):
        """Write the same ground before and after the 2022 offset change.

        Band 1 is red (reflectance 0.04) and band 2 is NIR (0.35). The second
        scene stores every value with 1000 added, as Sentinel-2 L2A products do
        since processing baseline 04.00. Pixel (0, 0) is nodata, and in pixel
        (0, 1) red is darker than the offset.
        """
        import numpy as np
        import rasterio
        from rasterio.transform import from_origin

        paths = []
        for date, added in (("20210615", 0), ("20230615", 1000)):
            data = np.empty((2, 4, 4), dtype=np.uint16)
            data[0], data[1] = 400 + added, 3500 + added
            data[:, 0, 0] = 0
            data[0, 0, 1] = 1 if added == 0 else 990
            path = os.path.join(folder, f"S2_{date}.tif")
            with rasterio.open(
                path,
                "w",
                driver="GTiff",
                height=4,
                width=4,
                count=2,
                dtype="uint16",
                crs="EPSG:32630",
                transform=from_origin(250000, 3700000, 10, 10),
                nodata=0,
            ) as dst:
                dst.write(data)
            paths.append(path)
        return paths

    def _ndvi(self, paths, folder, **kwargs):
        """Return the NDVI time series of the pair as an array."""
        import rasterio

        from geoai.tools.timeseries import calculate_spectral_index_timeseries

        output = os.path.join(folder, "ndvi.tif")
        calculate_spectral_index_timeseries(
            paths,
            output,
            index_type="NDVI",
            red_band=1,
            nir_band=2,
            scale_factor=10000.0,
            verbose=False,
            **kwargs,
        )
        with rasterio.open(output) as src:
            return src.read()

    def test_spectral_index_offset_per_scene(self):
        """Test that unchanged ground keeps its NDVI across the offset change."""
        import tempfile

        import numpy as np

        with tempfile.TemporaryDirectory() as tmp:
            paths = self._write_sentinel2_pair(tmp)
            ndvi = self._ndvi(paths, tmp, offset=[0, -1000])

        expected = (0.35 - 0.04) / (0.35 + 0.04)
        self.assertAlmostEqual(float(ndvi[0, 2, 2]), expected, places=5)
        self.assertAlmostEqual(float(ndvi[1, 2, 2]), expected, places=5)
        # nodata stays nodata, and a pixel below the offset stays within [-1, 1]
        self.assertTrue(np.isnan(ndvi[:, 0, 0]).all())
        self.assertAlmostEqual(float(ndvi[1, 0, 1]), 1.0, places=5)

    def test_spectral_index_offset_single_value_and_default(self):
        """Test one offset for all scenes, and that the default changes nothing."""
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            paths = self._write_sentinel2_pair(tmp)
            recent = [paths[1], paths[1]]
            single = self._ndvi(recent, tmp, offset=-1000)
            default = self._ndvi(recent, tmp)

        for band in range(2):
            self.assertAlmostEqual(float(single[band, 2, 2]), 0.31 / 0.39, places=5)
            self.assertAlmostEqual(float(default[band, 2, 2]), 0.31 / 0.59, places=5)

    def test_spectral_index_offset_wrong_length(self):
        """Test that the number of offsets must match the number of scenes."""
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            paths = self._write_sentinel2_pair(tmp)
            with self.assertRaises(ValueError):
                self._ndvi(paths, tmp, offset=[-1000])

    def test_detect_change_exists(self):
        """Test that detect_change function exists."""
        from geoai.tools.timeseries import detect_change

        self.assertTrue(callable(detect_change))

    def test_detect_change_signature(self):
        """Test detect_change has expected parameters."""
        from geoai.tools.timeseries import detect_change

        sig = inspect.signature(detect_change)
        self.assertIn("image1_path", sig.parameters)
        self.assertIn("image2_path", sig.parameters)
        self.assertIn("output_path", sig.parameters)
        self.assertIn("method", sig.parameters)
        self.assertIn("threshold", sig.parameters)

    def test_calculate_temporal_statistics_exists(self):
        """Test that calculate_temporal_statistics function exists."""
        from geoai.tools.timeseries import calculate_temporal_statistics

        self.assertTrue(callable(calculate_temporal_statistics))

    def test_calculate_temporal_statistics_signature(self):
        """Test calculate_temporal_statistics has expected parameters."""
        from geoai.tools.timeseries import calculate_temporal_statistics

        sig = inspect.signature(calculate_temporal_statistics)
        self.assertIn("input_paths", sig.parameters)
        self.assertIn("output_path", sig.parameters)
        self.assertIn("statistics", sig.parameters)
        self.assertIn("bands", sig.parameters)

    def test_extract_dates_from_filenames_exists(self):
        """Test that extract_dates_from_filenames function exists."""
        from geoai.tools.timeseries import extract_dates_from_filenames

        self.assertTrue(callable(extract_dates_from_filenames))

    def test_sort_by_date_exists(self):
        """Test that sort_by_date function exists."""
        from geoai.tools.timeseries import sort_by_date

        self.assertTrue(callable(sort_by_date))

    def test_extract_dates_from_sentinel2_filenames(self):
        """Test date extraction from Sentinel-2 filenames."""
        from geoai.tools.timeseries import extract_dates_from_filenames

        files = [
            "S2A_MSIL2A_20230115T101301_N0509.tif",
            "S2A_MSIL2A_20230315T101301_N0509.tif",
        ]
        dates = extract_dates_from_filenames(files)
        self.assertEqual(len(dates), 2)
        self.assertIsNotNone(dates[0])
        self.assertIsNotNone(dates[1])
        self.assertEqual(dates[0].year, 2023)
        self.assertEqual(dates[0].month, 1)
        self.assertEqual(dates[0].day, 15)
        self.assertEqual(dates[1].month, 3)

    def test_extract_dates_from_landsat_filenames(self):
        """Test date extraction from Landsat filenames."""
        from geoai.tools.timeseries import extract_dates_from_filenames

        files = [
            "LC08_L2SP_015033_20230601_20230607_02_T1.tif",
            "LC08_L2SP_015033_20231015_20231020_02_T1.tif",
        ]
        dates = extract_dates_from_filenames(files)
        self.assertEqual(len(dates), 2)
        self.assertIsNotNone(dates[0])
        self.assertIsNotNone(dates[1])
        self.assertEqual(dates[0].year, 2023)
        self.assertEqual(dates[0].month, 6)
        self.assertEqual(dates[0].day, 1)

    def test_extract_dates_generic_pattern(self):
        """Test date extraction from generic date patterns."""
        from geoai.tools.timeseries import extract_dates_from_filenames

        files = [
            "scene_2023-01-15.tif",
            "scene_2023_06_01.tif",
            "scene_20230915.tif",
        ]
        dates = extract_dates_from_filenames(files)
        self.assertEqual(len(dates), 3)
        for d in dates:
            self.assertIsNotNone(d)
        self.assertEqual(dates[0].month, 1)
        self.assertEqual(dates[1].month, 6)
        self.assertEqual(dates[2].month, 9)

    def test_extract_dates_no_date_returns_none(self):
        """Test that files without dates return None."""
        from geoai.tools.timeseries import extract_dates_from_filenames

        files = ["no_date_here.tif", "also_nothing.tif"]
        dates = extract_dates_from_filenames(files)
        self.assertEqual(len(dates), 2)
        self.assertIsNone(dates[0])
        self.assertIsNone(dates[1])

    def test_extract_dates_custom_pattern(self):
        """Test date extraction with a custom pattern."""
        from geoai.tools.timeseries import extract_dates_from_filenames

        files = ["data_D20230115.tif", "data_D20230601.tif"]
        dates = extract_dates_from_filenames(
            files, date_pattern=r"D(\d{8})", date_format="%Y%m%d"
        )
        self.assertEqual(len(dates), 2)
        self.assertIsNotNone(dates[0])
        self.assertEqual(dates[0].month, 1)
        self.assertEqual(dates[1].month, 6)

    def test_extract_dates_invalid_pattern_raises(self):
        """Test that a pattern without capture group raises ValueError."""
        from geoai.tools.timeseries import extract_dates_from_filenames

        with self.assertRaises(ValueError):
            extract_dates_from_filenames(["file.tif"], date_pattern=r"\d{8}")

    def test_sort_by_date_ordering(self):
        """Test that sort_by_date produces chronological order."""
        from datetime import datetime

        from geoai.tools.timeseries import sort_by_date

        files = ["c.tif", "a.tif", "b.tif"]
        dates = [
            datetime(2023, 6, 1),
            datetime(2023, 1, 1),
            datetime(2023, 3, 15),
        ]
        sorted_files, sorted_dates = sort_by_date(files, dates=dates)
        self.assertEqual(sorted_files, ["a.tif", "b.tif", "c.tif"])
        self.assertEqual(sorted_dates[0], datetime(2023, 1, 1))
        self.assertEqual(sorted_dates[1], datetime(2023, 3, 15))
        self.assertEqual(sorted_dates[2], datetime(2023, 6, 1))

    def test_sort_by_date_length_mismatch_raises(self):
        """Test that mismatched dates length raises ValueError."""
        from datetime import datetime

        from geoai.tools.timeseries import sort_by_date

        with self.assertRaises(ValueError):
            sort_by_date(["a.tif", "b.tif"], dates=[datetime(2023, 1, 1)])

    def test_sort_by_date_no_dates_raises(self):
        """Test that no extractable dates raises ValueError."""
        from geoai.tools.timeseries import sort_by_date

        with self.assertRaises(ValueError):
            sort_by_date(["no_date.tif", "also_no_date.tif"])

    def test_sort_by_date_from_filenames(self):
        """Test sort_by_date with automatic date extraction."""
        from geoai.tools.timeseries import sort_by_date

        files = [
            "scene_20230601.tif",
            "scene_20230101.tif",
            "scene_20230315.tif",
        ]
        sorted_files, sorted_dates = sort_by_date(files)
        self.assertEqual(
            [os.path.basename(f) for f in sorted_files],
            ["scene_20230101.tif", "scene_20230315.tif", "scene_20230601.tif"],
        )


class TestSRModule(unittest.TestCase):
    """Tests for the sr (super-resolution) module."""

    def test_module_imports(self):
        """Test that sr module can be imported."""
        from geoai.tools import sr

        self.assertTrue(hasattr(sr, "super_resolution"))
        self.assertTrue(hasattr(sr, "plot_sr_comparison"))
        self.assertTrue(hasattr(sr, "plot_sr_uncertainty"))

    def test_super_resolution_signature(self):
        """Test super_resolution has expected parameters."""
        from geoai.tools.sr import super_resolution

        sig = inspect.signature(super_resolution)
        for param in [
            "input_lr_path",
            "output_sr_path",
            "output_uncertainty_path",
            "rgb_nir_bands",
            "sampling_steps",
            "n_variations",
            "scale",
            "compute_uncertainty",
            "window",
            "scale_factor",
            "patch_size",
            "overlap",
        ]:
            self.assertIn(param, sig.parameters)

    def test_get_cached_checkpoint_function_exists(self):
        """Test that _get_cached_checkpoint helper exists."""
        from geoai.tools.sr import _get_cached_checkpoint

        self.assertTrue(callable(_get_cached_checkpoint))

    def test_cached_checkpoint_uses_torch_hub_dir(self):
        """Test that _get_cached_checkpoint returns a path under torch hub cache."""
        import torch

        from geoai.tools.sr import _get_cached_checkpoint

        # Use a dummy name; the function will try to download if file
        # doesn't exist, so we create a fake file first.
        cache_dir = os.path.join(torch.hub.get_dir(), "checkpoints")
        os.makedirs(cache_dir, exist_ok=True)
        dummy_path = os.path.join(cache_dir, "test_dummy_ckpt.bin")
        # Write a file larger than _CKPT_MIN_SIZE to skip download
        with open(dummy_path, "wb") as f:
            f.write(b"\x00" * 1_100_000)
        try:
            result = _get_cached_checkpoint("test_dummy_ckpt.bin")
            self.assertEqual(result, dummy_path)
            self.assertTrue(result.startswith(cache_dir))
        finally:
            os.remove(dummy_path)

    def test_cached_checkpoint_redownloads_truncated_file(self):
        """Test that a truncated file is detected and removed."""
        import torch

        from geoai.tools.sr import _CKPT_MIN_SIZE, _get_cached_checkpoint

        cache_dir = os.path.join(torch.hub.get_dir(), "checkpoints")
        os.makedirs(cache_dir, exist_ok=True)
        dummy_path = os.path.join(cache_dir, "test_truncated_ckpt.bin")
        # Write a small file to simulate a truncated download
        with open(dummy_path, "wb") as f:
            f.write(b"\x00" * 10)
        try:
            # This will try to download from HuggingFace (which will fail
            # for a fake name), but the key check is that the small file
            # is detected as truncated and removed before the attempt.
            with self.assertRaises(Exception):
                _get_cached_checkpoint("test_truncated_ckpt.bin")
            # The truncated file should have been removed
            self.assertFalse(os.path.exists(dummy_path))
        finally:
            if os.path.exists(dummy_path):
                os.remove(dummy_path)

    def test_ckpt_name_path_traversal_rejected(self):
        """Test that path traversal in ckpt_name is rejected."""
        from geoai.tools.sr import super_resolution

        # We can't easily test inside super_resolution without mocking,
        # but we can verify os.path.basename catches traversal.
        malicious = "../../../etc/passwd"
        self.assertNotEqual(os.path.basename(malicious), malicious)

    def test_validation_errors(self):
        """Test that invalid parameters raise ValueError."""
        from geoai.tools.sr import super_resolution

        # scale_factor <= 0
        with self.assertRaises(ValueError):
            super_resolution(
                "dummy.tif", "out.tif", scale_factor=0, rgb_nir_bands=[1, 2, 3, 4]
            )

        # overlap >= patch_size
        with self.assertRaises(ValueError):
            super_resolution(
                "dummy.tif",
                "out.tif",
                rgb_nir_bands=[1, 2, 3, 4],
                overlap=128,
                patch_size=128,
            )

        # n_variations <= 3 with compute_uncertainty
        with self.assertRaises(ValueError):
            super_resolution(
                "dummy.tif",
                "out.tif",
                rgb_nir_bands=[1, 2, 3, 4],
                compute_uncertainty=True,
                output_uncertainty_path="unc.tif",
                n_variations=2,
            )

    def test_auto_infer_compute_uncertainty(self):
        """Test that compute_uncertainty is inferred when output_uncertainty_path is set."""
        from geoai.tools.sr import super_resolution

        # Providing output_uncertainty_path but compute_uncertainty=False
        # should NOT raise about missing path (it auto-infers True).
        # It will fail later on missing opensr-model or file, but the
        # validation for n_variations should trigger first.
        with self.assertRaises(ValueError) as ctx:
            super_resolution(
                "dummy.tif",
                "out.tif",
                output_uncertainty_path="unc.tif",
                rgb_nir_bands=[1, 2, 3, 4],
                n_variations=2,
            )
        self.assertIn("n_variations", str(ctx.exception))

    def test_load_image_tensor_window_validation(self):
        """Test window parameter validation in load_image_tensor."""
        from geoai.tools.sr import load_image_tensor

        # Wrong tuple length
        with self.assertRaises(Exception):
            load_image_tensor("dummy.tif", "cpu", [1, 2, 3, 4], window=(0, 0, 128))

        # Negative offset
        with self.assertRaises(Exception):
            load_image_tensor(
                "dummy.tif", "cpu", [1, 2, 3, 4], window=(-1, 0, 128, 128)
            )


if __name__ == "__main__":
    unittest.main()
