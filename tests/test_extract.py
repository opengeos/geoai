#!/usr/bin/env python

"""Tests for `geoai.extract` module."""

import os
import tempfile
import unittest

import geopandas as gpd
import numpy as np
import rasterio
import torch
from rasterio.transform import from_origin

from geoai import extract

from .test_fixtures import get_test_data_paths


class TestExtractModule(unittest.TestCase):
    """Tests for extract module."""

    def setUp(self):
        """Set up test fixtures."""
        self.test_paths = get_test_data_paths()
        self.test_data_dir = self.test_paths["data_dir"]
        self.test_raster_rgb = self.test_paths["test_raster_rgb"]
        self.test_polygons = self.test_paths["test_polygons"]

    def test_module_imports(self):
        """Test that extract module imports correctly."""
        self.assertTrue(hasattr(extract, "__name__"))

    def test_extract_functions_exist(self):
        """Test that extract module has public functions."""
        extract_functions = [attr for attr in dir(extract) if not attr.startswith("_")]
        self.assertGreater(
            len(extract_functions), 0, "No public functions found in extract module"
        )

    def test_extract_module_callable_functions(self):
        """Test that extract module functions and detectors exist and are callable."""
        extract_functions = [
            attr
            for attr in dir(extract)
            if not attr.startswith("_") and callable(getattr(extract, attr))
        ]

        # Should have public callable exports
        self.assertGreater(len(extract_functions), 0)

        expected_exports = [
            "ObjectDetector",
            "BuildingFootprintExtractor",
            "CarDetector",
            "ShipDetector",
            "SolarPanelDetector",
            "get_raster_stats",
        ]
        for func_name in expected_exports:
            self.assertTrue(
                hasattr(extract, func_name),
                f"{func_name} not found in extract module",
            )
            func = getattr(extract, func_name)
            self.assertTrue(callable(func), f"{func_name} should be callable")

    def test_extract_with_test_data(self):
        """Test extract functions with test data."""
        # This is a basic test to ensure functions don't crash immediately
        # Real functionality would require specific implementations

        # Test that we can at least call the module without import errors
        try:
            import geoai.extract  # noqa: F401
        except ImportError as e:
            self.fail(f"Failed to import geoai.extract: {e}")

    def test_custom_dataset_applies_band_indexes_to_three_band_raster(self):
        """CustomDataset applies an explicit band order to RGB rasters."""
        with tempfile.TemporaryDirectory() as tmpdir:
            raster_path = os.path.join(tmpdir, "rgb.tif")
            data = np.stack(
                [np.full((2, 2), value, dtype=np.uint8) for value in (10, 20, 30)]
            )
            with rasterio.open(
                raster_path,
                "w",
                driver="GTiff",
                width=2,
                height=2,
                count=3,
                dtype="uint8",
                transform=from_origin(0, 2, 1, 1),
            ) as dst:
                dst.write(data)

            dataset = extract.CustomDataset(
                raster_path,
                chip_size=(2, 2),
                overlap=0,
                band_indexes=[2, 1, 0],
            )
            pixel_values = (dataset[0]["image"][:, 0, 0] * 255).round().int().tolist()

            self.assertEqual(pixel_values, [30, 20, 10])

            custom_channels = extract.CustomDataset(
                raster_path,
                chip_size=(2, 2),
                overlap=0,
                band_indexes=[2, 0],
            )[0]["image"]
            custom_pixel_values = (
                custom_channels[:, 0, 0].mul(255).round().int().tolist()
            )
            self.assertEqual(custom_pixel_values, [30, 10])

    def _make_default_detector_stub(self, captured_images):
        """Create a detector stub that records inputs without loading weights."""

        def model(images):
            captured_images.append(images.cpu())
            return [
                {
                    "masks": torch.zeros((0, 1, *images.shape[-2:])),
                    "scores": torch.zeros(0),
                    "labels": torch.zeros(0, dtype=torch.int64),
                }
                for _ in images
            ]

        detector = extract.ObjectDetector.__new__(extract.ObjectDetector)
        detector.device = torch.device("cpu")
        detector.model = model
        detector._uses_default_model = True
        detector.chip_size = (2, 2)
        detector.overlap = 0
        detector.confidence_threshold = 0.5
        detector.nms_iou_threshold = 0.5
        detector.mask_threshold = 0.5
        detector.min_object_area = 1
        detector.max_object_area = None
        detector.simplify_tolerance = 1.0
        return detector

    def _write_three_band_raster(self, raster_path):
        """Write a small raster whose bands have distinct constant values."""
        data = np.stack(
            [np.full((2, 2), value, dtype=np.uint8) for value in (10, 20, 30)]
        )
        with rasterio.open(
            raster_path,
            "w",
            driver="GTiff",
            width=2,
            height=2,
            count=3,
            dtype="uint8",
            transform=from_origin(0, 2, 1, 1),
        ) as dst:
            dst.write(data)

    def test_process_raster_adapts_one_selected_band_for_default_model(self):
        """process_raster repeats one selected band for the default detector."""
        with tempfile.TemporaryDirectory() as tmpdir:
            raster_path = os.path.join(tmpdir, "rgb.tif")
            self._write_three_band_raster(raster_path)
            captured_images = []
            detector = self._make_default_detector_stub(captured_images)

            detector.process_raster(
                raster_path,
                band_indexes=[2],
                filter_edges=False,
                batch_size=1,
            )

            pixel_values = (
                captured_images[0][0, :, 0, 0].mul(255).round().int().tolist()
            )
            self.assertEqual(pixel_values, [30, 30, 30])

    def test_generate_masks_adapts_two_selected_bands_for_default_model(self):
        """generate_masks preserves two-band order and repeats the last band."""
        with tempfile.TemporaryDirectory() as tmpdir:
            raster_path = os.path.join(tmpdir, "rgb.tif")
            output_path = os.path.join(tmpdir, "masks.tif")
            self._write_three_band_raster(raster_path)
            captured_images = []
            detector = self._make_default_detector_stub(captured_images)

            detector.generate_masks(
                raster_path,
                output_path=output_path,
                band_indexes=[2, 0],
                batch_size=1,
            )

            pixel_values = (
                captured_images[0][0, :, 0, 0].mul(255).round().int().tolist()
            )
            self.assertEqual(pixel_values, [30, 10, 10])


class TestRegularizeObjects(unittest.TestCase):
    """Tests for ObjectDetector.regularize_objects (no model weights needed)."""

    def test_regularize_objects_rectangle(self):
        """Rotated rectangles regularize without complex-dtype errors.

        Regression test: NumPy >= 2.5 makes np.linalg.eig always return complex
        arrays, which broke the PCA-based dominant-direction calculation with
        "ufunc 'arctan2' not supported for the input types".
        """
        import geopandas as gpd
        from shapely.affinity import rotate
        from shapely.geometry import Polygon, box

        polygons = [
            box(0, 0, 20, 10),
            rotate(box(0, 0, 20, 10), 30, origin="centroid"),
            Polygon([(0, 0), (10, 0), (10, 10), (0, 10)]),
        ]
        gdf = gpd.GeoDataFrame({"geometry": polygons}, crs="EPSG:32610")

        result = extract.ObjectDetector.regularize_objects(None, gdf)

        self.assertEqual(len(result), len(gdf))
        self.assertTrue(all(result.geometry.is_valid))
        self.assertTrue(all(result.geometry.area > 0))
        self.assertTrue((result["regularized"] == "rectangle").all())


class TestMasksToVectorParquetOutput(unittest.TestCase):
    """Tests for the output format of ObjectDetector.masks_to_vector."""

    def test_parquet_extensions_write_geoparquet(self):
        detector = extract.ObjectDetector.__new__(extract.ObjectDetector)
        detector.simplify_tolerance = 1.0
        detector.mask_threshold = 0.5
        detector.min_object_area = 10
        detector.max_object_area = None
        detector.nms_iou_threshold = 0.5

        mask = np.zeros((64, 64), dtype=np.uint8)
        mask[10:30, 10:30] = 255

        with tempfile.TemporaryDirectory() as d:
            mask_path = os.path.join(d, "mask.tif")
            with rasterio.open(
                mask_path,
                "w",
                driver="GTiff",
                height=64,
                width=64,
                count=1,
                dtype="uint8",
                crs="EPSG:32633",
                transform=from_origin(500000, 4000000, 1, 1),
            ) as dst:
                dst.write(mask, 1)

            for name in ("a.parquet", "b.pq", "c.geoparquet", "d.GeoParquet"):
                with self.subTest(name=name):
                    path = os.path.join(d, name)
                    detector.masks_to_vector(mask_path, path, regularize=False)
                    self.assertTrue(os.path.isfile(path))
                    self.assertEqual(len(gpd.read_parquet(path)), 1)


if __name__ == "__main__":
    unittest.main()
