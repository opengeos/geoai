#!/usr/bin/env python

"""Tests for `geoai.extract` module."""

import os
import tempfile
import unittest

import numpy as np
import rasterio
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


if __name__ == "__main__":
    unittest.main()
