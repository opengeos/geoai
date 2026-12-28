#!/usr/bin/env python

"""Tests for `geoai.dinov3` module."""

import inspect
import unittest
from unittest.mock import MagicMock, patch


class TestDinov3Import(unittest.TestCase):
    """Tests for dinov3 module import behavior."""

    def test_module_imports(self):
        """Test that the dinov3 module can be imported."""
        import geoai.dinov3

        self.assertTrue(hasattr(geoai.dinov3, "DINOv3GeoProcessor"))

    def test_dinov3_geo_processor_class_exists(self):
        """Test that DINOv3GeoProcessor class exists."""
        from geoai.dinov3 import DINOv3GeoProcessor

        self.assertTrue(callable(DINOv3GeoProcessor))

    def test_create_similarity_map_exists(self):
        """Test that create_similarity_map function exists."""
        from geoai.dinov3 import create_similarity_map

        self.assertTrue(callable(create_similarity_map))

    def test_analyze_image_patches_exists(self):
        """Test that analyze_image_patches function exists."""
        from geoai.dinov3 import analyze_image_patches

        self.assertTrue(callable(analyze_image_patches))

    def test_visualize_similarity_results_exists(self):
        """Test that visualize_similarity_results function exists."""
        from geoai.dinov3 import visualize_similarity_results

        self.assertTrue(callable(visualize_similarity_results))


class TestDinov3Signatures(unittest.TestCase):
    """Tests for dinov3 function and method signatures."""

    def test_dinov3_geo_processor_init_params(self):
        """Test DINOv3GeoProcessor.__init__ has expected parameters."""
        from geoai.dinov3 import DINOv3GeoProcessor

        sig = inspect.signature(DINOv3GeoProcessor.__init__)
        self.assertIn("model_name", sig.parameters)
        self.assertIn("weights_path", sig.parameters)
        self.assertIn("device", sig.parameters)

    def test_compute_similarity_params(self):
        """Test compute_similarity method has expected parameters."""
        from geoai.dinov3 import DINOv3GeoProcessor

        sig = inspect.signature(DINOv3GeoProcessor.compute_similarity)
        self.assertIn("source", sig.parameters)
        self.assertIn("features", sig.parameters)
        self.assertIn("query_coords", sig.parameters)
        self.assertIn("output_dir", sig.parameters)
        self.assertIn("target_size", sig.parameters)
        self.assertIn("coord_crs", sig.parameters)
        self.assertIn("use_interpolation", sig.parameters)

    def test_create_similarity_map_params(self):
        """Test create_similarity_map function has expected parameters."""
        from geoai.dinov3 import create_similarity_map

        sig = inspect.signature(create_similarity_map)
        self.assertIn("input_image", sig.parameters)
        self.assertIn("query_coords", sig.parameters)
        self.assertIn("output_dir", sig.parameters)
        self.assertIn("model_name", sig.parameters)
        self.assertIn("weights_path", sig.parameters)
        self.assertIn("target_size", sig.parameters)

    def test_analyze_image_patches_params(self):
        """Test analyze_image_patches function has expected parameters."""
        from geoai.dinov3 import analyze_image_patches

        sig = inspect.signature(analyze_image_patches)
        self.assertIn("input_image", sig.parameters)
        self.assertIn("query_points", sig.parameters)
        self.assertIn("output_dir", sig.parameters)
        self.assertIn("model_name", sig.parameters)
        self.assertIn("weights_path", sig.parameters)

    def test_visualize_similarity_params(self):
        """Test visualize_similarity method has expected parameters."""
        from geoai.dinov3 import DINOv3GeoProcessor

        sig = inspect.signature(DINOv3GeoProcessor.visualize_similarity)
        self.assertIn("source", sig.parameters)
        self.assertIn("similarity_data", sig.parameters)
        self.assertIn("query_coords", sig.parameters)
        self.assertIn("colormap", sig.parameters)
        self.assertIn("overlay", sig.parameters)


class TestDinov3Init(unittest.TestCase):
    """Tests for DINOv3GeoProcessor initialization."""

    @patch("geoai.dinov3.DINOv3GeoProcessor._load_model")
    def test_init_with_mocked_model(self, mock_load_model):
        """Test that init succeeds with mocked model loading."""
        mock_model = MagicMock()
        mock_model.patch_size = 16
        mock_model.embed_dim = 1024
        mock_load_model.return_value = mock_model

        from geoai.dinov3 import DINOv3GeoProcessor

        processor = DINOv3GeoProcessor()
        self.assertIsNotNone(processor.model)
        self.assertEqual(processor.model_name, "dinov3_vitl16")
        self.assertEqual(processor.patch_size, 16)
        self.assertEqual(processor.embed_dim, 1024)
        mock_load_model.assert_called_once()

    @patch("geoai.dinov3.DINOv3GeoProcessor._load_model")
    def test_init_custom_model_name(self, mock_load_model):
        """Test init with a custom model name."""
        mock_model = MagicMock()
        mock_model.patch_size = 16
        mock_model.embed_dim = 384
        mock_load_model.return_value = mock_model

        from geoai.dinov3 import DINOv3GeoProcessor

        processor = DINOv3GeoProcessor(model_name="dinov3_vits16")
        self.assertEqual(processor.model_name, "dinov3_vits16")

    @patch("geoai.dinov3.DINOv3GeoProcessor._load_model")
    def test_init_sets_transform(self, mock_load_model):
        """Test that init sets up image transforms."""
        mock_model = MagicMock()
        mock_model.patch_size = 16
        mock_model.embed_dim = 1024
        mock_load_model.return_value = mock_model

        from geoai.dinov3 import DINOv3GeoProcessor

        processor = DINOv3GeoProcessor()
        self.assertIsNotNone(processor.transform)


class TestDinov3WindowQueryCoords(unittest.TestCase):
    """Tests for geographic query coordinate mapping with raster windows."""

    def setUp(self):
        import os
        import tempfile
        from geoai.dinov3 import DINOv3GeoProcessor

        self._tmpdir = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmpdir.cleanup)
        self.out_dir = os.path.join(self._tmpdir.name, "out")
        self.proc = DINOv3GeoProcessor.__new__(DINOv3GeoProcessor)
        self.proc.patch_size = 16
        self.scene_path = self._write_geotiff("scene.tif")

    def _write_geotiff(
        self, name, width=256, height=256, res=1.0, crs="EPSG:32618", x0=500000.0
    ):
        import os
        import numpy as np
        import rasterio
        from rasterio.transform import Affine

        path = os.path.join(self._tmpdir.name, name)
        transform = Affine(res, 0.0, x0, 0.0, -res, 4500000.0)
        with rasterio.open(
            path,
            "w",
            driver="GTiff",
            height=height,
            width=width,
            count=3,
            dtype="uint8",
            crs=crs,
            transform=transform,
        ) as dst:
            dst.write(np.full((3, height, width), 120, dtype=np.uint8))
        return path

    def _query(
        self,
        window,
        query_coords,
        *,
        source=None,
        coord_crs="EPSG:32618",
        target_size=128,
        grid=(8, 8),
    ):
        import torch

        return self.proc.compute_similarity(
            source=self.scene_path if source is None else source,
            features=torch.randn(*grid, 16),
            query_coords=query_coords,
            coord_crs=coord_crs,
            window=window,
            target_size=target_size,
            output_dir=self.out_dir,
        )["patch_coords"]

    def test_window_same_crs(self):
        """Geographic query inside a non-origin window maps to window-local patch."""
        from rasterio.windows import Window

        win = Window(col_off=128, row_off=128, width=128, height=128)
        self.assertEqual(self._query(win, (500160.5, 4499823.5)), (2, 3))

    def test_window_reprojected_crs(self):
        """WGS84 query inside a projected UTM window reprojects to the right patch."""
        from rasterio.warp import transform as transform_coords
        from rasterio.windows import Window

        win = Window(col_off=128, row_off=128, width=128, height=128)
        lons, lats = transform_coords(
            "EPSG:32618", "EPSG:4326", [500192.5], [4499839.5]
        )
        self.assertEqual(
            self._query(win, (lons[0], lats[0]), coord_crs="EPSG:4326"), (4, 2)
        )

    def test_window_dataset_reader(self):
        """Passing an open rasterio DatasetReader works with window and coord_crs."""
        import json
        import rasterio
        import torch
        from rasterio.windows import Window

        win = Window(col_off=128, row_off=128, width=128, height=128)
        with rasterio.open(self.scene_path) as src:
            result = self.proc.compute_similarity(
                source=src,
                features=torch.randn(8, 8, 16),
                query_coords=(500160.5, 4499839.5),
                coord_crs="EPSG:32618",
                window=win,
                target_size=128,
                save_features=True,
                output_dir=self.out_dir,
            )
            self.assertEqual(result["patch_coords"], (2, 2))
            with open(result["output_paths"]["metadata"], encoding="utf-8") as f:
                saved_meta = json.load(f)
            self.assertEqual(saved_meta["input_path"], self.scene_path)

    def test_window_out_of_bounds_raises(self):
        """Geographic query outside the loaded window raises ValueError."""
        from rasterio.windows import Window

        win = Window(col_off=128, row_off=128, width=128, height=128)
        with self.assertRaises(ValueError):
            self._query(win, (500016.5, 4499983.5))

    def test_clipped_window(self):
        """Window crossing top/left raster edge maps queries against clipped data."""
        from rasterio.windows import Window

        win = Window(col_off=-16, row_off=0, width=144, height=128)
        self.assertEqual(self._query(win, (500120.5, 4499967.5)), (7, 2))

    def test_fractional_window_and_boundaries(self):
        """Fractional windows map interior points, internal seams, and reject far edges."""
        from rasterio.windows import Window

        # Interior point near fractional right edge (width=128.4 -> 128 cols)
        self.assertEqual(
            self._query(Window(0, 0, 128.4, 128), (500128.1, 4499967.5)), (7, 2)
        )
        # Exact center of fractional window snaps cleanly to patch (4, 4)
        self.assertEqual(
            self._query(Window(0, 0, 128.1, 128.1), (500064.05, 4499935.95)), (4, 4)
        )
        # Resized 100x100 window preserves fractional local coords until resize
        self.assertEqual(
            self._query(Window(0.75, 0, 100, 100), (500013.5, 4499975.0)), (1, 2)
        )
        # Exact excluded right edge raises ValueError
        with self.assertRaises(ValueError):
            self._query(Window(127.9, 128, 128.1, 128), (500256.0, 4499835.5))

    def test_interior_query_near_excluded_edges_accepted(self):
        """Interior queries very close to right/bottom edges are not snapped out."""
        from rasterio.windows import Window

        self.assertEqual(self._query(None, (500255.99999999, 4499839.5)), (7, 5))
        self.assertEqual(
            self._query(Window(128, 128, 128, 128), (500255.99999999, 4499839.5)),
            (7, 2),
        )
        self.assertEqual(self._query(None, (500160.5, 4499744.00000001)), (5, 7))

    def test_reprojected_left_edge_accepted(self):
        """Reprojected query on the exact left raster edge is not rejected by PROJ drift."""
        from rasterio.warp import transform as transform_coords

        west = self._write_geotiff("west.tif", x0=100000.0)
        lons, lats = transform_coords(
            "EPSG:32618", "EPSG:4326", [100000.0], [4499899.5]
        )
        self.assertEqual(
            self._query(None, (lons[0], lats[0]), source=west, coord_crs="EPSG:4326"),
            (0, 3),
        )

    def test_submeter_utm_fractional_bottom_edge_raises(self):
        """Excluded bottom edge on a submeter UTM fractional window raises ValueError."""
        from rasterio.windows import Window

        submeter = self._write_geotiff("submeter.tif", res=0.25)
        win = Window(col_off=128, row_off=127.6, width=128, height=128.4)
        with self.assertRaises(ValueError):
            self._query(win, (500040.0, 4499936.0), source=submeter)

    def test_non_power_of_two_patch_grid_exact(self):
        """Pixel-to-patch conversion avoids float roundoff on non-power-of-two grids."""
        from rasterio.windows import Window

        wide = self._write_geotiff("wide.tif", width=960, height=896)
        win = Window(col_off=1, row_off=0, width=928, height=896)
        self.assertEqual(
            self._query(
                win,
                (500497.5, 4499983.5),
                source=wide,
                target_size=896,
                grid=(56, 58),
            ),
            (31, 1),
        )

    def test_load_geotiff_non_overlapping_window_returns_empty(self):
        """Non-overlapping window preserves empty array return without WindowError."""
        from rasterio.windows import Window

        data, metadata = self.proc.load_geotiff(
            self.scene_path, window=Window(300, 300, 32, 32)
        )
        self.assertEqual(data.size, 0)
        self.assertEqual(metadata["profile"]["width"], 0)
        self.assertEqual(metadata["profile"]["height"], 0)


if __name__ == "__main__":
    unittest.main()
