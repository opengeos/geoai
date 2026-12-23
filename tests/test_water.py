#!/usr/bin/env python

"""Tests for `geoai.water` module."""

import inspect
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, mock_open, patch

import numpy as np
import rasterio
from rasterio.transform import Affine, from_origin

from geoai.water import BAND_ORDER_PRESETS, _vectorize_mask


class TestBandOrderPresets(unittest.TestCase):
    """Tests for the BAND_ORDER_PRESETS constant."""

    def test_contains_expected_sensors(self):
        """Test that presets contain naip, sentinel2, and landsat keys."""
        for key in ["naip", "sentinel2", "landsat"]:
            self.assertIn(key, BAND_ORDER_PRESETS)

    def test_values_are_int_lists(self):
        """Test that each preset value is a list of integers."""
        for sensor, bands in BAND_ORDER_PRESETS.items():
            self.assertIsInstance(bands, list, f"{sensor} should be a list")
            for band in bands:
                self.assertIsInstance(band, int, f"Band in {sensor} should be int")

    def test_naip_has_4_bands(self):
        """Test that NAIP preset has 4 band indices."""
        self.assertEqual(len(BAND_ORDER_PRESETS["naip"]), 4)

    def test_sentinel2_has_4_bands(self):
        """Test that Sentinel-2 preset has 4 band indices."""
        self.assertEqual(len(BAND_ORDER_PRESETS["sentinel2"]), 4)

    def test_landsat_has_4_bands(self):
        """Test that Landsat preset has 4 band indices."""
        self.assertEqual(len(BAND_ORDER_PRESETS["landsat"]), 4)

    def test_band_indices_are_positive(self):
        """Test that all band indices are positive (1-based)."""
        for sensor, bands in BAND_ORDER_PRESETS.items():
            for band in bands:
                self.assertGreater(band, 0, f"Band index in {sensor} must be positive")


class TestSegmentWaterSignature(unittest.TestCase):
    """Tests for the segment_water function signature."""

    def test_function_exists(self):
        """Test that segment_water is importable."""
        from geoai.water import segment_water

        self.assertTrue(callable(segment_water))

    def test_function_signature(self):
        """Test that segment_water has expected parameters."""
        from geoai.water import segment_water

        sig = inspect.signature(segment_water)
        self.assertIn("input_path", sig.parameters)
        self.assertIn("band_order", sig.parameters)


class TestSegmentWaterOverwrite(unittest.TestCase):
    """Tests for ``overwrite=False`` with multiple inputs in segment_water."""

    def _assert_refuses_to_overwrite(self, existing_name, **kwargs):
        import torch  # noqa: F401  (patch.dict would drop a first-time import)

        from geoai.water import segment_water

        fake_owm = MagicMock()
        with tempfile.TemporaryDirectory() as tmp:
            inputs = [os.path.join(tmp, "scene1.tif"), os.path.join(tmp, "scene2.tif")]
            for path in inputs:
                Path(path).touch()
            existing = Path(tmp) / existing_name
            existing.write_text("hand-corrected")

            with patch.dict(sys.modules, {"omniwatermask": fake_owm}):
                with self.assertRaisesRegex(FileExistsError, existing_name):
                    segment_water(
                        inputs,
                        output_raster=tmp,
                        overwrite=False,
                        verbose=False,
                        **kwargs,
                    )

            fake_owm.make_water_mask.assert_not_called()
            self.assertEqual(existing.read_text(), "hand-corrected")

    def test_multi_input_existing_raster(self):
        """An existing per-scene mask raises before inference."""
        self._assert_refuses_to_overwrite("scene2_water_mask.tif")

    def test_multi_input_existing_vector(self):
        """An existing per-scene vector file raises before inference."""
        self._assert_refuses_to_overwrite(
            "scene2_water_bodies.geojson", output_vector="water.geojson"
        )

    def test_multi_input_duplicate_output_destinations(self):
        """Two inputs resolving to the same output path raise before inference."""
        import torch  # noqa: F401  (patch.dict would drop a first-time import)

        from geoai.water import segment_water

        fake_owm = MagicMock()
        with tempfile.TemporaryDirectory() as tmp:
            dir_a = Path(tmp) / "a"
            dir_b = Path(tmp) / "b"
            out_dir = Path(tmp) / "out"
            dir_a.mkdir()
            dir_b.mkdir()
            out_dir.mkdir()
            inputs = [str(dir_a / "scene.tif"), str(dir_b / "scene.tif")]
            for path in inputs:
                Path(path).touch()

            with patch.dict(sys.modules, {"omniwatermask": fake_owm}):
                with self.assertRaisesRegex(ValueError, "scene_water_mask.tif"):
                    segment_water(
                        inputs,
                        output_raster=str(out_dir),
                        overwrite=False,
                        verbose=False,
                    )

            fake_owm.make_water_mask.assert_not_called()

    def test_multi_input_case_insensitive_collision_raises_when_fs_is_case_insensitive(
        self,
    ):
        """Case-only collisions raise ValueError on case-insensitive filesystems."""
        import torch  # noqa: F401  (patch.dict would drop a first-time import)
        from geoai.water import segment_water

        with tempfile.TemporaryDirectory() as tmp:
            dir_a = Path(tmp) / "a"
            dir_b = Path(tmp) / "b"
            out_dir = Path(tmp) / "out"
            dir_a.mkdir()
            dir_b.mkdir()
            out_dir.mkdir()

            inputs = [str(dir_a / "Scene.tif"), str(dir_b / "scene.tif")]
            for p in inputs:
                Path(p).touch()

            fake_owm = MagicMock()
            with (
                patch.dict(sys.modules, {"omniwatermask": fake_owm}),
                patch("geoai.water._paths_alias", return_value=True),
            ):
                with self.assertRaisesRegex(ValueError, "scene_water_mask.tif"):
                    segment_water(
                        inputs,
                        output_raster=str(out_dir),
                        overwrite=False,
                        verbose=False,
                    )

            fake_owm.make_water_mask.assert_not_called()

    def test_multi_input_unicode_norm_collision_rejected_when_fs_aliases(self):
        """NFC/NFD stems that alias on the filesystem are rejected before inference."""
        import unicodedata

        import torch  # noqa: F401  (patch.dict would drop a first-time import)

        from geoai.water import segment_water

        with tempfile.TemporaryDirectory() as tmp:
            dir_a = Path(tmp) / "a"
            dir_b = Path(tmp) / "b"
            out_dir = Path(tmp) / "out"
            dir_a.mkdir()
            dir_b.mkdir()
            out_dir.mkdir()

            nfc = unicodedata.normalize("NFC", "café.tif")
            nfd = unicodedata.normalize("NFD", "café.tif")
            inputs = [str(dir_a / nfc), str(dir_b / nfd)]
            for p in inputs:
                Path(p).touch()

            fake_owm = MagicMock()
            with (
                patch.dict(sys.modules, {"omniwatermask": fake_owm}),
                patch("geoai.water._paths_alias", return_value=True),
            ):
                with self.assertRaisesRegex(ValueError, "more than one input"):
                    segment_water(
                        inputs,
                        output_raster=str(out_dir),
                        overwrite=False,
                        verbose=False,
                    )

            fake_owm.make_water_mask.assert_not_called()

    def test_multi_input_case_distinct_allowed_when_fs_is_case_sensitive(self):
        """Case-distinct stems are not rejected on case-sensitive filesystems."""
        import torch  # noqa: F401  (patch.dict would drop a first-time import)
        from geoai.water import segment_water

        with tempfile.TemporaryDirectory() as tmp:
            dir_a = Path(tmp) / "a"
            dir_b = Path(tmp) / "b"
            out_dir = Path(tmp) / "out"
            dir_a.mkdir()
            dir_b.mkdir()
            out_dir.mkdir()

            inputs = [str(dir_a / "Scene.tif"), str(dir_b / "scene.tif")]
            for p in inputs:
                Path(p).touch()

            fake_owm = MagicMock()
            fake_owm.make_water_mask.return_value = []
            with (
                patch.dict(sys.modules, {"omniwatermask": fake_owm}),
                patch("geoai.water._paths_alias", return_value=False),
            ):
                with self.assertRaises(RuntimeError):
                    segment_water(
                        inputs,
                        output_raster=str(out_dir),
                        overwrite=False,
                        verbose=False,
                    )

            fake_owm.make_water_mask.assert_called_once()

    def test_paths_alias_follows_the_filesystem(self):
        """Names are compared by the filesystem, not by Unicode case folding."""
        from geoai.water import _paths_alias

        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "out"
            ref = Path(tmp) / "ref"
            ref.mkdir()
            (ref / "Straße.tif").touch()
            expected = (ref / "Strasse.tif").exists()
            self.assertEqual(
                _paths_alias(out / "Straße.tif", out / "Strasse.tif"), expected
            )
            self.assertTrue(_paths_alias(out / "scene.tif", out / "scene.tif"))
            self.assertEqual(list(Path(tmp).glob(".geoai_*")), [])


class TestExtractWaterBand(unittest.TestCase):
    """Tests for the _extract_water_band function."""

    def test_function_exists(self):
        """Test that _extract_water_band function is importable."""
        from geoai.water import _extract_water_band

        self.assertTrue(callable(_extract_water_band))

    def test_function_signature(self):
        """Test that _extract_water_band has src_path and dst_path params."""
        from geoai.water import _extract_water_band

        sig = inspect.signature(_extract_water_band)
        self.assertIn("src_path", sig.parameters)
        self.assertIn("dst_path", sig.parameters)


class TestVectorizeMaskMinSize(unittest.TestCase):
    """Tests for the ``min_size`` filter of ``_vectorize_mask``."""

    def _vectorize(self, crs, transform, min_size):
        mask = np.zeros((64, 64), dtype=np.uint8)
        mask[2, 2] = 1  # 1 pixel
        mask[10:20, 10:15] = 1  # 50 pixels
        with tempfile.TemporaryDirectory() as tmp:
            raster = os.path.join(tmp, "mask.tif")
            with rasterio.open(
                raster,
                "w",
                driver="GTiff",
                height=64,
                width=64,
                count=1,
                dtype="uint8",
                crs=crs,
                transform=transform,
            ) as dst:
                dst.write(mask, 1)
            output = os.path.join(tmp, "water.geojson")
            gdf = _vectorize_mask(
                raster,
                output,
                min_size=min_size,
                smooth=False,
                smooth_iterations=0,
                overwrite=True,
                verbose=False,
            )
            with open(output) as vector_file:
                self.assertEqual(len(json.load(vector_file)["features"]), len(gdf))
            return gdf

    def test_min_size_is_in_pixels_for_geographic_crs(self):
        """A 1-pixel blob is dropped and a ``min_size``-pixel blob is kept."""
        gdf = self._vectorize(
            "EPSG:4326", from_origin(-84.0, 36.0, 0.0001, 0.0001), min_size=50
        )
        self.assertEqual(len(gdf), 1)

    def test_all_blobs_below_min_size_returns_empty(self):
        """Filtering out every blob returns an empty GeoDataFrame."""
        gdf = self._vectorize(
            "EPSG:4326", from_origin(-84.0, 36.0, 0.0001, 0.0001), min_size=51
        )
        self.assertEqual(len(gdf), 0)

    def test_min_size_is_in_pixels_for_projected_crs(self):
        """Projected rasters keep the same pixel-count behaviour."""
        gdf = self._vectorize(
            "EPSG:32617", from_origin(500000.0, 4000000.0, 10.0, 10.0), min_size=50
        )
        self.assertEqual(len(gdf), 1)

    def test_min_size_is_in_pixels_for_rotated_raster(self):
        """Rotation preserves pixel area and the size filter."""
        transform = from_origin(-84.0, 36.0, 0.0001, 0.0001) * Affine.rotation(45)
        gdf = self._vectorize("EPSG:4326", transform, min_size=51)
        self.assertTrue(gdf.empty)


if __name__ == "__main__":
    unittest.main()
