#!/usr/bin/env python

"""Tests for `geoai.cli` module."""

import json
import os
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import rasterio
from click.testing import CliRunner
from rasterio.transform import from_origin

from geoai.cli import main

from .test_fixtures import get_test_data_paths


class TestCLI(unittest.TestCase):
    """Tests for CLI commands."""

    def setUp(self):
        """Set up test fixtures."""
        self.runner = CliRunner()
        self.test_paths = get_test_data_paths()

    def test_main_help(self):
        """Test that main --help runs successfully."""
        result = self.runner.invoke(main, ["--help"])
        self.assertEqual(result.exit_code, 0)
        self.assertIn("GeoAI", result.output)

    def test_main_version(self):
        """Test that main --version runs successfully."""
        result = self.runner.invoke(main, ["--version"])
        self.assertEqual(result.exit_code, 0)

    def test_info_help(self):
        """Test that info --help runs successfully."""
        result = self.runner.invoke(main, ["info", "--help"])
        self.assertEqual(result.exit_code, 0)
        self.assertIn("FILEPATH", result.output)

    def test_info_raster(self):
        """Test info command with a raster file."""
        result = self.runner.invoke(main, ["info", self.test_paths["test_raster_rgb"]])
        self.assertEqual(result.exit_code, 0)

    def test_info_vector(self):
        """Test info command with a vector file."""
        result = self.runner.invoke(main, ["info", self.test_paths["test_polygons"]])
        self.assertEqual(result.exit_code, 0)

    def test_info_nonexistent_file(self):
        """Test info command with a nonexistent file."""
        result = self.runner.invoke(main, ["info", "/nonexistent/file.tif"])
        self.assertNotEqual(result.exit_code, 0)

    def test_download_help(self):
        """Test that download --help runs successfully."""
        result = self.runner.invoke(main, ["download", "--help"])
        self.assertEqual(result.exit_code, 0)
        self.assertIn("--bbox", result.output)

    def test_download_invalid_bbox(self):
        """Test download command with invalid bbox."""
        result = self.runner.invoke(
            main, ["download", "naip", "--bbox", "invalid", "--output", "/tmp/out.tif"]
        )
        self.assertNotEqual(result.exit_code, 0)
        self.assertIn("Error", result.output)

    def test_download_naip_nothing_downloaded(self):
        """Test download naip fails when no imagery is downloaded."""
        with patch("geoai.download.download_naip", return_value=[]):
            result = self.runner.invoke(
                main,
                [
                    "download",
                    "naip",
                    "--bbox",
                    "-117.6,47.6,-117.5,47.7",
                    "--output",
                    "naip_out",
                ],
            )
        self.assertEqual(result.exit_code, 1)
        self.assertIn("No NAIP imagery was downloaded", result.output)
        self.assertNotIn("Downloaded:", result.output)

    def _write_pansharpen_pair(self, tmpdir):
        rng = np.random.default_rng(7)
        ms = rng.uniform(0.1, 0.8, size=(4, 12, 12)).astype(np.float32)
        ms_up = np.repeat(np.repeat(ms, 2, axis=1), 2, axis=2)
        pan = np.mean(ms_up[:3], axis=0).astype(np.float32)
        ms_path = os.path.join(tmpdir, "ms.tif")
        pan_path = os.path.join(tmpdir, "pan.tif")
        ref_path = os.path.join(tmpdir, "ref.tif")
        for path, arr, res in (
            (ms_path, ms, 20.0),
            (pan_path, pan[None, ...], 10.0),
            (ref_path, ms_up, 10.0),
        ):
            with rasterio.open(
                path,
                "w",
                driver="GTiff",
                height=arr.shape[1],
                width=arr.shape[2],
                count=arr.shape[0],
                dtype=arr.dtype,
                crs="EPSG:32648",
                transform=from_origin(500000.0, 2300000.0, res, res),
            ) as dst:
                dst.write(arr)
        return ms_path, pan_path, ref_path

    def test_raster_pansharpen_and_eval_help(self):
        """Test help output for pansharpen CLI subcommands."""
        r1 = self.runner.invoke(main, ["raster", "pansharpen", "--help"])
        self.assertEqual(r1.exit_code, 0)
        self.assertIn("--pan", r1.output)
        self.assertIn("--method", r1.output)
        r2 = self.runner.invoke(main, ["raster", "pansharpen-eval", "--help"])
        self.assertEqual(r2.exit_code, 0)
        self.assertIn("--reference", r2.output)
        self.assertIn("--resolution-ratio", r2.output)

    def test_raster_pansharpen_and_eval_end_to_end(self):
        """Test end-to-end pansharpen and pansharpen-eval with --json."""
        with tempfile.TemporaryDirectory() as tmpdir:
            ms_path, pan_path, ref_path = self._write_pansharpen_pair(tmpdir)
            out_tif = os.path.join(tmpdir, "fused.tif")
            out_json = os.path.join(tmpdir, "metrics.json")

            res = self.runner.invoke(
                main,
                [
                    "raster",
                    "pansharpen",
                    ms_path,
                    "--pan",
                    pan_path,
                    "--output",
                    out_tif,
                    "--method",
                    "gram_schmidt",
                    "--weights",
                    "landsat8_rgbn",
                    "--resampling",
                    "bilinear",
                    "--window-size",
                    "0",
                    "--clip-range",
                    "0.0,1.0",
                    "--json",
                ],
            )
            self.assertEqual(res.exit_code, 0, msg=res.output)
            payload = json.loads(res.output)
            self.assertEqual(payload["method"], "gram_schmidt")
            self.assertTrue(os.path.exists(out_tif))

            eval_res = self.runner.invoke(
                main,
                [
                    "raster",
                    "pansharpen-eval",
                    out_tif,
                    "--reference",
                    ref_path,
                    "--resolution-ratio",
                    "2.0",
                    "--data-range",
                    "1.0",
                    "--output",
                    out_json,
                    "--json",
                ],
            )
            self.assertEqual(eval_res.exit_code, 0, msg=eval_res.output)
            metrics = json.loads(eval_res.output)
            for key in ("sam", "ergas", "rmse", "psnr", "cc", "q_index", "ssim"):
                self.assertIn(key, metrics)
            self.assertTrue(os.path.exists(out_json))
            with open(out_json, encoding="utf-8") as fh:
                saved = json.load(fh)
            self.assertEqual(saved["valid_pixels"], 24 * 24)

    def test_raster_pansharpen_invalid_options_and_overwrite_guard(self):
        """Test option validation errors and input overwrite protection."""
        with tempfile.TemporaryDirectory() as tmpdir:
            ms_path, pan_path, _ = self._write_pansharpen_pair(tmpdir)
            out_tif = os.path.join(tmpdir, "out.tif")

            bad_clip = self.runner.invoke(
                main,
                [
                    "raster",
                    "pansharpen",
                    ms_path,
                    "--pan",
                    pan_path,
                    "-o",
                    out_tif,
                    "--clip-range",
                    "2.0,1.0",
                ],
            )
            self.assertNotEqual(bad_clip.exit_code, 0)

            bad_bands = self.runner.invoke(
                main,
                [
                    "raster",
                    "pansharpen",
                    ms_path,
                    "--pan",
                    pan_path,
                    "-o",
                    out_tif,
                    "--bands",
                    "0,2",
                ],
            )
            self.assertNotEqual(bad_bands.exit_code, 0)

            bad_weights = self.runner.invoke(
                main,
                [
                    "raster",
                    "pansharpen",
                    ms_path,
                    "--pan",
                    pan_path,
                    "-o",
                    out_tif,
                    "--weights",
                    "0,0,0,0",
                ],
            )
            self.assertNotEqual(bad_weights.exit_code, 0)

            overwrite = self.runner.invoke(
                main,
                [
                    "raster",
                    "pansharpen",
                    ms_path,
                    "--pan",
                    pan_path,
                    "-o",
                    ms_path,
                ],
            )
            self.assertNotEqual(overwrite.exit_code, 0)
            self.assertIn("overwrite", overwrite.output)

    def test_raster_pansharpen_eval_hardlink_and_write_error(self):
        """Test hard-link overwrite guard and clean report write error exit."""
        with tempfile.TemporaryDirectory() as tmpdir:
            ms_path, _, ref_path = self._write_pansharpen_pair(tmpdir)
            hardlink_path = os.path.join(tmpdir, "ref_hardlink.json")
            try:
                os.link(ref_path, hardlink_path)
            except OSError:
                self.skipTest("Hard links are not supported on this filesystem")

            res = self.runner.invoke(
                main,
                [
                    "raster",
                    "pansharpen-eval",
                    ref_path,
                    "--reference",
                    ref_path,
                    "-o",
                    hardlink_path,
                ],
            )
            self.assertEqual(res.exit_code, 1)
            self.assertIn("overwrite", res.output)

            # Unwritable destination directory path (existing directory as file)
            res_err = self.runner.invoke(
                main,
                [
                    "raster",
                    "pansharpen-eval",
                    ref_path,
                    "--reference",
                    ref_path,
                    "-o",
                    tmpdir,
                ],
            )
            self.assertEqual(res_err.exit_code, 1)
            self.assertIn("Error writing report", res_err.output)
            self.assertIsInstance(res_err.exception, SystemExit)
            # Ensure ref_path and ms_path were untouched.
            self.assertTrue(os.path.exists(ms_path))
            self.assertTrue(os.path.exists(ref_path))


if __name__ == "__main__":
    unittest.main()
