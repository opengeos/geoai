"""Offline unit tests for geoai.tools.spectral."""

from __future__ import annotations

import importlib
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import rasterio
from rasterio.transform import from_origin


def _write_multiband_tif(
    path: Path,
    arr: np.ndarray,
    *,
    nodata: float | None = -9999.0,
    crs: str = "EPSG:32610",
    transform=None,
) -> None:
    if transform is None:
        transform = from_origin(500000.0, 4000000.0, 10.0, 10.0)
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        height=arr.shape[1],
        width=arr.shape[2],
        count=arr.shape[0],
        dtype=arr.dtype,
        nodata=nodata,
        crs=crs,
        transform=transform,
    ) as dst:
        dst.write(arr)


class TestSpectralLazyImports(unittest.TestCase):
    """Verify PEP 562 lazy export surface without eagerly loading heavy deps."""

    def test_lazy_import_does_not_load_scipy_torch_or_leafmap(self):
        saved_geoai = {
            k: sys.modules.pop(k) for k in list(sys.modules) if k.startswith("geoai")
        }
        saved_heavy = {
            k: sys.modules.pop(k)
            for k in list(sys.modules)
            if k in ("scipy", "torch", "leafmap")
            or k.startswith(("scipy.", "torch.", "leafmap."))
        }
        try:
            geoai = importlib.import_module("geoai")
            tools = importlib.import_module("geoai.tools")
            spectral = importlib.import_module("geoai.tools.spectral")
            for sym in (
                "SPECTRAL_DERIVATIVE_ORDERS",
                "DOS_METHODS",
                "savitzky_golay_smooth",
                "continuum_removal",
                "spectral_derivative",
                "dark_object_subtraction",
            ):
                self.assertIn(sym, geoai._LAZY_SYMBOL_MAP)
                self.assertIn(sym, tools._LAZY_IMPORTS)
                self.assertIs(getattr(geoai, sym), getattr(spectral, sym))
            for heavy in ("scipy", "torch", "leafmap"):
                self.assertNotIn(heavy, sys.modules)
        finally:
            for k, v in saved_geoai.items():
                sys.modules[k] = v
            for k, v in saved_heavy.items():
                sys.modules[k] = v


class TestSavitzkyGolaySmooth(unittest.TestCase):
    """Tests for savitzky_golay_smooth on arrays and GeoTIFFs."""

    def test_polynomial_fidelity_and_noise_reduction(self):
        from geoai.tools.spectral import savitzky_golay_smooth

        x = np.linspace(0.0, 2.0, 25)
        quad = 0.5 * x**2 - 0.3 * x + 1.2
        smoothed = savitzky_golay_smooth(quad, window_length=7, polyorder=2)
        np.testing.assert_allclose(smoothed, quad, atol=1e-12)

        rng = np.random.default_rng(42)
        noisy = quad + rng.normal(0.0, 0.05, size=quad.shape)
        denoised = savitzky_golay_smooth(noisy, window_length=7, polyorder=2)
        self.assertLess(np.std(denoised - quad), np.std(noisy - quad))

    def test_shapes_axis_and_nodata_isolation(self):
        from geoai.tools.spectral import savitzky_golay_smooth

        x = np.linspace(0.0, 1.0, 11)
        spec = x**2 + 0.2
        cube = np.broadcast_to(spec[:, None, None], (11, 2, 2)).copy()
        cube[3, 0, 1] = -9999.0
        cube[5, 1, 0] = np.nan

        out = savitzky_golay_smooth(cube, window_length=5, polyorder=2, nodata=-9999.0)
        self.assertEqual(out.shape, cube.shape)
        np.testing.assert_allclose(out[:, 0, 0], spec, atol=1e-12)
        np.testing.assert_allclose(out[:, 1, 1], spec, atol=1e-12)
        self.assertTrue(np.all(np.isnan(out[:, 0, 1])))
        self.assertTrue(np.all(np.isnan(out[:, 1, 0])))

        lib = np.stack([spec, spec * 2.0], axis=0)  # (2, 11)
        out_2d = savitzky_golay_smooth(lib, window_length=5, polyorder=2)
        np.testing.assert_allclose(out_2d, lib, atol=1e-12)

        out_ax0 = savitzky_golay_smooth(lib.T, window_length=5, polyorder=2, axis=0)
        np.testing.assert_allclose(out_ax0, lib.T, atol=1e-12)

    def test_windowed_vs_full_geotiff_parity_and_validation(self):
        from geoai.tools.spectral import savitzky_golay_smooth

        rng = np.random.default_rng(7)
        arr = rng.uniform(0.1, 0.9, size=(11, 32, 32)).astype(np.float32)
        arr[2, 5, 6] = -9999.0
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "src.tif"
            out_win = Path(tmp) / "win.tif"
            out_full = Path(tmp) / "full.tif"
            _write_multiband_tif(src, arr, nodata=-9999.0)

            savitzky_golay_smooth(
                src, out_win, window_length=7, polyorder=2, window_size=16
            )
            savitzky_golay_smooth(
                src, out_full, window_length=7, polyorder=2, window_size=None
            )
            with rasterio.open(out_win) as dw, rasterio.open(out_full) as df:
                w = dw.read()
                f = df.read()
                self.assertEqual(dw.crs, df.crs)
                self.assertTrue(np.isnan(dw.nodata))
                np.testing.assert_array_equal(w, f)
                self.assertTrue(np.all(np.isnan(w[:, 5, 6])))

        with self.assertRaises(ValueError):
            savitzky_golay_smooth(np.ones(9), window_length=4, polyorder=2)
        with self.assertRaises(ValueError):
            savitzky_golay_smooth(np.ones(5), window_length=7, polyorder=2)
        with self.assertRaises(ValueError):
            savitzky_golay_smooth(np.ones(9), window_length=5, polyorder=5)
        with self.assertRaises(ValueError):
            savitzky_golay_smooth(np.ones(9), window_length=5, deriv=-1)
        with self.assertRaises(ValueError):
            savitzky_golay_smooth(np.ones(9), window_length=5, delta=0.0)
        with self.assertRaises(ValueError):
            savitzky_golay_smooth(np.ones(9), window_length=5, mode="invalid")
        with self.assertRaises(ValueError):
            savitzky_golay_smooth(np.ones(9), output_path="unused.tif", window_length=5)

    def test_jpeg_ycbcr_uint8_input_writes_float32_deflate(self):
        from geoai.tools.spectral import (
            dark_object_subtraction,
            savitzky_golay_smooth,
        )

        arr = np.full((3, 16, 16), 120, dtype=np.uint8)
        arr[1, :, :] = 80
        arr[2, :, :] = 40
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "jpeg_src.tif"
            out_sg = Path(tmp) / "jpeg_sg.tif"
            out_dos = Path(tmp) / "jpeg_dos.tif"
            with rasterio.open(
                src,
                "w",
                driver="GTiff",
                height=16,
                width=16,
                count=3,
                dtype="uint8",
                compress="jpeg",
                photometric="ycbcr",
                crs="EPSG:32610",
                transform=from_origin(500000.0, 4000000.0, 10.0, 10.0),
            ) as dst:
                dst.write(arr)

            savitzky_golay_smooth(src, out_sg, window_length=3, polyorder=1)
            dark_object_subtraction(src, out_dos, method="min")
            for out_path in (out_sg, out_dos):
                with rasterio.open(out_path) as ds:
                    self.assertEqual(ds.dtypes, ("float32", "float32", "float32"))
                    self.assertEqual(ds.profile.get("compress"), "deflate")
                    self.assertNotEqual(ds.profile.get("photometric"), "ycbcr")
                    self.assertTrue(np.isnan(ds.nodata))
                    self.assertTrue(np.all(np.isfinite(ds.read())))

    def test_non_geotiff_inputs_and_band_descriptions(self):
        from rasterio.shutil import copy as rio_copy

        from geoai.tools import spectral

        rng = np.random.default_rng(11)
        arr = rng.integers(100, 3000, size=(5, 60, 70)).astype(np.uint16)
        names = tuple(f"{wl} nm" for wl in range(400, 900, 100))
        with tempfile.TemporaryDirectory() as tmp:
            tif = Path(tmp) / "src.tif"
            _write_multiband_tif(tif, arr, nodata=None)
            with rasterio.open(tif, "r+") as ds:
                ds.descriptions = names
            sources = [tif, Path(tmp) / "src.vrt"]
            rio_copy(tif, sources[1], driver="VRT")
            with rasterio.Env() as env:
                has_jp2 = "JP2OpenJPEG" in env.drivers()
            if has_jp2:
                # GeoTIFF rejects block sizes that are not a multiple of 16.
                sources.append(Path(tmp) / "src.jp2")
                rio_copy(
                    tif,
                    sources[2],
                    driver="JP2OpenJPEG",
                    QUALITY=100,
                    REVERSIBLE="YES",
                    BLOCKXSIZE=50,
                    BLOCKYSIZE=50,
                )

            for src in sources:
                for name in (
                    "savitzky_golay_smooth",
                    "continuum_removal",
                    "spectral_derivative",
                    "dark_object_subtraction",
                ):
                    with self.subTest(src=src.name, function=name):
                        kwargs = {"window_length": 5} if "golay" in name else {}
                        out = Path(tmp) / f"{name}.tif"
                        # output_path is the second positional argument everywhere
                        getattr(spectral, name)(src, out, **kwargs)
                        expected = getattr(spectral, name)(arr, **kwargs)
                        with rasterio.open(out) as ds:
                            self.assertEqual(ds.driver, "GTiff")
                            self.assertEqual(ds.crs.to_epsg(), 32610)
                            np.testing.assert_allclose(ds.read(), expected, rtol=1e-5)
                            if src == tif:
                                self.assertEqual(ds.descriptions, names)

    def test_gcp_georeference_and_conflicting_nodata(self):
        from rasterio.control import GroundControlPoint

        from geoai.tools.spectral import spectral_derivative

        gcps = [
            GroundControlPoint(row=r, col=c, x=-120.0 + c / 100, y=40.0 - r / 100)
            for r, c in ((0, 0), (0, 8), (8, 0), (8, 8))
        ]
        arr = np.random.default_rng(5).uniform(0.1, 0.9, (3, 8, 8)).astype(np.float32)
        with tempfile.TemporaryDirectory() as tmp:
            src, out = Path(tmp) / "gcp.tif", Path(tmp) / "out.tif"
            with rasterio.open(
                src,
                "w",
                driver="GTiff",
                height=8,
                width=8,
                count=3,
                dtype="float32",
                nodata=-9999.0,
                gcps=gcps,
                crs="EPSG:4326",
            ) as dst:
                dst.write(arr)
            with self.assertLogs("geoai.tools.spectral", level="WARNING"):
                spectral_derivative(src, out, nodata=0.0)
            with rasterio.open(out) as ds:
                out_gcps, out_crs = ds.gcps
                self.assertEqual(out_crs.to_epsg(), 4326)
                self.assertEqual(
                    [(g.row, g.col, g.x, g.y) for g in out_gcps],
                    [(g.row, g.col, g.x, g.y) for g in gcps],
                )

    def test_matching_float32_nodata_does_not_warn_and_rpcs_are_kept(self):
        from rasterio.rpc import RPC

        from geoai.tools.spectral import spectral_derivative

        coeff = [1.0] + [0.0] * 19
        rpcs = RPC(
            height_off=100.0,
            height_scale=500.0,
            lat_off=40.0,
            lat_scale=0.1,
            line_den_coeff=coeff,
            line_num_coeff=coeff,
            line_off=4.0,
            line_scale=4.0,
            long_off=-120.0,
            long_scale=0.1,
            samp_den_coeff=coeff,
            samp_num_coeff=coeff,
            samp_off=4.0,
            samp_scale=4.0,
        )
        with tempfile.TemporaryDirectory() as tmp:
            src, out = Path(tmp) / "rpc.tif", Path(tmp) / "out.tif"
            _write_multiband_tif(src, np.ones((3, 8, 8), np.float32), nodata=0.1)
            with rasterio.open(src, "r+") as ds:
                ds.rpcs = rpcs
            with self.assertNoLogs("geoai.tools.spectral", level="WARNING"):
                spectral_derivative(src, out, nodata=0.1)
            with rasterio.open(src) as ds_in, rasterio.open(out) as ds_out:
                self.assertIsNotNone(ds_out.rpcs)
                self.assertEqual(ds_out.rpcs.to_dict(), ds_in.rpcs.to_dict())

    def test_dos_sampling_is_unbiased_and_falls_back_when_empty(self):
        from unittest.mock import patch

        from rasterio.windows import Window

        from geoai.tools.spectral import _sample_mask, dark_object_subtraction

        # 10946 with stride 11 locks a multiplicative hash onto a few columns.
        for width, stride in ((10946, 11), (10980, 10), (4096, 16)):
            with self.subTest(width=width, stride=stride):
                mask = _sample_mask(Window(0, 0, width, 500), width, stride)
                self.assertTrue(mask.any(axis=0).all())
                self.assertAlmostEqual(float(mask.mean()) * stride, 1.0, delta=0.02)
                part = _sample_mask(Window(300, 200, 64, 32), width, stride)
                np.testing.assert_array_equal(part, mask[200:232, 300:364])

        # The only pixel above min_value is not sampled, so the minimum is used.
        mask = _sample_mask(Window(0, 0, 8, 6), 8, 2)
        row, col = np.argwhere(~mask)[0]
        arr = np.zeros((1, 6, 8), dtype=np.float32)
        arr[0, row, col] = 0.2
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "empty.tif"
            _write_multiband_tif(src, arr, nodata=None)
            with patch("geoai.tools.spectral._MAX_EXACT_DOS_SAMPLES", 24):
                for window_size in (None, 3):
                    _, haze = dark_object_subtraction(
                        src, window_size=window_size, return_haze=True
                    )
                    np.testing.assert_allclose(haze, [0.2], atol=1e-6)


class TestContinuumRemoval(unittest.TestCase):
    """Tests for continuum_removal via Andrew's monotone chain."""

    def test_absorption_depth_and_non_uniform_wavelengths(self):
        from geoai.tools.spectral import continuum_removal

        wl = np.array([2000.0, 2100.0, 2150.0, 2200.0, 2300.0])
        spec = np.array([0.8, 0.8, 0.6, 0.4, 0.8])
        cr = continuum_removal(spec, wavelengths=wl)
        np.testing.assert_allclose(cr[[0, 1, 4]], [1.0, 1.0, 1.0], atol=1e-12)
        np.testing.assert_allclose(cr[2], 0.75, atol=1e-12)
        np.testing.assert_allclose(cr[3], 0.5, atol=1e-12)

        # Flat and all-zero spectra stay well-behaved (no Qhull errors)
        np.testing.assert_allclose(continuum_removal(np.full(5, 0.4)), 1.0, atol=1e-12)
        np.testing.assert_allclose(continuum_removal(np.zeros(5)), 1.0, atol=1e-12)

        # Non-uniform asymmetric absorption check
        wl_nu = np.array([1000.0, 1100.0, 1400.0])
        spec_nu = np.array([1.0, 0.7, 2.0])
        # Linear hull at 1100: 1.0 + (100/400) * 1.0 = 1.25 -> 0.7 / 1.25 = 0.56
        cr_nu = continuum_removal(spec_nu, wavelengths=wl_nu)
        np.testing.assert_allclose(cr_nu, [1.0, 0.56, 1.0], atol=1e-12)

        # Tiny (<= 1e-12) spectrum must be scale-invariant; negative hull must divide cleanly
        tiny = np.array([1e-13, 5e-14, 1e-13])
        cr_tiny = continuum_removal(tiny)
        cr_scaled = continuum_removal(tiny * 1e10)
        np.testing.assert_allclose(cr_tiny, [1.0, 0.5, 1.0], atol=1e-12)
        np.testing.assert_allclose(cr_tiny, cr_scaled, atol=1e-12)

        neg = np.array([-0.2, -0.5, -0.2])
        cr_neg = continuum_removal(neg)
        np.testing.assert_allclose(cr_neg, [1.0, 2.5, 1.0], atol=1e-12)

    def test_geotiff_windowed_parity_and_validation(self):
        from geoai.tools.spectral import continuum_removal

        wl = np.array([450.0, 550.0, 650.0, 750.0, 850.0])
        rng = np.random.default_rng(3)
        arr = rng.uniform(0.2, 0.9, size=(5, 24, 24)).astype(np.float32)
        arr[1, 3, 4] = -9999.0
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "cr_src.tif"
            out_win = Path(tmp) / "cr_win.tif"
            out_full = Path(tmp) / "cr_full.tif"
            _write_multiband_tif(src, arr, nodata=-9999.0)
            continuum_removal(src, wavelengths=wl, output_path=out_win, window_size=16)
            continuum_removal(
                src, wavelengths=wl, output_path=out_full, window_size=None
            )
            with rasterio.open(out_win) as dw, rasterio.open(out_full) as df:
                self.assertTrue(np.isnan(dw.nodata))
                np.testing.assert_array_equal(dw.read(), df.read())
                self.assertTrue(np.all(np.isnan(dw.read()[:, 3, 4])))

        with self.assertRaises(ValueError):
            continuum_removal(np.array([1.0, 2.0]))
        with self.assertRaises(ValueError):
            continuum_removal(np.ones(4), wavelengths=[500.0, 500.0, 600.0, 700.0])
        with self.assertRaises(ValueError):
            continuum_removal(np.ones(4), wavelengths=[400.0, 500.0, 600.0])


class TestSpectralDerivative(unittest.TestCase):
    """Tests for 1st- and 2nd-order spectral derivatives."""

    def test_exact_uniform_and_non_uniform_derivatives(self):
        from geoai.tools.spectral import spectral_derivative

        wl_nu = np.array([400.0, 420.0, 455.0, 510.0, 590.0])
        linear = 0.03 * wl_nu + 1.5
        d1 = spectral_derivative(linear, order=1, wavelengths=wl_nu)
        np.testing.assert_allclose(d1, 0.03, atol=1e-12)

        quad = 2.0e-4 * wl_nu**2 - 0.05 * wl_nu + 3.0
        d1_q = spectral_derivative(quad, order=1, wavelengths=wl_nu)
        np.testing.assert_allclose(d1_q, 4.0e-4 * wl_nu - 0.05, atol=1e-12)
        d2_q = spectral_derivative(quad, order=2, wavelengths=wl_nu)
        np.testing.assert_allclose(d2_q, 4.0e-4, atol=1e-12)

    def test_shapes_nodata_geotiff_parity_and_validation(self):
        from geoai.tools.spectral import spectral_derivative

        wl = np.linspace(400.0, 800.0, 5)
        cube = np.broadcast_to((0.02 * wl)[:, None, None], (5, 20, 20)).astype(
            np.float32
        )
        cube = cube.copy()
        cube[0, 2, 2] = -9999.0
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "d_src.tif"
            out_win = Path(tmp) / "d_win.tif"
            out_full = Path(tmp) / "d_full.tif"
            _write_multiband_tif(src, cube, nodata=-9999.0)
            spectral_derivative(
                src, order=1, wavelengths=wl, output_path=out_win, window_size=16
            )
            spectral_derivative(
                src, order=1, wavelengths=wl, output_path=out_full, window_size=None
            )
            with rasterio.open(out_win) as dw, rasterio.open(out_full) as df:
                w = dw.read()
                self.assertTrue(np.isnan(dw.nodata))
                np.testing.assert_array_equal(w, df.read())
                np.testing.assert_allclose(w[:, 0, 0], 0.02, atol=1e-6)
                self.assertTrue(np.all(np.isnan(w[:, 2, 2])))

        with self.assertRaises(ValueError):
            spectral_derivative(np.ones(5), order=3)
        with self.assertRaises(ValueError):
            spectral_derivative(np.ones(5), order=True)
        with self.assertRaises(ValueError):
            spectral_derivative(np.ones(2), order=2)


class TestDarkObjectSubtraction(unittest.TestCase):
    """Tests for DOS1 haze correction and two-pass windowed parity."""

    def test_min_percentile_explicit_haze_and_clip(self):
        from geoai.tools.spectral import dark_object_subtraction

        true_refl = np.array(
            [
                [[0.0, 0.0, 0.1], [0.2, 0.3, 0.4]],
                [[0.0, 0.0, 0.15], [0.25, 0.35, 0.45]],
            ],
            dtype=np.float64,
        )
        haze_true = np.array([0.08, 0.12])
        scene = true_refl + haze_true[:, None, None]
        # Zero-padded border pixel must be ignored when min_value=0.0
        scene[:, 0, 0] = 0.0

        corr_min, est_min = dark_object_subtraction(
            scene, method="min", min_value=0.0, return_haze=True
        )
        np.testing.assert_allclose(est_min, haze_true, atol=1e-12)
        np.testing.assert_allclose(corr_min[:, 0, 1:], true_refl[:, 0, 1:], atol=1e-12)
        self.assertTrue(np.all(corr_min[:, 0, 0] == 0.0))

        # Explicit haze_values and clip_min=None preserves negative values
        corr_neg = dark_object_subtraction(scene, haze_values=[0.2, 0.3], clip_min=None)
        self.assertLess(float(corr_neg[0, 0, 0]), 0.0)

        # Percentile mode returns expected 0th percentile == min
        _, est_p0 = dark_object_subtraction(
            scene, method="percentile", percentile=0.0, min_value=0.0, return_haze=True
        )
        np.testing.assert_allclose(est_p0, est_min, atol=1e-12)

    def test_two_pass_windowed_vs_full_scene_zero_seam(self):
        from geoai.tools.spectral import dark_object_subtraction

        # Strong cross-window gradient ensures per-window stats would produce seams.
        yy, xx = np.mgrid[0:32, 0:32].astype(np.float32)
        b0 = 0.05 + 0.01 * xx + 0.005 * yy
        b1 = 0.15 + 0.008 * xx + 0.012 * yy
        arr = np.stack([b0, b1], axis=0)
        arr[0, 0, 0] = -9999.0
        arr[1, 31, 31] = -9999.0

        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "dos_src.tif"
            out_win = Path(tmp) / "dos_win.tif"
            out_full = Path(tmp) / "dos_full.tif"
            _write_multiband_tif(src, arr, nodata=-9999.0)

            for method in ("min", "percentile"):
                with self.subTest(method=method):
                    _, h_win = dark_object_subtraction(
                        src,
                        out_win,
                        method=method,
                        percentile=2.0,
                        window_size=16,
                        return_haze=True,
                    )
                    _, h_full = dark_object_subtraction(
                        src,
                        out_full,
                        method=method,
                        percentile=2.0,
                        window_size=None,
                        return_haze=True,
                    )
                    np.testing.assert_allclose(h_win, h_full, atol=1e-12)
                    with rasterio.open(out_win) as dw, rasterio.open(out_full) as df:
                        w = dw.read()
                        f = df.read()
                        self.assertTrue(np.isnan(dw.nodata))
                        np.testing.assert_array_equal(np.isnan(w), np.isnan(f))
                        valid = ~np.isnan(w)
                        self.assertEqual(
                            float(np.max(np.abs(w[valid] - f[valid]))), 0.0
                        )
                        self.assertTrue(np.isnan(w[0, 0, 0]))
                        self.assertTrue(np.isnan(w[1, 31, 31]))

        with self.assertRaises(ValueError):
            dark_object_subtraction(np.ones((2, 4, 4)), method="median")
        with self.assertRaises(ValueError):
            dark_object_subtraction(np.ones((2, 4, 4)), percentile=105.0)
        with self.assertRaises(ValueError):
            dark_object_subtraction(np.ones((2, 4, 4)), haze_values=[0.1])
        with self.assertRaises(ValueError):
            dark_object_subtraction(np.ones((2, 4, 4)), output_path="unused.tif")

    def test_nodata_zero_does_not_mask_valid_zeros(self):
        from geoai.tools.spectral import dark_object_subtraction, spectral_derivative

        arr = np.array([[[0, 1, 2], [2, 2, 2]]], dtype=np.uint8)
        const_cube = np.full((3, 2, 2), 5, dtype=np.uint8)
        const_cube[:, 0, 0] = 0
        with tempfile.TemporaryDirectory() as tmp:
            src_dos = Path(tmp) / "zero_dos.tif"
            out_dos = Path(tmp) / "zero_dos_out.tif"
            src_der = Path(tmp) / "zero_der.tif"
            out_der = Path(tmp) / "zero_der_out.tif"
            _write_multiband_tif(src_dos, arr, nodata=0)
            _write_multiband_tif(src_der, const_cube, nodata=0)

            dark_object_subtraction(src_dos, out_dos, method="min", min_value=0.0)
            with rasterio.open(out_dos) as ds:
                self.assertTrue(np.isnan(ds.nodata))
                masked = ds.read(masked=True)
                self.assertTrue(bool(masked.mask[0, 0, 0]))
                self.assertTrue(np.isnan(masked.data[0, 0, 0]))
                self.assertFalse(bool(masked.mask[0, 0, 1]))
                self.assertEqual(float(masked.data[0, 0, 1]), 0.0)
                self.assertEqual(float(masked.data[0, 0, 2]), 1.0)

            spectral_derivative(src_der, order=1, output_path=out_der)
            with rasterio.open(out_der) as ds:
                self.assertTrue(np.isnan(ds.nodata))
                masked = ds.read(masked=True)
                self.assertTrue(bool(np.all(masked.mask[:, 0, 0])))
                self.assertFalse(bool(np.any(masked.mask[:, 0, 1])))
                np.testing.assert_array_equal(masked.data[:, 0, 1], 0.0)

    def test_dos_sampling_window_independence_copy_and_float32_nodata(self):
        from unittest.mock import patch

        from geoai.tools.spectral import dark_object_subtraction

        arr_small = np.arange(1, 26, dtype=np.float32).reshape(1, 5, 5)
        arr_masked = np.arange(98, dtype=np.float32).reshape(2, 7, 7)
        arr_masked[0, 1, 2] = 0.0
        arr_masked[1, 3, 4] = -9999.0

        with tempfile.TemporaryDirectory() as tmp:
            src1 = Path(tmp) / "samp1.tif"
            src2 = Path(tmp) / "samp2.tif"
            _write_multiband_tif(src1, arr_small, nodata=-9999.0)
            _write_multiband_tif(src2, arr_masked, nodata=-9999.0)

            real_concat = np.concatenate
            seen_owned: list[bool] = []

            def _spy_concat(seq, *args, **kwargs):
                for item in seq:
                    if isinstance(item, np.ndarray) and item.dtype == np.float64:
                        seen_owned.append(item.base is None)
                return real_concat(seq, *args, **kwargs)

            with (
                patch("geoai.tools.spectral._MAX_EXACT_DOS_SAMPLES", 12),
                patch("numpy.concatenate", side_effect=_spy_concat),
            ):
                for src_path in (src1, src2):
                    res_full, h_full = dark_object_subtraction(
                        src_path,
                        method="percentile",
                        percentile=50.0,
                        window_size=None,
                        return_haze=True,
                    )
                    for ws in (3, 2):
                        res_win, h_win = dark_object_subtraction(
                            src_path,
                            method="percentile",
                            percentile=50.0,
                            window_size=ws,
                            return_haze=True,
                        )
                        np.testing.assert_allclose(h_win, h_full, atol=1e-12)
                        valid = ~np.isnan(res_win)
                        np.testing.assert_array_equal(
                            np.isnan(res_win), np.isnan(res_full)
                        )
                        self.assertEqual(
                            float(np.max(np.abs(res_win[valid] - res_full[valid]))),
                            0.0,
                        )

            self.assertTrue(seen_owned)
            self.assertTrue(all(seen_owned))

        # Native-dtype float32 explicit nodata sentinel matching
        f32_arr = np.array([[[0.1, 1.0, 2.0]]], dtype=np.float32)
        _, h_f32 = dark_object_subtraction(
            f32_arr, method="min", min_value=None, nodata=0.1, return_haze=True
        )
        np.testing.assert_allclose(h_f32, [1.0], atol=1e-6)

    def test_dos_exact_uint64_nodata_and_empty_sample_fallback(self):
        from unittest.mock import patch

        from geoai.tools.spectral import dark_object_subtraction

        u64_arr = np.array([[[2**53, 2**53 + 1, 2**53 + 2]]], dtype=np.uint64)
        res_u64 = dark_object_subtraction(
            u64_arr,
            haze_values=[0.0],
            nodata=2**53 + 1,
            clip_min=None,
        )
        self.assertEqual(np.isnan(res_u64)[0, 0].tolist(), [False, True, False])

        # Even-width single-band scene sampled with stride=2.
        even_arr = np.zeros((1, 6, 8), dtype=np.float32)
        even_arr[:, :, 1::2] = 0.2
        with tempfile.TemporaryDirectory() as tmp:
            src_even = Path(tmp) / "even_stride.tif"
            _write_multiband_tif(src_even, even_arr, nodata=None)
            with patch("geoai.tools.spectral._MAX_EXACT_DOS_SAMPLES", 24):
                res_full, h_full = dark_object_subtraction(
                    src_even,
                    method="percentile",
                    percentile=1.0,
                    min_value=0.0,
                    window_size=None,
                    return_haze=True,
                )
                res_win, h_win = dark_object_subtraction(
                    src_even,
                    method="percentile",
                    percentile=1.0,
                    min_value=0.0,
                    window_size=3,
                    return_haze=True,
                )
            np.testing.assert_allclose(h_full, [0.2], atol=1e-6)
            np.testing.assert_allclose(h_win, h_full, atol=1e-12)
            np.testing.assert_allclose(res_win, res_full, atol=1e-12)
            np.testing.assert_allclose(res_win[:, :, 1::2], 0.0, atol=1e-6)


if __name__ == "__main__":
    unittest.main()
