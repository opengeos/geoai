"""Offline unit tests for geoai.tools.pansharpen."""

from __future__ import annotations

import math
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

rasterio = pytest.importorskip("rasterio")
from rasterio.transform import from_origin
from scipy.ndimage import gaussian_filter

from geoai.tools.pansharpen import (
    PANSHARPEN_METHODS,
    SENSOR_WEIGHTS,
    evaluate_pansharpening,
    pansharpen_image,
)


def _write_tif(
    path,
    data: np.ndarray,
    *,
    crs: str = "EPSG:32648",
    origin=(500000.0, 1800000.0),
    res=(15.0, 15.0),
    nodata=None,
) -> str:
    arr = data[np.newaxis, :, :] if data.ndim == 2 else data
    transform = from_origin(origin[0], origin[1], res[0], res[1])
    profile = {
        "driver": "GTiff",
        "height": arr.shape[1],
        "width": arr.shape[2],
        "count": arr.shape[0],
        "dtype": str(arr.dtype),
        "crs": crs,
        "transform": transform,
        "nodata": nodata,
    }
    with rasterio.open(path, "w", **profile) as dst:
        dst.write(arr)
    return str(path)


def _make_synthetic_scene(h_pan: int = 64, w_pan: int = 64, ratio: int = 2):
    """Create a realistic synthetic HR MS ground truth + degraded MS + PAN."""
    y, x = np.mgrid[0:h_pan, 0:w_pan].astype(np.float64)
    red = 0.25 + 0.18 * np.sin(x / 8.0) + 0.10 * np.cos(y / 11.0)
    green = 0.35 + 0.14 * np.sin(x / 8.0 + 0.4) + 0.08 * np.cos(y / 7.0)
    blue = 0.20 + 0.07 * np.cos(x / 12.0) + 0.05 * np.sin(y / 10.0)
    nir = 0.55 + 0.16 * np.cos(y / 9.0) - 0.08 * np.sin(x / 12.0)

    blocks = ((x >= 10) & (x < 24) & (y >= 10) & (y < 24)) | (
        (x >= 34) & (x < 52) & (y >= 28) & (y < 46)
    )
    red[blocks], green[blocks], blue[blocks], nir[blocks] = 0.78, 0.74, 0.70, 0.32

    road = np.abs(y - (0.7 * x + 8.0)) < 1.5
    red[road], green[road], blue[road], nir[road] = 0.85, 0.83, 0.80, 0.40

    river = (y > 46 + 4.0 * np.sin(x / 7.0)) & (y < 54 + 4.0 * np.sin(x / 7.0))
    red[river], green[river], blue[river], nir[river] = 0.06, 0.14, 0.22, 0.03

    hr_ms = np.stack([red, green, blue, nir], axis=0).astype(np.float32)
    # Visible PAN (matches Landsat 8/9: red + green + small blue, no NIR)
    pan = (0.45 * hr_ms[0] + 0.45 * hr_ms[1] + 0.10 * hr_ms[2]).astype(np.float32)

    lr_ms = np.stack(
        [
            gaussian_filter(hr_ms[b], sigma=0.8 * ratio)[::ratio, ::ratio]
            for b in range(4)
        ],
        axis=0,
    ).astype(np.float32)
    return hr_ms, lr_ms, pan


def test_lazy_exports_and_scope():
    """Exports remain lazy, avoid heavy deps, and expose the agreed PR scope."""
    import geoai
    import geoai.tools

    assert PANSHARPEN_METHODS == ("brovey", "ihs", "pca", "gram_schmidt")
    assert "hpf" not in PANSHARPEN_METHODS
    assert geoai.pansharpen_image is pansharpen_image
    assert geoai.tools.pansharpen_image is pansharpen_image
    assert callable(geoai.pansharpen_image)
    assert geoai.evaluate_pansharpening is evaluate_pansharpening
    assert "pansharpen_image" in geoai.tools.__all__
    assert "evaluate_pansharpening" in geoai.tools.__all__
    assert "SENSOR_WEIGHTS" in geoai.tools.__all__

    # Verify Landsat 8/9 presets reflect ~0.50-0.68 um (zero NIR weight)
    assert SENSOR_WEIGHTS["landsat8_rgbn"][3] == 0.0
    assert SENSOR_WEIGHTS["landsat9_rgbn"][3] == 0.0
    assert SENSOR_WEIGHTS["landsat8_bgrn"][3] == 0.0
    assert sum(SENSOR_WEIGHTS["landsat8_rgb"]) == pytest.approx(1.0)

    repo_root = str(Path(__file__).resolve().parent.parent)
    env = os.environ.copy()
    existing_pp = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = (
        f"{repo_root}{os.pathsep}{existing_pp}" if existing_pp else repo_root
    )
    code = (
        "import sys; "
        "import geoai.tools.pansharpen as p; "
        "assert hasattr(p, 'pansharpen_image'); "
        "assert 'scipy' not in sys.modules"
    )
    res = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    assert res.returncode == 0, res.stderr


@pytest.mark.parametrize("method", PANSHARPEN_METHODS)
def test_windowed_matches_full_scene_without_seams(tmp_path, method):
    """Two-pass windowed processing matches single-pass output across all methods."""
    hr_ms, lr_ms, pan = _make_synthetic_scene(64, 64, ratio=2)
    # Introduce a deliberate cross-window intensity gradient so per-window stats would seam
    ramp = np.linspace(0.7, 1.3, 64, dtype=np.float32)[np.newaxis, :]
    pan = np.clip(pan * ramp, 0.01, 0.99)
    # Add NoData pixels touching a window boundary
    lr_ms[:, 7, 7] = -9999.0
    pan[16, 15] = -9999.0

    ms_path = _write_tif(tmp_path / "ms.tif", lr_ms, res=(30.0, 30.0), nodata=-9999.0)
    pan_path = _write_tif(tmp_path / "pan.tif", pan, res=(15.0, 15.0), nodata=-9999.0)

    sel_bands = [1, 2, 3] if method == "ihs" else None
    w_preset = "landsat8_rgb" if method == "ihs" else "landsat8_rgbn"

    out_full = tmp_path / f"full_{method}.tif"
    out_win = tmp_path / f"win_{method}.tif"

    pansharpen_image(
        ms_path,
        pan_path,
        out_full,
        method=method,
        bands=sel_bands,
        weights=w_preset,
        window_size=None,
        clip_range=(0.0, 1.0),
    )
    pansharpen_image(
        ms_path,
        pan_path,
        out_win,
        method=method,
        bands=sel_bands,
        weights=w_preset,
        window_size=16,
        clip_range=(0.0, 1.0),
    )

    with rasterio.open(out_full) as f_src, rasterio.open(out_win) as w_src:
        a_full = f_src.read()
        a_win = w_src.read()
        assert a_full.shape == a_win.shape
        assert f_src.crs == w_src.crs
        assert f_src.transform == w_src.transform
        # Exact NoData agreement (NaN-safe for float outputs defaulting to NaN)
        if f_src.nodata is not None and math.isnan(float(f_src.nodata)):
            f_bad = np.isnan(a_full)
            w_bad = np.isnan(a_win)
        else:
            f_bad = a_full == f_src.nodata
            w_bad = a_win == w_src.nodata
        np.testing.assert_array_equal(f_bad, w_bad)
        valid = ~f_bad
        np.testing.assert_allclose(a_win[valid], a_full[valid], rtol=1e-5, atol=1e-5)


def test_geotransform_alignment_with_landsat_half_pixel_offset(tmp_path):
    """MS-to-PAN resampling honors geotransforms even with a 7.5 m corner offset."""
    y, x = np.mgrid[0:64, 0:64].astype(np.float64)
    # Create a sharp vertical step edge in world coordinates at x = 500000 + 32 * 15
    edge_world_x = 500000.0 + 480.0
    ms_xs = 500000.0 + (np.arange(32) + 0.5) * 30.0
    ms_band = np.where(ms_xs[np.newaxis, :] >= edge_world_x, 0.8, 0.2).astype(
        np.float32
    )
    ms_arr = np.broadcast_to(ms_band, (3, 32, 32)).copy()

    # Landsat-style PAN grid shifted by half a PAN pixel (-7.5 m, +7.5 m)
    pan_origin = (499992.5, 1800007.5)
    pan_xs = pan_origin[0] + (np.arange(64) + 0.5) * 15.0
    pan_band = np.where(pan_xs[np.newaxis, :] >= edge_world_x, 0.8, 0.2).astype(
        np.float32
    )
    pan_arr = np.broadcast_to(pan_band, (64, 64)).copy()

    ms_path = _write_tif(
        tmp_path / "ms_30m.tif", ms_arr, origin=(500000.0, 1800000.0), res=(30.0, 30.0)
    )
    pan_path = _write_tif(
        tmp_path / "pan_15m.tif", pan_arr, origin=pan_origin, res=(15.0, 15.0)
    )
    out_path = tmp_path / "fused_offset.tif"

    pansharpen_image(
        ms_path,
        pan_path,
        out_path,
        method="ihs",
        resampling="bilinear",
        clip_range=(0.0, 1.0),
    )

    with rasterio.open(out_path) as src:
        assert src.transform == from_origin(pan_origin[0], pan_origin[1], 15.0, 15.0)
        fused = src.read()
        # Compare fused intensity to ground-truth PAN edge placed by world coordinate
        assert np.mean(np.abs(fused[:, :, pan_xs < edge_world_x - 30.0] - 0.2)) < 0.02
        assert np.mean(np.abs(fused[:, :, pan_xs > edge_world_x + 30.0] - 0.8)) < 0.02
        # Overlap edge pixel should remain sharp and centered on world_x = 500480
        mid_left = np.mean(fused[0, 10:54, pan_xs < edge_world_x])
        mid_right = np.mean(fused[0, 10:54, pan_xs >= edge_world_x])
        assert mid_right - mid_left > 0.55


@pytest.mark.parametrize("method", PANSHARPEN_METHODS)
def test_wald_protocol_degrades_both_pan_and_ms(method):
    """Wald's protocol degrades BOTH PAN and MS by ratio, fuses, and compares to original MS."""
    _, orig_ms, orig_pan = _make_synthetic_scene(64, 64, ratio=2)
    ratio = 2
    # Degrade BOTH original MS (32x32 -> 16x16) and original PAN (64x64 -> 32x32)
    deg_ms = np.stack(
        [
            gaussian_filter(orig_ms[b], sigma=0.8 * ratio)[::ratio, ::ratio]
            for b in range(4)
        ],
        axis=0,
    ).astype(np.float32)
    deg_pan = gaussian_filter(orig_pan, sigma=0.8 * ratio)[::ratio, ::ratio].astype(
        np.float32
    )

    if method == "ihs":
        fused = pansharpen_image(
            deg_ms[:3],
            deg_pan,
            method="ihs",
            weights="landsat8_rgb",
            clip_range=(0.0, 1.0),
        )
        metrics = evaluate_pansharpening(
            fused, orig_ms[:3], resolution_ratio=float(ratio), data_range=1.0
        )
    else:
        fused = pansharpen_image(
            deg_ms,
            deg_pan,
            method=method,
            weights="landsat8_rgbn" if method != "pca" else None,
            clip_range=(0.0, 1.0),
        )
        metrics = evaluate_pansharpening(
            fused, orig_ms, resolution_ratio=float(ratio), data_range=1.0
        )

    assert fused.shape[1:] == orig_ms.shape[1:]
    assert metrics["valid_pixels"] == 32 * 32
    assert math.isfinite(metrics["sam"]) and metrics["sam"] < 15.0
    assert math.isfinite(metrics["ergas"]) and metrics["ergas"] < 30.0
    assert metrics["cc"] > 0.80


@pytest.mark.parametrize("flip_ms, flip_pan", [(True, False), (False, True)])
def test_south_up_rasters_match_north_up(tmp_path, flip_ms, flip_pan):
    """South-up inputs (positive e) fuse to the same pixels as north-up ones."""
    from affine import Affine

    _, lr_ms, pan = _make_synthetic_scene(32, 32, ratio=2)
    ms_path = _write_tif(tmp_path / "ms.tif", lr_ms, res=(30.0, 30.0))
    pan_path = _write_tif(tmp_path / "pan.tif", pan, res=(15.0, 15.0))
    expected = pansharpen_image(ms_path, pan_path, method="brovey")

    def _south_up(src_path: str, name: str) -> str:
        """Rewrite a north-up raster with its rows stored bottom to top."""
        with rasterio.open(src_path) as src:
            data, t, profile = src.read(), src.transform, src.profile
        profile["transform"] = Affine(t.a, 0, t.c, 0, -t.e, t.f + t.e * data.shape[1])
        with rasterio.open(tmp_path / name, "w", **profile) as dst:
            dst.write(data[:, ::-1])
        return str(tmp_path / name)

    fused = pansharpen_image(
        _south_up(ms_path, "ms_su.tif") if flip_ms else ms_path,
        _south_up(pan_path, "pan_su.tif") if flip_pan else pan_path,
        method="brovey",
    )
    if flip_pan:
        fused = fused[:, ::-1]
    np.testing.assert_allclose(fused, expected, rtol=1e-5, atol=1e-5)


def test_ihs_requires_exactly_three_bands_and_mentions_bands_arg(tmp_path):
    """IHS raises ValueError mentioning 'bands' unless exactly 3 bands are selected."""
    _, lr_ms, pan = _make_synthetic_scene(32, 32, ratio=2)

    with pytest.raises(ValueError, match="exactly 3 bands.*bands"):
        pansharpen_image(lr_ms, pan, method="ihs")

    ms_path = _write_tif(tmp_path / "ms4.tif", lr_ms, res=(30.0, 30.0))
    pan_path = _write_tif(tmp_path / "pan.tif", pan, res=(15.0, 15.0))
    with pytest.raises(ValueError, match="exactly 3 bands.*bands"):
        pansharpen_image(ms_path, pan_path, tmp_path / "bad.tif", method="ihs")

    # Explicitly selecting 3 bands succeeds
    out_ok = tmp_path / "ihs_ok.tif"
    pansharpen_image(
        ms_path, pan_path, out_ok, method="ihs", bands=[1, 2, 3], weights="landsat8_rgb"
    )
    with rasterio.open(out_ok) as src:
        assert src.count == 3


def test_integer_dtype_and_nodata_preservation(tmp_path):
    """Integer GeoTIFF outputs preserve dtype and propagate NoData strictly."""
    _, lr_ms, pan = _make_synthetic_scene(48, 48, ratio=2)
    lr_u16 = np.rint(lr_ms * 10000.0).astype(np.uint16)
    pan_u16 = np.rint(pan * 10000.0).astype(np.uint16)
    lr_u16[:, 0, 0] = 0
    pan_u16[47, 47] = 0

    ms_path = _write_tif(tmp_path / "ms_u16.tif", lr_u16, res=(30.0, 30.0), nodata=0)
    pan_path = _write_tif(tmp_path / "pan_u16.tif", pan_u16, res=(15.0, 15.0), nodata=0)
    out_path = tmp_path / "fused_u16.tif"

    pansharpen_image(
        ms_path,
        pan_path,
        out_path,
        method="gram_schmidt",
        weights="landsat8_rgbn",
        window_size=24,
    )
    with rasterio.open(out_path) as src:
        assert src.count == 4
        assert src.dtypes == ("uint16", "uint16", "uint16", "uint16")
        data = src.read()
        assert np.all(data[:, 47, 47] == 0)
        assert np.all(data[:, 0:2, 0:2] == 0)


def test_validation_errors(tmp_path):
    """Invalid args, mismatched CRS/extents, and bad weights fail cleanly."""
    _, lr_ms, pan = _make_synthetic_scene(32, 32, ratio=2)

    with pytest.raises(ValueError, match="Unsupported pansharpening method"):
        pansharpen_image(lr_ms, pan, method="hpf")

    with pytest.raises(ValueError, match="Unknown weight preset"):
        pansharpen_image(lr_ms, pan, method="brovey", weights="unknown_sensor")

    with pytest.raises(ValueError, match="expects 3 bands"):
        pansharpen_image(lr_ms, pan, method="brovey", weights="landsat8_rgb")

    with pytest.raises(ValueError, match="Unsupported resampling method"):
        pansharpen_image(lr_ms, pan, method="brovey", resampling="magic")

    with pytest.raises(ValueError, match="strictly positive sum"):
        pansharpen_image(lr_ms, pan, method="brovey", weights=[0.0, 0.0, 0.0, 0.0])

    with pytest.raises(TypeError, match="must be file paths or both NumPy arrays"):
        pansharpen_image(tmp_path / "a.tif", pan)

    with pytest.raises(ValueError, match="output_path is only supported"):
        pansharpen_image(lr_ms, pan, output_path=tmp_path / "out.tif")

    ms_crs = _write_tif(
        tmp_path / "ms_32648.tif", lr_ms, crs="EPSG:32648", res=(30.0, 30.0)
    )
    pan_crs = _write_tif(
        tmp_path / "pan_4326.tif", pan, crs="EPSG:4326", res=(15.0, 15.0)
    )
    with pytest.raises(ValueError, match="CRS mismatch"):
        pansharpen_image(ms_crs, pan_crs, tmp_path / "bad_crs.tif")

    pan_far = _write_tif(
        tmp_path / "pan_far.tif",
        pan,
        crs="EPSG:32648",
        origin=(900000.0, 2500000.0),
        res=(15.0, 15.0),
    )
    with pytest.raises(ValueError, match="does not overlap"):
        pansharpen_image(ms_crs, pan_far, tmp_path / "bad_ext.tif")


def test_evaluate_pansharpening_identity_and_mismatch(tmp_path):
    """Identical images yield ideal metrics; mismatched rasters raise ValueError."""
    hr_ms, _, _ = _make_synthetic_scene(32, 32, ratio=2)
    m = evaluate_pansharpening(hr_ms, hr_ms, resolution_ratio=2.0, data_range=1.0)
    assert m["sam"] == pytest.approx(0.0, abs=1e-6)
    assert m["ergas"] == pytest.approx(0.0, abs=1e-6)
    assert m["rmse"] == pytest.approx(0.0, abs=1e-6)
    assert math.isinf(m["psnr"])
    assert m["cc"] == pytest.approx(1.0, abs=1e-6)
    assert m["q_index"] == pytest.approx(1.0, abs=1e-6)
    assert m["ssim"] == pytest.approx(1.0, abs=1e-6)

    p1 = _write_tif(tmp_path / "r1.tif", hr_ms, res=(15.0, 15.0))
    p2 = _write_tif(tmp_path / "r2.tif", hr_ms[:, :16, :16], res=(15.0, 15.0))
    with pytest.raises(ValueError, match="Dimension mismatch"):
        evaluate_pansharpening(p1, p2)

    with pytest.raises(ValueError, match="resolution_ratio must be positive"):
        evaluate_pansharpening(hr_ms, hr_ms, resolution_ratio=0.0)


def test_brovey_exact_when_pan_equals_intensity():
    """Normalized Brovey leaves MS unchanged when PAN equals weighted intensity."""
    hr_ms, _, _ = _make_synthetic_scene(24, 24, ratio=1)
    weights = np.array([0.45, 0.45, 0.10, 0.0])
    exact_pan = np.tensordot(weights, hr_ms, axes=(0, 0)).astype(np.float32)
    fused = pansharpen_image(
        hr_ms, exact_pan, method="brovey", weights=weights, match_histogram=False
    )
    np.testing.assert_allclose(fused, hr_ms, rtol=1e-5, atol=1e-5)


def test_coderabbit_edge_cases(tmp_path):
    """Regression tests for all CodeRabbit PR #1168 review findings."""
    # [1] Multi-band PCA with a single valid pixel preserves all MS bands
    ms1 = np.array([[[1.0]], [[2.0]], [[3.0]]], dtype=np.float32)
    pan1 = np.array([[2.0]], dtype=np.float32)
    out1 = pansharpen_image(ms1, pan1, method="pca")
    np.testing.assert_allclose(out1[:, 0, 0], [1.0, 2.0, 3.0])

    # [2] Single-band PCA with constant PAN honors match_histogram=True vs False
    ms_c = np.ones((1, 4, 4), dtype=np.float32)
    pan_c = np.full((4, 4), 100.0, dtype=np.float32)
    out_match = pansharpen_image(ms_c, pan_c, method="pca", match_histogram=True)
    out_raw = pansharpen_image(ms_c, pan_c, method="pca", match_histogram=False)
    np.testing.assert_allclose(out_match, 1.0)
    np.testing.assert_allclose(out_raw, 100.0)

    # [3] Rotated PAN window bounds use all four corners (no missing strips)
    from affine import Affine

    ms_rot_arr = np.full((3, 64, 64), 0.5, dtype=np.float32)
    ms_rot_path = _write_tif(
        tmp_path / "ms_nu.tif", ms_rot_arr, origin=(0.0, 64.0), res=(1.0, 1.0)
    )
    pan_rot_path = tmp_path / "pan_rot.tif"
    with rasterio.open(
        pan_rot_path,
        "w",
        driver="GTiff",
        height=32,
        width=32,
        count=1,
        dtype="float32",
        crs="EPSG:32648",
        transform=Affine(1, 1, 0, 1, -1, 32),
    ) as dst:
        dst.write(np.full((1, 32, 32), 0.5, dtype=np.float32))
    out_rot_full = pansharpen_image(
        ms_rot_path, pan_rot_path, method="ihs", window_size=None
    )
    out_rot_win = pansharpen_image(
        ms_rot_path, pan_rot_path, method="ihs", window_size=8
    )
    assert np.all(np.isfinite(out_rot_full))
    assert np.all(np.isfinite(out_rot_win))
    np.testing.assert_allclose(out_rot_win, out_rot_full, rtol=1e-5, atol=1e-5)

    # [4] Float NaN NoData converts cleanly to uint16 without int(nan) ValueError
    ms_f = np.full((3, 8, 8), 500.0, dtype=np.float32)
    pan_f = np.full((8, 8), 500.0, dtype=np.float32)
    out_u16_arr = pansharpen_image(
        ms_f, pan_f, method="ihs", nodata=np.nan, output_dtype="uint16"
    )
    assert out_u16_arr.dtype == np.uint16
    assert np.all(out_u16_arr == 500)

    ms_fn_path = _write_tif(tmp_path / "ms_fn.tif", ms_f, nodata=np.nan)
    pan_fn_path = _write_tif(tmp_path / "pan_fn.tif", pan_f, nodata=np.nan)
    out_fn_path = tmp_path / "out_u16_from_nan.tif"
    pansharpen_image(
        ms_fn_path, pan_fn_path, out_fn_path, method="ihs", output_dtype="uint16"
    )
    with rasterio.open(out_fn_path) as src:
        assert src.dtypes == ("uint16", "uint16", "uint16")
        assert src.nodata is None
        assert np.all(src.read() == 500)
        assert np.all(src.read_masks(1) == 255)

    # [5] Array path rejects GeoTIFF-only resampling modes instead of aliasing
    ms_small = np.full((3, 4, 4), 0.5, dtype=np.float32)
    pan_small = np.full((8, 8), 0.5, dtype=np.float32)
    for mode in ("lanczos", "average"):
        with pytest.raises(ValueError, match="only supported for GeoTIFF"):
            pansharpen_image(ms_small, pan_small, method="ihs", resampling=mode)

    # [6] Integer raster without NoData keeps valid 0 pixels unmasked via internal mask
    ms_u16_pos = np.full((3, 8, 8), 100, dtype=np.uint16)
    pan_u16_zero = np.zeros((8, 8), dtype=np.uint16)
    ms_z_path = _write_tif(tmp_path / "ms_z.tif", ms_u16_pos, nodata=None)
    pan_z_path = _write_tif(tmp_path / "pan_z.tif", pan_u16_zero, nodata=None)
    out_z_path = tmp_path / "out_z.tif"
    pansharpen_image(
        ms_z_path, pan_z_path, out_z_path, method="ihs", match_histogram=False
    )
    with rasterio.open(out_z_path) as src:
        assert src.nodata is None
        data = src.read(masked=True)
        assert np.all(data.data == 0)
        assert not np.any(data.mask)

    # [7] Q-index is scale-invariant for small nonzero arrays
    x = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float64) * 1e-4
    y = 2.0 * x
    mq = evaluate_pansharpening(x, y, compute_ssim=False)
    assert mq["q_index"] == pytest.approx(0.64, abs=1e-6)

    # [8] SSIM returns 1.0 (not NaN) for identical tiny constant images
    tiny = np.full((1, 8, 8), 0.001, dtype=np.float64)
    ms_tiny = evaluate_pansharpening(tiny, tiny, compute_ssim=True)
    assert ms_tiny["ssim"] == pytest.approx(1.0, abs=1e-6)

    # [9] SAM handles tiny nonzero orthogonal spectra accurately (90 deg, not 0 deg)
    f_orth = np.array([[[0.0]], [[1e-7]]], dtype=np.float64)
    r_orth = np.array([[[1e-7]], [[0.0]]], dtype=np.float64)
    m_orth = evaluate_pansharpening(f_orth, r_orth, compute_ssim=False)
    assert m_orth["sam"] == pytest.approx(90.0, abs=1e-6)

    # [10] PSNR returns finite value (not inf) for tiny nonzero error
    f_err = np.full((1, 4, 4), 1e-7, dtype=np.float64)
    r_err = np.zeros((1, 4, 4), dtype=np.float64)
    m_err = evaluate_pansharpening(f_err, r_err, data_range=1e-7, compute_ssim=False)
    assert m_err["psnr"] == pytest.approx(0.0, abs=1e-6)


def test_coderabbit_round2_edge_cases(tmp_path):
    """Regression tests for CodeRabbit PR #1168 round-2 review findings."""
    from affine import Affine

    # [R2-1] Transposed MS transform (a=0, e=0) reads source window without ZeroDivisionError
    ms_t_path = tmp_path / "ms_transposed.tif"
    with rasterio.open(
        ms_t_path,
        "w",
        driver="GTiff",
        height=32,
        width=32,
        count=3,
        dtype="float32",
        crs="EPSG:32648",
        transform=Affine(0, 1, 0, 1, 0, 0),
    ) as dst:
        dst.write(np.full((3, 32, 32), 0.5, dtype=np.float32))
    pan_nu_path = _write_tif(
        tmp_path / "pan_nu.tif",
        np.full((32, 32), 0.5, dtype=np.float32),
        origin=(0.0, 32.0),
        res=(1.0, 1.0),
    )
    out_t = pansharpen_image(ms_t_path, pan_nu_path, method="ihs", window_size=16)
    assert np.all(np.isfinite(out_t))

    # [R2-2] 64-bit integer upper endpoints saturate cleanly instead of wrapping
    for dt in (np.int64, np.uint64):
        hi = np.iinfo(dt).max
        ms_hi = np.full((1, 2, 2), hi, dtype=dt)
        pan_hi = np.full((2, 2), hi, dtype=dt)
        out_hi = pansharpen_image(ms_hi, pan_hi, method="pca", match_histogram=False)
        assert out_hi.dtype == dt
        assert np.all(out_hi == hi)

    # [R2-3] Array interpolation excludes NaN holes without distant pixel contamination
    ms_hole = np.array(
        [
            [[1.0, 1.0, np.nan, 1.0, 101.0]],
            [[2.0, 2.0, np.nan, 2.0, 2.0]],
            [[3.0, 3.0, np.nan, 3.0, 3.0]],
        ],
        dtype=np.float32,
    )
    pan_const = np.full((1, 17), 2.0, dtype=np.float32)
    out_hole = pansharpen_image(
        ms_hole, pan_const, method="ihs", resampling="bilinear", match_histogram=False
    )
    # Column 11 sits at source coordinate 2.75 between NaN and 1.0; distant 101 must not leak
    np.testing.assert_allclose(out_hole[:, 0, 11], [1.0, 2.0, 3.0], atol=1e-5)

    # [R2-4] Inherited finite nodata=0 without explicit output_nodata still uses internal mask
    ms_u16_0 = np.full((3, 8, 8), 100, dtype=np.uint16)
    pan_u16_0 = np.zeros((8, 8), dtype=np.uint16)
    ms_0_path = _write_tif(tmp_path / "ms_0.tif", ms_u16_0, nodata=0)
    pan_0_path = _write_tif(tmp_path / "pan_0.tif", pan_u16_0, nodata=None)
    out_0_path = tmp_path / "out_0_masked.tif"
    pansharpen_image(
        ms_0_path, pan_0_path, out_0_path, method="ihs", match_histogram=False
    )
    with rasterio.open(out_0_path) as src:
        assert src.nodata is None
        data = src.read(masked=True)
        assert np.all(data.data == 0)
        assert not np.any(data.mask)

    # [R2-5] ERGAS stays scale-invariant for tiny nonzero reference means
    ref_e = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float64) * 1e-13
    fused_e = 2.0 * ref_e
    m_e = evaluate_pansharpening(fused_e, ref_e, compute_ssim=False)
    assert math.isfinite(m_e["ergas"])
    assert m_e["ergas"] == pytest.approx(27.386127875258307, rel=1e-5)

    # [R3-1] ERGAS avoids intermediate overflow when squaring large ratios
    f_ov = np.ones((1, 2, 2), dtype=np.float64)
    r_ov = np.full((1, 2, 2), 1e-160, dtype=np.float64)
    m_ov = evaluate_pansharpening(f_ov, r_ov, compute_ssim=False)
    assert math.isfinite(m_ov["ergas"])
    assert m_ov["ergas"] == pytest.approx(2.5e161, rel=1e-6)

    # [C-1] Brovey preserves MS value where weighted intensity is ~0
    ms_zero_i = np.array([[[0.0]], [[0.0]], [[0.0]], [[0.6]]], dtype=np.float32)
    pan_nz = np.array([[0.5]], dtype=np.float32)
    out_bz = pansharpen_image(
        ms_zero_i,
        pan_nz,
        method="brovey",
        weights="landsat8_rgbn",
        match_histogram=False,
    )
    assert out_bz[3, 0, 0] == pytest.approx(0.6, abs=1e-6)

    # [C-2] PCA with match_histogram=False centres raw PAN (no pan_mean offset)
    rng = np.random.default_rng(7)
    ms_pca = (0.5 + 0.05 * rng.normal(size=(3, 16, 16))).astype(np.float32)
    pan_pca = (100.0 + 0.05 * rng.normal(size=(16, 16))).astype(np.float32)
    out_pca_nc = pansharpen_image(ms_pca, pan_pca, method="pca", match_histogram=False)
    np.testing.assert_allclose(
        np.mean(out_pca_nc, axis=(1, 2)), np.mean(ms_pca, axis=(1, 2)), atol=1e-4
    )

    # [C-3] window_size < 1 or bool raises even on small rasters
    ms_s_path = _write_tif(tmp_path / "ms_tiny.tif", ms_pca, res=(30.0, 30.0))
    pan_s_path = _write_tif(tmp_path / "pan_tiny.tif", pan_pca, res=(15.0, 15.0))
    for bad_ws in (0, -4, False):
        with pytest.raises(ValueError, match="window_size must be a positive integer"):
            pansharpen_image(ms_s_path, pan_s_path, method="pca", window_size=bad_ws)

    # [R4-1] Cubic array zoom fills holes with nearest valid value (zero ringing)
    ms_unif = np.full((3, 16, 16), 10000.0, dtype=np.float32)
    ms_unif[:, 8, 8] = np.nan
    pan_unif = np.full((32, 32), 10000.0, dtype=np.float32)
    out_unif = pansharpen_image(
        ms_unif, pan_unif, method="ihs", resampling="cubic", match_histogram=False
    )
    valid_unif = np.isfinite(out_unif)
    np.testing.assert_allclose(out_unif[valid_unif], 10000.0, atol=1e-3)

    # [R4-2] Float raster with inherited nodata=0 preserves valid 0.0 outputs using NaN
    ms_f0 = np.stack(
        [np.full((4, 4), v, dtype=np.float32) for v in (1.0, 2.0, 3.0)], axis=0
    )
    pan_f1 = np.full((4, 4), 1.0, dtype=np.float32)
    ms_f0_path = _write_tif(tmp_path / "ms_f0.tif", ms_f0, nodata=0.0)
    pan_f1_path = _write_tif(tmp_path / "pan_f1.tif", pan_f1, nodata=None)
    out_f0_path = tmp_path / "out_f0.tif"
    pansharpen_image(
        ms_f0_path, pan_f1_path, out_f0_path, method="ihs", match_histogram=False
    )
    with rasterio.open(out_f0_path) as src:
        assert math.isnan(float(src.nodata))
        masked_out = src.read(masked=True)
        assert not np.any(masked_out.mask)
        np.testing.assert_allclose(masked_out.data[:, 0, 0], [0.0, 1.0, 2.0])
    # Must also remain evaluable with evaluate_pansharpening (not "No jointly valid pixels")
    m_f0 = evaluate_pansharpening(out_f0_path, out_f0_path, compute_ssim=False)
    assert m_f0["valid_pixels"] == 16

    # [C-4] SAM returns NaN (undefined) when every spectrum is zero
    zeros = np.zeros((2, 4, 4), dtype=np.float64)
    m_zero_sam = evaluate_pansharpening(zeros, zeros, compute_ssim=False)
    assert math.isnan(m_zero_sam["sam"])

    # [C-5] PCA with match_histogram=False flips anti-correlated PAN using pan_pc1_sign
    ms_anti = (0.5 + 0.05 * rng.normal(size=(3, 16, 16))).astype(np.float32)
    pan_anti = -(ms_anti[0] + ms_anti[1] + ms_anti[2]) / 3.0
    out_anti = pansharpen_image(ms_anti, pan_anti, method="pca", match_histogram=False)
    # Output intensity should correlate positively with MS intensity, not invert
    ms_int = np.mean(ms_anti, axis=0).ravel()
    out_int = np.mean(out_anti, axis=0).ravel()
    assert float(np.corrcoef(ms_int, out_int)[0, 1]) > 0.5

    # [C-6] Float array and file-in-memory paths both use NaN when output_nodata is unset
    ms_nd = np.full((3, 4, 4), 0.5, dtype=np.float32)
    pan_nd = np.full((4, 4), 0.5, dtype=np.float32)
    pan_nd[0, 0] = -9999.0
    arr_nd = pansharpen_image(ms_nd, pan_nd, method="ihs", nodata=-9999.0)
    assert np.all(np.isnan(arr_nd[:, 0, 0]))
    arr_nd_exp = pansharpen_image(
        ms_nd, pan_nd, method="ihs", nodata=-9999.0, output_nodata=-9999.0
    )
    assert np.all(arr_nd_exp[:, 0, 0] == -9999.0)
    ms_nd_path = _write_tif(tmp_path / "ms_nd.tif", ms_nd, nodata=-9999.0)
    pan_nd_path = _write_tif(tmp_path / "pan_nd.tif", pan_nd, nodata=-9999.0)
    file_mem_nd = pansharpen_image(ms_nd_path, pan_nd_path, method="ihs")
    assert np.all(np.isnan(file_mem_nd[:, 0, 0]))

    # [C-7] ERGAS returns NaN if any band has zero mean; mean_psnr preserves inf bands
    ref_zm = np.stack([np.zeros((2, 2)), np.full((2, 2), 2.0)], axis=0)
    fused_zm = np.stack([np.zeros((2, 2)), np.full((2, 2), 3.0)], axis=0)
    m_zm = evaluate_pansharpening(fused_zm, ref_zm, compute_ssim=False)
    assert math.isnan(m_zm["ergas"])
    assert math.isinf(m_zm["psnr"])

    # [C-8] clip_range is validated up front (before opening rasters or pass 1)
    with pytest.raises(ValueError, match="Invalid clip_range"):
        pansharpen_image(
            tmp_path / "does_not_exist_ms.tif",
            tmp_path / "does_not_exist_pan.tif",
            clip_range=(1.0, 0.0),
        )
    with pytest.raises(ValueError, match="Invalid clip_range"):
        pansharpen_image(
            tmp_path / "does_not_exist_ms.tif",
            tmp_path / "does_not_exist_pan.tif",
            clip_range=(float("nan"), 1.0),
        )

    # [C-9] Fallback nodata masks untagged GeoTIFF inputs
    ms_ut = np.full((3, 4, 4), 0.5, dtype=np.float32)
    pan_ut = np.full((4, 4), 0.5, dtype=np.float32)
    pan_ut[1, 1] = -9999.0
    ms_ut_path = _write_tif(tmp_path / "ms_ut.tif", ms_ut, nodata=None)
    pan_ut_path = _write_tif(tmp_path / "pan_ut.tif", pan_ut, nodata=None)
    out_ut = pansharpen_image(ms_ut_path, pan_ut_path, method="ihs", nodata=-9999.0)
    assert np.all(np.isnan(out_ut[:, 1, 1]))
    assert np.all(np.isfinite(out_ut[:, 0, 0]))

    # [C-10] Output dtype comes from the selected bands (mocking per-band dtypes)
    from types import SimpleNamespace
    from unittest.mock import patch

    real_open = rasterio.open

    def _fake_open(path, *args, **kwargs):
        ctx = real_open(path, *args, **kwargs)
        if str(path) == ms_ut_path and not args:
            # Wrap only dtypes attribute to report uint8 for band 1, float32 for bands 2-4
            src = ctx.__enter__()
            wrapper = SimpleNamespace(
                count=src.count,
                height=src.height,
                width=src.width,
                crs=src.crs,
                bounds=src.bounds,
                transform=src.transform,
                nodata=src.nodata,
                dtypes=("uint8", "float32", "float32"),
                read=src.read,
                read_masks=src.read_masks,
            )

            class _Ctx:
                def __enter__(self_inner):
                    return wrapper

                def __exit__(self_inner, *exc):
                    return ctx.__exit__(*exc)

            return _Ctx()
        return ctx

    with patch("rasterio.open", side_effect=_fake_open):
        out_sel = pansharpen_image(ms_ut_path, pan_ut_path, method="brovey", bands=[2])
    assert out_sel.dtype == np.float32
