"""Offline unit tests for geoai.tools.sar and interpolate_temporal_stack."""

from __future__ import annotations

import os
import sys
import threading
import time

import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin

from geoai.tools.sar import (
    calculate_sar_indices,
    db_to_linear,
    detect_sar_flood,
    linear_to_db,
    speckle_filter,
)
from geoai.tools.timeseries import interpolate_temporal_stack


def _write_tif(
    path,
    data: np.ndarray,
    *,
    crs: str = "EPSG:32648",
    origin=(500000.0, 1800000.0),
    res=(10.0, 10.0),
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


def test_lazy_exports_and_minimal_import_surface():
    """SAR and temporal interpolation exports remain lazy in a clean Python process."""
    import subprocess
    from pathlib import Path

    import geoai
    import geoai.tools

    assert geoai.detect_sar_flood is detect_sar_flood
    assert geoai.interpolate_temporal_stack is interpolate_temporal_stack
    assert geoai.tools.speckle_filter is speckle_filter
    assert "detect_sar_flood" in geoai.tools.__all__
    assert "interpolate_temporal_stack" in geoai.tools.__all__

    repo_root = str(Path(__file__).resolve().parent.parent)
    env = os.environ.copy()
    existing_pp = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = (
        f"{repo_root}{os.pathsep}{existing_pp}" if existing_pp else repo_root
    )
    code = (
        "import sys, geoai, geoai.tools; "
        "_ = geoai.detect_sar_flood; _ = geoai.interpolate_temporal_stack; "
        "assert 'torch' not in sys.modules; "
        "assert 'leafmap' not in sys.modules"
    )
    res = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    assert res.returncode == 0, res.stderr


def test_linear_db_conversions_and_nodata():
    """linear_to_db and db_to_linear handle scalars, arrays, clamping, and NoData."""
    assert linear_to_db(0.01) == pytest.approx(-20.0, abs=1e-6)
    assert db_to_linear(-20.0) == pytest.approx(0.01, rel=1e-6)

    arr = np.array([1.0, 0.1, 0.0, -5.0, -9999.0, 1e-15], dtype=np.float64)
    db = linear_to_db(arr, min_linear=1e-8, nodata=-9999.0)
    assert db[0] == pytest.approx(0.0)
    assert db[1] == pytest.approx(-10.0)
    assert np.isnan(db[2])
    assert np.isnan(db[3])
    assert np.isnan(db[4])
    assert db[5] == pytest.approx(-80.0)  # clamped to min_linear=1e-8

    lin = db_to_linear(np.array([0.0, -10.0, -9999.0]), nodata=-9999.0)
    assert lin[0] == pytest.approx(1.0)
    assert lin[1] == pytest.approx(0.1)
    assert np.isnan(lin[2])

    with pytest.raises(ValueError, match="min_linear"):
        linear_to_db(1.0, min_linear=0.0)


@pytest.mark.parametrize("method", ["lee", "refined_lee", "median", "boxcar"])
def test_speckle_filter_variance_reduction_and_nan_safety(method):
    """All speckle filters reduce homogeneous variance and preserve NaN/NoData."""
    rng = np.random.default_rng(123)
    clean = np.full((24, 24), 0.25, dtype=np.float32)
    clean[:, 12:] = 1.0
    # Simulate multiplicative gamma speckle noise (~4 looks)
    speckle = rng.gamma(shape=4.0, scale=0.25, size=clean.shape).astype(np.float32)
    noisy = clean * speckle
    noisy[0, 0] = np.nan
    noisy[23, 23] = -9999.0

    out = speckle_filter(noisy, method=method, window_size=5, enl=4.0, nodata=-9999.0)
    assert out.shape == noisy.shape
    assert np.isnan(out[0, 0]) and np.isnan(out[23, 23])

    # Homogeneous interior regions must be smoothed cleanly without NaN leakage
    left_region = out[4:20, 4:9]
    assert np.all(np.isfinite(left_region))
    assert float(np.std(left_region)) < float(np.std(noisy[4:20, 4:9]))
    assert float(np.mean(out[4:20, 15:20])) > float(np.mean(left_region)) + 0.5


def test_speckle_filter_3d_db_and_geotiff_roundtrip(tmp_path):
    """speckle_filter handles 3D (C,H,W) dB arrays and GeoTIFF I/O cleanly."""
    rng = np.random.default_rng(7)
    arr_db = (-12.0 + rng.normal(0.0, 1.5, size=(2, 16, 16))).astype(np.float32)
    out_3d = speckle_filter(arr_db, method="lee", window_size=3, is_db=True)
    assert out_3d.shape == (2, 16, 16)
    assert float(np.std(out_3d[0, 2:-2, 2:-2])) < float(np.std(arr_db[0, 2:-2, 2:-2]))

    in_tif = _write_tif(
        tmp_path / "sar_in.tif", db_to_linear(arr_db).astype(np.float32)
    )
    out_tif = str(tmp_path / "sar_lee.tif")
    res_path = speckle_filter(
        in_tif, method="refined_lee", window_size=5, output_path=out_tif
    )
    assert res_path == out_tif
    with rasterio.open(out_tif) as src:
        assert src.count == 2
        assert src.crs.to_epsg() == 32648
        data = src.read()
        assert np.all(np.isfinite(data))

    with pytest.raises(ValueError, match="non-negative"):
        speckle_filter(np.array([[-1.0, -2.0], [-3.0, -4.0]]), method="lee")
    with pytest.raises(ValueError, match="odd integer"):
        speckle_filter(arr_db, window_size=4)


def test_calculate_sar_indices_arrays_and_rasters(tmp_path):
    """calculate_sar_indices computes VV/VH, VH/VV, NDI, and RVI in linear scale."""
    vv = np.array([[0.4, 0.2], [0.0, 0.3]], dtype=np.float32)
    vh = np.array([[0.1, 0.2], [0.0, 0.0]], dtype=np.float32)

    ratio = calculate_sar_indices(vv, vh, index="vv_vh_ratio")
    assert ratio[0, 0] == pytest.approx(4.0)
    assert ratio[0, 1] == pytest.approx(1.0)
    assert np.isnan(ratio[1, 0]) and np.isnan(ratio[1, 1])

    ndi = calculate_sar_indices(vv, vh, index="ndi")
    assert ndi[0, 0] == pytest.approx(0.6)
    assert ndi[0, 1] == pytest.approx(0.0)

    rvi = calculate_sar_indices(vv, vh, index="rvi")
    assert rvi[0, 0] == pytest.approx(0.8)
    assert rvi[0, 1] == pytest.approx(2.0)

    # dB inputs converted automatically
    rvi_db = calculate_sar_indices(
        linear_to_db(vv[:1, :]), linear_to_db(vh[:1, :]), index="rvi", is_db=True
    )
    assert rvi_db[0, 0] == pytest.approx(0.8, abs=1e-5)

    # Multi-band GeoTIFF and single-band GeoTIFF pair
    dual_tif = _write_tif(tmp_path / "dual.tif", np.stack([vv, vh], axis=0))
    out_rvi_tif = str(tmp_path / "rvi.tif")
    calculate_sar_indices(dual_tif, index="rvi", output_path=out_rvi_tif)
    with rasterio.open(out_rvi_tif) as src:
        got = src.read(1)
        assert got[0, 0] == pytest.approx(0.8, abs=1e-5)

    vv_tif = _write_tif(tmp_path / "vv.tif", vv)
    vh_tif = _write_tif(tmp_path / "vh.tif", vh)
    pair_ndi = calculate_sar_indices(vv_tif, vh_tif, index="ndi")
    assert pair_ndi[0, 0] == pytest.approx(0.6, abs=1e-5)

    shifted_tif = _write_tif(tmp_path / "shifted.tif", vh, origin=(500020.0, 1800000.0))
    with pytest.raises(ValueError, match="Bounds mismatch"):
        calculate_sar_indices(vv_tif, shifted_tif)


def test_detect_sar_flood_single_bitemporal_and_baseline_modes(tmp_path):
    """detect_sar_flood handles single-scene Otsu, log-ratio, Z-score, DEM slope, and vectors."""
    h, w = 32, 32
    dry_db = np.full((h, w), -9.0, dtype=np.float32)
    # Permanent river strip: rows 2..5
    pre_db = dry_db.copy()
    pre_db[2:6, :] = -22.0

    # During flood: river stays wet AND floodplain box rows 12:24, cols 8:24 floods to -22 dB
    during_db = pre_db.copy()
    during_db[12:24, 8:24] = -22.0
    # Steep hill shadow: dark (-23 dB) in rows 26:30, cols 4:10 -> should be filtered out by DEM slope
    during_db[26:30, 4:10] = -23.0
    # Tiny 1-pixel speckle outlier inside dry region -> removed by min_area_pixels=4
    during_db[1, 30] = -23.0

    # DEM: flat everywhere except steep cliff at rows 25..31 (slope ~ 45 deg at 10 m grid)
    dem = np.zeros((h, w), dtype=np.float32)
    for r in range(25, h):
        dem[r, :] = (r - 24) * 15.0

    # Permanent water mask for rows 2:6
    perm = np.zeros((h, w), dtype=np.uint8)
    perm[2:6, :] = 1

    during_tif = _write_tif(
        tmp_path / "during.tif", db_to_linear(during_db).astype(np.float32)
    )
    pre_tif = _write_tif(tmp_path / "pre.tif", db_to_linear(pre_db).astype(np.float32))
    dem_tif = _write_tif(tmp_path / "dem.tif", dem)
    perm_tif = _write_tif(tmp_path / "perm.tif", perm)

    # 1) Single-scene Otsu without exclusions picks up flood + river + hill + outlier
    out_single = str(tmp_path / "flood_single.tif")
    res_single = detect_sar_flood(
        during_tif, out_single, pre_flood_path=None, speckle_method=None
    )
    assert res_single["method"] == "otsu"
    assert res_single["threshold_used"] < -12.0
    assert res_single["flood_pixels"] > 12 * 16

    # 2) Bi-temporal log-ratio + DEM slope + permanent water + min_area + GeoJSON export
    out_bitemp = str(tmp_path / "flood_bitemp.tif")
    vec_bitemp = str(tmp_path / "flood_bitemp.geojson")
    res_bi = detect_sar_flood(
        during_tif,
        out_bitemp,
        pre_flood_path=pre_tif,
        method="log_ratio",
        speckle_method=None,
        dem_path=dem_tif,
        max_slope_deg=10.0,
        permanent_water_path=perm_tif,
        min_area_pixels=4,
        vector_output_path=vec_bitemp,
    )
    assert res_bi["method"] == "log_ratio"
    assert res_bi["flood_pixels"] == 12 * 16
    assert res_bi["flood_area_m2"] == pytest.approx(12 * 16 * 100.0)
    assert os.path.isfile(vec_bitemp)

    # 3) Multi-date Z-score baseline with a partial swath NoData corner on scene 1
    rng = np.random.default_rng(42)
    b1 = (pre_db + rng.normal(0.0, 0.3, size=(h, w))).astype(np.float32)
    b2 = (pre_db + rng.normal(0.0, 0.3, size=(h, w))).astype(np.float32)
    b3 = (pre_db + rng.normal(0.0, 0.3, size=(h, w))).astype(np.float32)
    # Partial NoData on b1 away from flood region (also overlaps top corner)
    b1[0:4, 0:4] = -9999.0
    t_b1 = _write_tif(
        tmp_path / "b1.tif",
        db_to_linear(b1, nodata=-9999.0).astype(np.float32),
        nodata=np.nan,
    )
    t_b2 = _write_tif(tmp_path / "b2.tif", db_to_linear(b2).astype(np.float32))
    t_b3 = _write_tif(tmp_path / "b3.tif", db_to_linear(b3).astype(np.float32))

    out_z = str(tmp_path / "flood_z.tif")
    res_z = detect_sar_flood(
        during_tif,
        out_z,
        pre_flood_path=[t_b1, t_b2, t_b3],
        method="auto",
        max_flood_db=-14.0,
        speckle_method=None,
        dem_path=dem_tif,
        max_slope_deg=10.0,
        permanent_water_path=perm_tif,
        min_area_pixels=4,
    )
    assert res_z["method"] == "zscore"
    assert res_z["flood_pixels"] == 12 * 16

    # Multi-date baseline with method='threshold' applies threshold in dB drop units
    res_base_thr = detect_sar_flood(
        during_tif,
        str(tmp_path / "flood_base_thr.tif"),
        pre_flood_path=[t_b1, t_b2, t_b3],
        method="threshold",
        threshold=-5.0,
        speckle_method=None,
        dem_path=dem_tif,
        max_slope_deg=10.0,
        permanent_water_path=perm_tif,
        min_area_pixels=4,
    )
    assert res_base_thr["method"] == "threshold"
    assert res_base_thr["flood_pixels"] == 12 * 16

    res_base_thr_high = detect_sar_flood(
        during_tif,
        str(tmp_path / "flood_base_thr_high.tif"),
        pre_flood_path=[t_b1, t_b2, t_b3],
        method="threshold",
        threshold=-20.0,
        speckle_method=None,
        dem_path=dem_tif,
        max_slope_deg=10.0,
        permanent_water_path=perm_tif,
        min_area_pixels=4,
    )
    assert res_base_thr_high["flood_pixels"] == 0

    # Empty flood mask with vector export succeeds cleanly
    dry_tif = _write_tif(
        tmp_path / "dry.tif", db_to_linear(pre_db * 0.0 - 9.0).astype(np.float32)
    )
    empty_vec = str(tmp_path / "empty_flood.geojson")
    res_empty = detect_sar_flood(
        dry_tif,
        str(tmp_path / "empty.tif"),
        method="threshold",
        threshold=-18.0,
        speckle_method=None,
        vector_output_path=empty_vec,
    )
    assert res_empty["flood_pixels"] == 0
    assert os.path.isfile(empty_vec)

    # Misaligned DEM raises ValueError
    bad_dem = _write_tif(tmp_path / "bad_dem.tif", dem, origin=(500100.0, 1800000.0))
    with pytest.raises(ValueError, match="Bounds mismatch"):
        detect_sar_flood(during_tif, out_z, dem_path=bad_dem, speckle_method=None)


def test_interpolate_temporal_stack_cloud_gaps_and_ordering(tmp_path):
    """interpolate_temporal_stack fills masked cloud gaps along unsorted timestamps."""
    # Ground truth linear ramp: value(t) = 10 + t across t = [0, 10, 20, 30]
    t0 = np.full((6, 6), 10.0, dtype=np.float32)
    t1 = np.full((6, 6), 20.0, dtype=np.float32)
    t2 = np.full((6, 6), 30.0, dtype=np.float32)
    t3 = np.full((6, 6), 40.0, dtype=np.float32)

    # Pixel (2, 2) masked on both t=10 (via cloud_mask) and t=20 (via nodata=-9999)
    t2[2, 2] = -9999.0
    # Pixel (0, 0) missing on leading t=0 and trailing t=30
    t0[0, 0] = -9999.0
    t3[0, 0] = -9999.0

    # Supply files in unsorted chronological order: [t3, t0, t1, t2]
    p3 = _write_tif(tmp_path / "S2_20250131T030000.tif", t3, nodata=-9999.0)
    p0 = _write_tif(tmp_path / "S2_20250101T030000.tif", t0, nodata=-9999.0)
    p1 = _write_tif(tmp_path / "S2_20250111T030000.tif", t1, nodata=-9999.0)
    p2 = _write_tif(tmp_path / "S2_20250121T030000.tif", t2, nodata=-9999.0)

    # Cloud masks where value > 0 marks cloudy pixel (mask_type='cloud')
    m_clear = np.zeros((6, 6), dtype=np.uint8)
    m_t1 = np.zeros((6, 6), dtype=np.uint8)
    m_t1[2, 2] = 1  # THICK_CLOUD on pixel (2, 2) at t=10
    mp3 = _write_tif(tmp_path / "m3.tif", m_clear)
    mp0 = _write_tif(tmp_path / "m0.tif", m_clear)
    mp1 = _write_tif(tmp_path / "m1.tif", m_t1)
    mp2 = _write_tif(tmp_path / "m2.tif", m_clear)

    out_dir = str(tmp_path / "filled_linear")
    outs = interpolate_temporal_stack(
        [p3, p0, p1, p2],
        out_dir,
        cloud_mask_paths=[mp3, mp0, mp1, mp2],
        mask_type="cloud",
        method="linear",
        extrapolate=False,
    )
    # Output order matches input [p3, p0, p1, p2]
    assert len(outs) == 4
    assert "20250131" in os.path.basename(outs[0])
    assert "20250101" in os.path.basename(outs[1])
    with (
        rasterio.open(outs[2]) as s1,
        rasterio.open(outs[3]) as s2,
        rasterio.open(outs[1]) as s0,
    ):
        a1, a2, a0 = s1.read(1), s2.read(1), s0.read(1)
        assert a1[2, 2] == pytest.approx(20.0, abs=1e-4)
        assert a2[2, 2] == pytest.approx(30.0, abs=1e-4)
        # extrapolate=False leaves unbracketed leading/trailing gaps as NaN
        assert np.isnan(a0[0, 0])

    # Clear mask convention ('clear' -> 0 = gap) + extrapolate=True + max_gap_days
    clear_t1 = np.ones((6, 6), dtype=np.uint8)
    clear_t1[2, 2] = 0
    clear_ok = np.ones((6, 6), dtype=np.uint8)
    cp1 = _write_tif(tmp_path / "c1.tif", clear_t1)
    cp0 = _write_tif(tmp_path / "c0.tif", clear_ok)
    cp2 = _write_tif(tmp_path / "c2.tif", clear_ok)
    cp3 = _write_tif(tmp_path / "c3.tif", clear_ok)

    outs_near = interpolate_temporal_stack(
        [p0, p1, p2, p3],
        str(tmp_path / "filled_near"),
        dates=[0, 10, 20, 30],
        cloud_mask_paths=[cp0, cp1, cp2, cp3],
        mask_type="clear",
        method="nearest",
        extrapolate=True,
        max_gap_days=15.0,
    )
    with rasterio.open(outs_near[0]) as s0n, rasterio.open(outs_near[1]) as s1n:
        # Leading gap at t=0 has nearest valid at t=10 (dist=10 <= 15) -> 20.0
        assert s0n.read(1)[0, 0] == pytest.approx(20.0, abs=1e-4)
        # Pixel (2,2) at t=10 has valid at t=0 (dist=10) and t=30 (dist=20); nearest is 10.0
        assert s1n.read(1)[2, 2] == pytest.approx(10.0, abs=1e-4)

    # Duplicate timestamps rejected
    with pytest.raises(ValueError, match="strictly distinct"):
        interpolate_temporal_stack([p0, p1], str(tmp_path / "bad"), dates=[0, 0])


def test_sar_and_temporal_validation_and_edge_cases(tmp_path, monkeypatch):
    """Cover transform, unit conversion, Otsu, numeric stability, and windowing edge cases."""
    from rasterio.transform import Affine
    import geoai.tools.timeseries as ts_mod

    # 1. db_to_linear promotes float32 output to float64 when values exceed float32 max
    lin_400 = db_to_linear(np.array([400.0], dtype=np.float32))
    assert np.isfinite(lin_400[0])
    assert lin_400.dtype == np.float64

    # 2. speckle_filter(is_db=True) preserves -110 dB without public -100 dB floor
    deep_db = np.full((6, 6), -110.0, dtype=np.float64)
    filt_deep = speckle_filter(deep_db, method="boxcar", window_size=3, is_db=True)
    assert filt_deep[3, 3] == pytest.approx(-110.0, abs=1e-5)

    # 3. Otsu split uses bin upper edge so clustered dark pixels are captured
    dark_pair = np.array([[-20.0, -19.98], [-10.0, -10.0]], dtype=np.float32)
    dark_tif = _write_tif(
        tmp_path / "dark_pair.tif", db_to_linear(dark_pair).astype(np.float32)
    )
    res_pair = detect_sar_flood(
        dark_tif,
        str(tmp_path / "dark_pair_out.tif"),
        speckle_method=None,
    )
    assert res_pair["flood_pixels"] == 2

    # 4. Identical pre & during rasters must yield 0 flooded pixels in automatic change mode
    same_tif = _write_tif(
        tmp_path / "same.tif",
        db_to_linear(np.full((8, 8), -10.0, dtype=np.float32)).astype(np.float32),
    )
    res_same = detect_sar_flood(
        same_tif,
        str(tmp_path / "same_out.tif"),
        pre_flood_path=same_tif,
        speckle_method=None,
    )
    assert res_same["flood_pixels"] == 0

    # 5. detect_sar_flood validates enl upfront
    with pytest.raises(ValueError, match="enl"):
        detect_sar_flood(same_tif, str(tmp_path / "bad_enl.tif"), enl=0.0)

    # 6. Affine transform mismatch rejected even when bounds/dims/res match
    t_normal = Affine(10.0, 0.0, 500000.0, 0.0, -10.0, 1800020.0)
    t_rot = Affine(0.0, 10.0, 500000.0, -10.0, 0.0, 1800020.0)
    a_p = str(tmp_path / "a_norm.tif")
    b_p = str(tmp_path / "b_rot.tif")
    for path, tr in ((a_p, t_normal), (b_p, t_rot)):
        with rasterio.open(
            path,
            "w",
            driver="GTiff",
            height=2,
            width=2,
            count=1,
            dtype="float32",
            crs="EPSG:32648",
            transform=tr,
        ) as dst:
            dst.write(np.ones((1, 2, 2), dtype=np.float32))
    with pytest.raises(ValueError, match="Transform mismatch"):
        calculate_sar_indices(a_p, b_p)

    # 7. US survey foot CRS converts area to m^2 and horizontal spacing for DEM slope
    ft_arr = db_to_linear(np.full((8, 8), -22.0, dtype=np.float32)).astype(np.float32)
    ft_dem = np.zeros((8, 8), dtype=np.float32)
    for r in range(8):
        ft_dem[r, :] = r * 1.0  # 1m rise / 10 US survey feet (~3.048m) -> ~18.2 deg
    ft_tif = _write_tif(tmp_path / "ft_sar.tif", ft_arr, crs="EPSG:2263")
    ft_dem_tif = _write_tif(tmp_path / "ft_dem.tif", ft_dem, crs="EPSG:2263")
    res_ft = detect_sar_flood(
        ft_tif,
        str(tmp_path / "ft_out.tif"),
        method="threshold",
        threshold=-15.0,
        speckle_method=None,
        dem_path=ft_dem_tif,
        max_slope_deg=10.0,
    )
    assert (
        res_ft["flood_pixels"] == 0
    )  # steep in real meters despite ~5.7 deg in raw ft
    res_ft_area = detect_sar_flood(
        ft_tif,
        str(tmp_path / "ft_out2.tif"),
        method="threshold",
        threshold=-15.0,
        speckle_method=None,
    )
    assert res_ft_area["flood_area_m2"] == pytest.approx(
        64 * (10.0 * 0.3048006096) ** 2, rel=1e-4
    )

    # 8. Temporal interpolation edge cases: S2 sub-day, DST UTC, mixed tz, +inf, extreme spans,
    #    per-scene nodata=0 preservation, band mismatch, windowing, and overwrite rejection
    s2_am = _write_tif(
        tmp_path / "S2_20250101T030000.tif",
        np.full((5, 5), 10.0, dtype=np.float32),
        nodata=0.0,
    )
    s2_mid = _write_tif(
        tmp_path / "S2_20250101T080000.tif",
        np.full((5, 5), 0.0, dtype=np.float32),
        nodata=-9999.0,
    )
    s2_pm = _write_tif(
        tmp_path / "S2_20250101T130000.tif",
        np.full((5, 5), 30.0, dtype=np.float32),
        nodata=-9999.0,
    )
    monkeypatch.setattr(ts_mod, "_INTERPOLATE_WINDOW_SIZE", 2)
    outs_s2 = interpolate_temporal_stack(
        [s2_am, s2_mid, s2_pm], str(tmp_path / "s2_subday")
    )
    with rasterio.open(outs_s2[1]) as dst_mid:
        # Scene 1's valid 0 must NOT be overwritten by Scene 0's nodata=0
        assert dst_mid.read(1)[2, 2] == pytest.approx(0.0, abs=1e-5)

    # Overwrite check rejects colliding input and output paths
    s_plain = _write_tif(tmp_path / "scene.tif", np.full((4, 4), 1.0, dtype=np.float32))
    s_filled = _write_tif(
        tmp_path / "scene_filled.tif", np.full((4, 4), 2.0, dtype=np.float32)
    )
    with pytest.raises(ValueError, match="overwrite"):
        interpolate_temporal_stack([s_plain, s_filled], str(tmp_path), dates=[0, 1])

    # Mixed naive and aware timestamps raise ValueError; DST aware uses 23h UTC
    with pytest.raises(ValueError, match="naive and timezone-aware"):
        interpolate_temporal_stack(
            [s_plain, s_filled],
            str(tmp_path / "tz_bad"),
            dates=["2025-03-08T12:00:00", "2025-03-09T12:00:00+00:00"],
        )

    dst_a = _write_tif(
        tmp_path / "dst_a.tif", np.array([[np.inf, 10.0]], dtype=np.float32)
    )
    dst_b = _write_tif(
        tmp_path / "dst_b.tif", np.array([[20.0, np.nan]], dtype=np.float32)
    )
    outs_dst = interpolate_temporal_stack(
        [dst_a, dst_b],
        str(tmp_path / "dst_out"),
        dates=["2025-03-08T12:00:00-05:00", "2025-03-09T12:00:00-04:00"],
        extrapolate=True,
        max_gap_days=0.98,  # 23h = 0.9583 days <= 0.98 -> fills in UTC!
    )
    with rasterio.open(outs_dst[0]) as da, rasterio.open(outs_dst[1]) as db:
        assert da.read(1)[0, 0] == pytest.approx(20.0)
        assert db.read(1)[0, 1] == pytest.approx(10.0)

    # +inf without extrapolate turns into NaN; extreme timestamps & float32 range stay finite
    outs_no_ex = interpolate_temporal_stack(
        [dst_a, dst_b], str(tmp_path / "no_ex"), dates=[0, 1], extrapolate=False
    )
    with rasterio.open(outs_no_ex[0]) as d0:
        assert np.isnan(d0.read(1)[0, 0])

    ex0 = _write_tif(tmp_path / "ex0.tif", np.array([[-3e38]], dtype=np.float32))
    ex1 = _write_tif(tmp_path / "ex1.tif", np.array([[np.nan]], dtype=np.float32))
    ex2 = _write_tif(tmp_path / "ex2.tif", np.array([[3e38]], dtype=np.float32))
    outs_ex = interpolate_temporal_stack(
        [ex0, ex1, ex2], str(tmp_path / "ex_out"), dates=[-1e308, 0.0, 1e308]
    )
    with rasterio.open(outs_ex[1]) as dex:
        assert dex.read(1)[0, 0] == pytest.approx(0.0, abs=1e30)

    # Per-scene band validation raises ValueError cleanly
    two_band = _write_tif(tmp_path / "two_b.tif", np.ones((2, 4, 4), dtype=np.float32))
    one_band = _write_tif(tmp_path / "one_b.tif", np.ones((1, 4, 4), dtype=np.float32))
    with pytest.raises(ValueError, match="Band index 2 out of range"):
        interpolate_temporal_stack(
            [two_band, one_band], str(tmp_path / "b_err"), bands=[2], dates=[0, 1]
        )


def test_sar_and_temporal_dtype_and_alignment_safeguards(tmp_path):
    """Cover rotated DEM spacing, atomic writes, uint32 nodata, scale/offset, and sub-second parsing."""
    from rasterio.transform import Affine

    # 1. Rotated affine transform DEM slope uses (t.b, t.e) for row spacing (30 m -> 5.71 deg)
    rot_t = Affine(0.0, 30.0, 500000.0, 10.0, 0.0, 1800000.0)
    sar_rot = str(tmp_path / "sar_rot.tif")
    dem_rot = str(tmp_path / "dem_rot.tif")
    sar_arr = db_to_linear(np.full((6, 6), -22.0, dtype=np.float32)).astype(np.float32)
    dem_arr = np.vstack([np.full((1, 6), r * 3.0, dtype=np.float32) for r in range(6)])
    for p, a in ((sar_rot, sar_arr), (dem_rot, dem_arr)):
        with rasterio.open(
            p,
            "w",
            driver="GTiff",
            height=6,
            width=6,
            count=1,
            dtype="float32",
            crs="EPSG:32648",
            transform=rot_t,
        ) as dst:
            dst.write(a, 1)

    res_rot = detect_sar_flood(
        sar_rot,
        str(tmp_path / "rot_out.tif"),
        method="threshold",
        threshold=-15.0,
        speckle_method=None,
        dem_path=dem_rot,
        max_slope_deg=10.0,
    )
    assert res_rot["flood_pixels"] == 36

    # Input overwrite guard in detect_sar_flood
    with pytest.raises(ValueError, match="overwrite"):
        detect_sar_flood(sar_rot, sar_rot, speckle_method=None)

    # 2. Fractional-second filename parsing & exact microsecond nearest tie stability
    f_100 = _write_tif(
        tmp_path / "scene_2025-01-01T08-00-00.100.tif",
        np.array([[10.0]], dtype=np.float32),
    )
    f_gap = _write_tif(
        tmp_path / "scene_2025-01-01T08-00-00.500.tif",
        np.array([[np.nan]], dtype=np.float32),
    )
    f_900 = _write_tif(
        tmp_path / "scene_2025-01-01T08-00-00.900.tif",
        np.array([[30.0]], dtype=np.float32),
    )
    outs_frac = interpolate_temporal_stack(
        [f_100, f_gap, f_900], str(tmp_path / "frac_out"), method="linear"
    )
    with rasterio.open(outs_frac[1]) as df:
        assert df.read(1)[0, 0] == pytest.approx(20.0, abs=1e-4)

    # Order-independent nearest tie: both orders break exact tie identically (left=10.0)
    outs_tie_a = interpolate_temporal_stack(
        [f_100, f_gap, f_900], str(tmp_path / "tie_a"), method="nearest"
    )
    outs_tie_b = interpolate_temporal_stack(
        [f_900, f_gap, f_100], str(tmp_path / "tie_b"), method="nearest"
    )
    with rasterio.open(outs_tie_a[1]) as ta, rasterio.open(outs_tie_b[1]) as tb:
        assert ta.read(1)[0, 0] == pytest.approx(tb.read(1)[0, 0])

    # 3. Case-equivalent filenames get distinct outputs
    d1 = tmp_path / "d1"
    d2 = tmp_path / "d2"
    d1.mkdir()
    d2.mkdir()
    c_low = _write_tif(d1 / "scene.tif", np.array([[1.0]], dtype=np.float32))
    c_up = _write_tif(d2 / "SCENE.tif", np.array([[2.0]], dtype=np.float32))
    outs_case = interpolate_temporal_stack(
        [c_low, c_up], str(tmp_path / "case_out"), dates=[0, 1]
    )
    assert len({os.path.normcase(p) for p in outs_case}) == 2

    # 4. Atomic write leaves existing output intact when another output path is a directory
    atomic_dir = tmp_path / "atomic_dir"
    atomic_dir.mkdir()
    existing_out = atomic_dir / "scene_filled.tif"
    _write_tif(existing_out, np.array([[99.0]], dtype=np.float32))
    (
        atomic_dir / "second_filled.tif"
    ).mkdir()  # directory collision triggers write failure
    s_two = _write_tif(d2 / "second.tif", np.array([[5.0]], dtype=np.float32))
    with pytest.raises(Exception):
        interpolate_temporal_stack([c_low, s_two], str(atomic_dir), dates=[0, 1])
    with rasterio.open(existing_out) as chk:
        assert chk.read(1)[0, 0] == pytest.approx(99.0)

    # 5. Native uint32 nodata=16777216 preserves valid 16777217 without float32 rounding loss
    u0 = _write_tif(
        tmp_path / "u0.tif",
        np.array([[10]], dtype=np.uint32),
        nodata=16777216,
    )
    u1 = _write_tif(
        tmp_path / "u1.tif",
        np.array([[16777217]], dtype=np.uint32),
        nodata=16777216,
    )
    u2 = _write_tif(
        tmp_path / "u2.tif",
        np.array([[30]], dtype=np.uint32),
        nodata=16777216,
    )
    outs_u32 = interpolate_temporal_stack(
        [u0, u1, u2], str(tmp_path / "u32_out"), dates=[0, 1, 2]
    )
    with rasterio.open(outs_u32[1]) as du1:
        assert du1.read(1)[0, 0] == pytest.approx(16777217.0, rel=1e-6)

    # 6. Band scale & offset applied to physical output units
    sc_paths = []
    for idx, val in enumerate([20000, 0, 30000]):
        sp = str(tmp_path / f"sc_{idx}.tif")
        with rasterio.open(
            sp,
            "w",
            driver="GTiff",
            height=2,
            width=2,
            count=1,
            dtype="uint16",
            crs="EPSG:32648",
            transform=from_origin(500000.0, 1800000.0, 10.0, 10.0),
            nodata=0,
        ) as dst:
            dst.write(np.full((1, 2, 2), val, dtype=np.uint16))
            dst.scales = (0.0000275,)
            dst.offsets = (-0.2,)
        sc_paths.append(sp)
    outs_sc = interpolate_temporal_stack(
        sc_paths, str(tmp_path / "sc_out"), dates=[0, 1, 2]
    )
    with rasterio.open(outs_sc[0]) as s_0, rasterio.open(outs_sc[1]) as s_1:
        assert s_0.read(1)[0, 0] == pytest.approx(0.35, abs=1e-5)
        assert s_1.read(1)[0, 0] == pytest.approx(0.4875, abs=1e-5)


def test_temporal_timestamp_precision_and_atomic_publication(tmp_path, monkeypatch):
    """Cover 7-digit fractions, 11us limits, subnormals, float32 overflow, .msk, and KeyboardInterrupt rollback."""
    # 1. 7-digit fractional seconds within the same second stay distinct
    s_am = _write_tif(
        tmp_path / "S2_20250101T080000.1000001.tif",
        np.array([[10.0]], dtype=np.float32),
    )
    s_mid = _write_tif(
        tmp_path / "S2_20250101T080000.4000001.tif",
        np.array([[np.nan]], dtype=np.float32),
    )
    s_pm = _write_tif(
        tmp_path / "S2_20250101T080000.9000001.tif",
        np.array([[30.0]], dtype=np.float32),
    )
    outs_7 = interpolate_temporal_stack([s_am, s_mid, s_pm], str(tmp_path / "frac7"))
    with rasterio.open(outs_7[1]) as d7:
        assert d7.read(1)[0, 0] == pytest.approx(10.0 + 20.0 * (0.3 / 0.8), abs=1e-4)

    # 2. Exact 11us duration passes max_gap_days = 11 / 86_400_000_000, 10us rejects
    t_0 = _write_tif(tmp_path / "us0.tif", np.array([[10.0]], dtype=np.float32))
    t_1 = _write_tif(tmp_path / "us1.tif", np.array([[np.nan]], dtype=np.float32))
    t_2 = _write_tif(tmp_path / "us2.tif", np.array([[30.0]], dtype=np.float32))
    us_dates = [
        "2025-01-01T00:00:00.000000",
        "2025-01-01T00:00:00.000005",
        "2025-01-01T00:00:00.000011",
    ]
    outs_us = interpolate_temporal_stack(
        [t_0, t_1, t_2],
        str(tmp_path / "us_out"),
        dates=us_dates,
        max_gap_days=11.0 / 86_400_000_000.0,
    )
    with rasterio.open(outs_us[1]) as dus:
        assert dus.read(1)[0, 0] == pytest.approx(10.0 + 20.0 * 5.0 / 11.0, abs=1e-4)
    outs_us_over = interpolate_temporal_stack(
        [t_0, t_1, t_2],
        str(tmp_path / "us_over"),
        dates=us_dates,
        max_gap_days=10.0 / 86_400_000_000.0,
    )
    with rasterio.open(outs_us_over[1]) as duso:
        assert np.isnan(duso.read(1)[0, 0])

    # 3. Subnormal numeric dates [0, 5e-324, 1e-323] use unscaled diff -> 20.0
    sub_s = 5e-324
    outs_sub = interpolate_temporal_stack(
        [t_0, t_1, t_2], str(tmp_path / "sub_out"), dates=[0.0, sub_s, 2.0 * sub_s]
    )
    with rasterio.open(outs_sub[1]) as dsub:
        assert dsub.read(1)[0, 0] == pytest.approx(20.0, abs=1e-4)

    # 4. Valid float64 1e40 sample or scale-overflowing 1e308*2 raises when unmasked
    big_a = _write_tif(tmp_path / "big_a.tif", np.array([[1e40]], dtype=np.float64))
    big_b = _write_tif(tmp_path / "big_b.tif", np.array([[10.0]], dtype=np.float64))
    big_c = _write_tif(tmp_path / "big_c.tif", np.array([[30.0]], dtype=np.float64))
    with pytest.raises(ValueError, match="outside float32 range"):
        interpolate_temporal_stack(
            [big_a, big_b], str(tmp_path / "big_out"), dates=[0, 1]
        )

    sc_ov_path = str(tmp_path / "sc_overflow.tif")
    with rasterio.open(
        sc_ov_path,
        "w",
        driver="GTiff",
        height=1,
        width=1,
        count=1,
        dtype="float64",
        crs="EPSG:32648",
        transform=from_origin(500000.0, 1800000.0, 10.0, 10.0),
    ) as dst:
        dst.write(np.array([[[1e308]]], dtype=np.float64))
        dst.scales = (2.0,)
        dst.offsets = (0.0,)
    with pytest.raises(ValueError, match="outside float32 range"):
        interpolate_temporal_stack(
            [sc_ov_path, big_b], str(tmp_path / "sc_ov_out"), dates=[0, 1]
        )
    cm_clr = _write_tif(tmp_path / "cm_clr.tif", np.array([[0]], dtype=np.uint8))
    cm_cld = _write_tif(tmp_path / "cm_cld.tif", np.array([[1]], dtype=np.uint8))
    outs_masked_big = interpolate_temporal_stack(
        [big_b, big_a, big_c],
        str(tmp_path / "big_masked"),
        dates=[0, 1, 2],
        cloud_mask_paths=[cm_clr, cm_cld, cm_clr],
    )
    with rasterio.open(outs_masked_big[1]) as dbm:
        assert dbm.read(1)[0, 0] == pytest.approx(20.0, abs=1e-4)

    # 4b. Extrapolation with extreme dates [-1e308, 0, 1e308] under errstate(over='raise')
    ext_0 = _write_tif(tmp_path / "ext0.tif", np.array([[10.0]], dtype=np.float32))
    ext_1 = _write_tif(tmp_path / "ext1.tif", np.array([[np.nan]], dtype=np.float32))
    ext_2 = _write_tif(tmp_path / "ext2.tif", np.array([[np.nan]], dtype=np.float32))
    with np.errstate(over="raise"):
        outs_ext = interpolate_temporal_stack(
            [ext_0, ext_1, ext_2],
            str(tmp_path / "ext_over"),
            dates=[-1e308, 0.0, 1e308],
            extrapolate=True,
            max_gap_days=1e308,
        )
    with rasterio.open(outs_ext[1]) as de1, rasterio.open(outs_ext[2]) as de2:
        assert de1.read(1)[0, 0] == pytest.approx(10.0)
        assert np.isnan(de2.read(1)[0, 0])

    # 5. Stale regular .msk/.aux.xml sidecars are cleaned on re-run;
    #    directory sidecars still raise ValueError
    msk_dir = tmp_path / "msk_dir"
    msk_dir.mkdir()
    stale_msk = msk_dir / "us0_filled.tif.msk"
    stale_msk.write_text("dummy", encoding="utf-8")
    stale_aux = msk_dir / "us0_filled.tif.aux.xml"
    stale_aux.write_text("<PAMDataset/>", encoding="utf-8")
    outs_clean_sc = interpolate_temporal_stack([t_0, t_2], str(msk_dir), dates=[0, 1])
    assert len(outs_clean_sc) == 2
    assert not stale_msk.exists()
    assert not stale_aux.exists()

    bad_sc_dir = tmp_path / "bad_sc_dir"
    bad_sc_dir.mkdir()
    (bad_sc_dir / "us0_filled.tif.aux.xml").mkdir()
    with pytest.raises(ValueError, match="sidecar"):
        interpolate_temporal_stack([t_0, t_2], str(bad_sc_dir), dates=[0, 1])

    # 6. KeyboardInterrupt mid-commit rolls back existing outputs cleanly
    ki_dir = tmp_path / "ki_dir"
    ki_dir.mkdir()
    ex_0 = ki_dir / "us0_filled.tif"
    ex_1 = ki_dir / "us2_filled.tif"
    _write_tif(ex_0, np.array([[77.0]], dtype=np.float32))
    _write_tif(ex_1, np.array([[88.0]], dtype=np.float32))

    real_replace = os.replace
    calls = {"n": 0}

    def _interrupt_on_second_install(src, dst):
        if os.path.basename(src).startswith(".tmp_") and os.path.abspath(
            dst
        ) == os.path.abspath(ex_1):
            calls["n"] += 1
            raise KeyboardInterrupt("simulated ctrl-c")
        return real_replace(src, dst)

    monkeypatch.setattr(os, "replace", _interrupt_on_second_install)
    with pytest.raises(KeyboardInterrupt):
        interpolate_temporal_stack([t_0, t_2], str(ki_dir), dates=[0, 1])
    monkeypatch.undo()

    with rasterio.open(ex_0) as k0, rasterio.open(ex_1) as k1:
        assert k0.read(1)[0, 0] == pytest.approx(77.0)
        assert k1.read(1)[0, 0] == pytest.approx(88.0)


def test_dem_void_slope_cleanup_marker_concurrency_and_perms(tmp_path, monkeypatch):
    """Cover DEM NoData slope edges, .committed cleanup notes, lock serialization, and POSIX mode."""
    # 1. NaN-aware DEM slope near NoData void & exclude_dem_nodata flag + validation
    h, w = 12, 12
    sar_db = np.full((h, w), -9.0, dtype=np.float32)
    sar_db[2:5, 2:5] = -22.0  # Flat floodplain (9 pixels)
    sar_db[7:9, 2:6] = -22.0  # Steep cliff edge (row 8 borders DEM NoData at row 9)
    sar_db[10, 8] = -22.0  # Dark target inside DEM NoData void

    dem = np.zeros((h, w), dtype=np.float32)
    dem[8, :] = 20.0  # Steep 63.4 deg slope between row 7 (0m) and row 8 (20m)
    dem[9:, :] = -9999.0  # DEM NoData starting right after row 8

    sar_tif = _write_tif(
        tmp_path / "void_sar.tif", db_to_linear(sar_db).astype(np.float32)
    )
    dem_tif = _write_tif(tmp_path / "void_dem.tif", dem, nodata=-9999.0)

    res_excl = detect_sar_flood(
        sar_tif,
        str(tmp_path / "void_excl.tif"),
        method="threshold",
        threshold=-15.0,
        speckle_method=None,
        dem_path=dem_tif,
        max_slope_deg=10.0,
        exclude_dem_nodata=True,
    )
    assert res_excl["flood_pixels"] == 9

    res_keep = detect_sar_flood(
        sar_tif,
        str(tmp_path / "void_keep.tif"),
        method="threshold",
        threshold=-15.0,
        speckle_method=None,
        dem_path=dem_tif,
        max_slope_deg=10.0,
        exclude_dem_nodata=False,
    )
    # Row 8 cliff edge is still excluded via one-sided slope; void pixel (10, 8) is kept
    assert res_keep["flood_pixels"] == 10

    for bad_slope in (-1.0, float("nan"), True):
        with pytest.raises(ValueError, match="max_slope_deg"):
            detect_sar_flood(
                sar_tif,
                str(tmp_path / "bad_slope.tif"),
                method="threshold",
                threshold=-15.0,
                speckle_method=None,
                dem_path=dem_tif,
                max_slope_deg=bad_slope,
            )

    # 2. Interrupt during post-commit backup cleanup preserves .committed & adds note
    t_0 = _write_tif(tmp_path / "c0.tif", np.array([[10.0]], dtype=np.float32))
    t_1 = _write_tif(tmp_path / "c1.tif", np.array([[30.0]], dtype=np.float32))
    clean_dir = tmp_path / "ki_cleanup_dir"
    clean_dir.mkdir()
    ex_0 = clean_dir / "c0_filled.tif"
    ex_1 = clean_dir / "c1_filled.tif"
    _write_tif(ex_0, np.array([[77.0]], dtype=np.float32))
    _write_tif(ex_1, np.array([[88.0]], dtype=np.float32))

    real_remove = os.remove

    def _interrupt_bak_cleanup(path, *args, **kwargs):
        p_str = os.fspath(path)
        if ".geoai_bak_" in p_str and p_str.endswith(".tif"):
            raise KeyboardInterrupt("simulated cleanup interrupt")
        return real_remove(path, *args, **kwargs)

    monkeypatch.setattr(os, "remove", _interrupt_bak_cleanup)
    with pytest.raises(KeyboardInterrupt) as exc_info:
        interpolate_temporal_stack([t_0, t_1], str(clean_dir), dates=[0, 1])
    monkeypatch.undo()

    notes = " ".join(getattr(exc_info.value, "__notes__", []))
    assert "committed outputs" in notes
    with rasterio.open(ex_0) as o0, rasterio.open(ex_1) as o1:
        assert o0.read(1)[0, 0] == pytest.approx(10.0)
        assert o1.read(1)[0, 0] == pytest.approx(30.0)
    bak_dirs = [
        d
        for d in clean_dir.iterdir()
        if d.is_dir() and d.name.startswith(".geoai_bak_")
    ]
    assert len(bak_dirs) == 1
    assert (bak_dirs[0] / ".committed").is_file()

    # Subsequent run automatically sweeps committed backup directory
    interpolate_temporal_stack([t_0, t_1], str(clean_dir), dates=[0, 1])
    assert not any(d.name.startswith(".geoai_bak_") for d in clean_dir.iterdir())

    # 3. Concurrent publications to shared destination names never mix generations
    src_a = tmp_path / "src_a"
    src_b = tmp_path / "src_b"
    conc_out = tmp_path / "conc_out"
    src_a.mkdir()
    src_b.mkdir()
    a0 = _write_tif(src_a / "scene0.tif", np.array([[10.0]], dtype=np.float32))
    a1 = _write_tif(src_a / "scene1.tif", np.array([[10.0]], dtype=np.float32))
    b0 = _write_tif(src_b / "scene0.tif", np.array([[90.0]], dtype=np.float32))
    b1 = _write_tif(src_b / "scene1.tif", np.array([[90.0]], dtype=np.float32))

    real_replace = os.replace

    def _slow_replace(src, dst):
        res = real_replace(src, dst)
        if os.path.basename(os.fspath(src)).startswith(".tmp_0000_"):
            time.sleep(0.05)
        return res

    monkeypatch.setattr(os, "replace", _slow_replace)
    start_barrier = threading.Barrier(2)
    errors = []

    def _worker(paths):
        try:
            start_barrier.wait(timeout=5.0)
            interpolate_temporal_stack(paths, str(conc_out), dates=[0, 1])
        except BaseException as err:  # pragma: no cover
            errors.append(err)

    th1 = threading.Thread(target=_worker, args=([a0, a1],))
    th2 = threading.Thread(target=_worker, args=([b0, b1],))
    th1.start()
    th2.start()
    th1.join(timeout=30.0)
    th2.join(timeout=30.0)
    monkeypatch.undo()

    assert not errors
    with (
        rasterio.open(conc_out / "scene0_filled.tif") as cs0,
        rasterio.open(conc_out / "scene1_filled.tif") as cs1,
    ):
        v0 = float(cs0.read(1)[0, 0])
        v1 = float(cs1.read(1)[0, 0])
        assert v0 == pytest.approx(v1)
        assert v0 in (pytest.approx(10.0), pytest.approx(90.0))

    # 4. POSIX outputs follow process umask rather than restrictive 0o600
    if os.name == "posix":
        cur_umask = os.umask(0o022)
        os.umask(cur_umask)
        expected_mode = 0o666 & ~cur_umask
        assert (os.stat(tmp_path / "void_excl.tif").st_mode & 0o777) == expected_mode
        assert (
            os.stat(conc_out / "scene0_filled.tif").st_mode & 0o777
        ) == expected_mode

    # 5. Missing geopandas fails up-front before writing raster output
    missing_vec_out = tmp_path / "no_gpd_raster.tif"
    missing_vec_geojson = tmp_path / "no_gpd_vec.geojson"
    monkeypatch.setitem(sys.modules, "geopandas", None)
    with pytest.raises(ImportError, match="geopandas") as gpd_exc:
        detect_sar_flood(
            sar_tif,
            str(missing_vec_out),
            method="threshold",
            threshold=-15.0,
            speckle_method=None,
            vector_output_path=str(missing_vec_geojson),
        )
    monkeypatch.undo()
    assert "pip install" in str(gpd_exc.value)
    assert not os.path.exists(missing_vec_out)


def test_sidecar_cleanup_1x1_dem_marker_and_posix_permissions(tmp_path, monkeypatch):
    """Cover sidecar cleanup, 1x1 DEM slope, temp locks, atomic marker, vector write, and POSIX mode."""
    # 1. detect_sar_flood cleans stale regular .msk/.ovr/.aux.xml sidecars on re-run,
    #    while rejecting directory sidecars without overwriting the existing output
    sar_2x2 = _write_tif(
        tmp_path / "sar_2x2.tif",
        db_to_linear(np.full((2, 2), -22.0, dtype=np.float32)).astype(np.float32),
    )
    existing_flood = tmp_path / "flood_existing.tif"
    _write_tif(existing_flood, np.full((2, 2), 9, dtype=np.uint8))
    msk_sidecar = tmp_path / "flood_existing.tif.msk"
    msk_sidecar.write_text("stale", encoding="utf-8")
    aux_sidecar = tmp_path / "flood_existing.tif.aux.xml"
    aux_sidecar.write_text("<PAMDataset/>", encoding="utf-8")
    ovr_sidecar = tmp_path / "flood_existing.tif.ovr"
    ovr_sidecar.write_text("stale", encoding="utf-8")
    detect_sar_flood(
        sar_2x2,
        str(existing_flood),
        method="threshold",
        threshold=-15.0,
        speckle_method=None,
    )
    assert not msk_sidecar.exists()
    assert not aux_sidecar.exists()
    assert not ovr_sidecar.exists()
    assert not any(p.name.startswith(".geoai_lock_") for p in tmp_path.iterdir())
    with rasterio.open(existing_flood) as src:
        assert int(src.read(1)[0, 0]) == 1

    _write_tif(existing_flood, np.full((2, 2), 9, dtype=np.uint8))
    dir_sidecar = tmp_path / "flood_existing.tif.msk"
    dir_sidecar.mkdir()
    with pytest.raises(ValueError, match="sidecar"):
        detect_sar_flood(
            sar_2x2,
            str(existing_flood),
            method="threshold",
            threshold=-15.0,
            speckle_method=None,
        )
    with rasterio.open(existing_flood) as src:
        assert int(src.read(1)[0, 0]) == 9
    dir_sidecar.rmdir()

    # 2. 1x1 aligned DEM has undefined slope (excluded by default, kept when disabled)
    sar_1x1 = _write_tif(
        tmp_path / "sar_1x1.tif",
        db_to_linear(np.array([[-22.0]], dtype=np.float32)).astype(np.float32),
    )
    dem_1x1 = _write_tif(tmp_path / "dem_1x1.tif", np.array([[50.0]], dtype=np.float32))
    res_1x1_excl = detect_sar_flood(
        sar_1x1,
        str(tmp_path / "out_1x1_excl.tif"),
        method="threshold",
        threshold=-15.0,
        speckle_method=None,
        dem_path=dem_1x1,
        exclude_dem_nodata=True,
    )
    assert res_1x1_excl["flood_pixels"] == 0
    res_1x1_keep = detect_sar_flood(
        sar_1x1,
        str(tmp_path / "out_1x1_keep.tif"),
        method="threshold",
        threshold=-15.0,
        speckle_method=None,
        dem_path=dem_1x1,
        exclude_dem_nodata=False,
    )
    assert res_1x1_keep["flood_pixels"] == 1

    # 3. interpolate_temporal_stack cleans regular .ovr/.OVR sidecars & keeps locks out of output_dir
    t0 = _write_tif(tmp_path / "m0.tif", np.array([[10.0]], dtype=np.float32))
    t1 = _write_tif(tmp_path / "m1.tif", np.array([[30.0]], dtype=np.float32))
    for idx, ext_case in enumerate((".ovr", ".OVR")):
        side_dir = tmp_path / f"side_{idx}"
        side_dir.mkdir()
        stale_ovr = side_dir / f"m0_filled.tif{ext_case}"
        stale_ovr.write_text("stale", encoding="utf-8")
        interpolate_temporal_stack([t0, t1], str(side_dir), dates=[0, 1])
        assert not stale_ovr.exists()
        assert not any(p.name.startswith(".geoai_lock_") for p in side_dir.iterdir())
        bad_dir = tmp_path / f"side_dir_{idx}"
        bad_dir.mkdir()
        (bad_dir / f"m0_filled.tif{ext_case}").mkdir()
        with pytest.raises(ValueError, match="sidecar"):
            interpolate_temporal_stack([t0, t1], str(bad_dir), dates=[0, 1])

    # 4. Provisional marker fsync failure rolls back and leaves no .committed marker
    fsync_dir = tmp_path / "fsync_dir"
    fsync_dir.mkdir()
    fx0 = fsync_dir / "m0_filled.tif"
    fx1 = fsync_dir / "m1_filled.tif"
    _write_tif(fx0, np.array([[77.0]], dtype=np.float32))
    _write_tif(fx1, np.array([[88.0]], dtype=np.float32))

    def _fail_fsync(_fd):
        raise OSError("simulated fsync error")

    monkeypatch.setattr(os, "fsync", _fail_fsync)
    with pytest.raises(OSError, match="fsync"):
        interpolate_temporal_stack([t0, t1], str(fsync_dir), dates=[0, 1])
    monkeypatch.undo()

    assert not any(p.name.startswith(".geoai_lock_") for p in fsync_dir.iterdir())
    with rasterio.open(fx0) as s0, rasterio.open(fx1) as s1:
        assert float(s0.read(1)[0, 0]) == pytest.approx(77.0)
        assert float(s1.read(1)[0, 0]) == pytest.approx(88.0)
    assert not any(
        (d / ".committed").exists() for d in fsync_dir.iterdir() if d.is_dir()
    )

    # 5. Cleanup PermissionError still returns paths; next sweep preserves unrelated file
    perm_dir = tmp_path / "perm_cleanup_dir"
    perm_dir.mkdir()
    px0 = perm_dir / "m0_filled.tif"
    px1 = perm_dir / "m1_filled.tif"
    _write_tif(px0, np.array([[55.0]], dtype=np.float32))
    _write_tif(px1, np.array([[66.0]], dtype=np.float32))

    real_remove = os.remove

    def _deny_bak_remove(path, *args, **kwargs):
        p_str = os.fspath(path)
        if ".geoai_bak_" in p_str and p_str.endswith(".tif"):
            raise PermissionError("simulated cleanup denial")
        return real_remove(path, *args, **kwargs)

    monkeypatch.setattr(os, "remove", _deny_bak_remove)
    outs = interpolate_temporal_stack([t0, t1], str(perm_dir), dates=[0, 1])
    monkeypatch.undo()

    assert outs == [str(px0), str(px1)]
    with rasterio.open(px0) as p0_src, rasterio.open(px1) as p1_src:
        assert float(p0_src.read(1)[0, 0]) == pytest.approx(10.0)
        assert float(p1_src.read(1)[0, 0]) == pytest.approx(30.0)
    bak_dirs = [
        d for d in perm_dir.iterdir() if d.is_dir() and d.name.startswith(".geoai_bak_")
    ]
    assert len(bak_dirs) == 1
    assert (bak_dirs[0] / ".committed").is_file()
    unrelated = bak_dirs[0] / "keep_me.txt"
    unrelated.write_text("unrelated", encoding="utf-8")

    interpolate_temporal_stack([t0, t1], str(perm_dir), dates=[0, 1])
    assert unrelated.is_file()
    assert not (bak_dirs[0] / ".committed").exists()

    # 6. Restrictive POSIX 0o600 & 0o400 destination permissions preserved on overwrite
    if os.name == "posix":
        os.chmod(existing_flood, 0o600)
        detect_sar_flood(
            sar_2x2,
            str(existing_flood),
            method="threshold",
            threshold=-15.0,
            speckle_method=None,
        )
        assert (os.stat(existing_flood).st_mode & 0o777) == 0o600

        def _fail_chmod(_path, _mode):
            raise PermissionError("simulated chmod failure")

        old_umask = os.umask(0o022)
        try:
            monkeypatch.setattr(os, "chmod", _fail_chmod)
            with pytest.raises(PermissionError):
                detect_sar_flood(
                    sar_2x2,
                    str(existing_flood),
                    method="threshold",
                    threshold=-15.0,
                    speckle_method=None,
                )
        finally:
            monkeypatch.undo()
            os.umask(old_umask)
        assert (os.stat(existing_flood).st_mode & 0o777) == 0o600

        # Read-only 0o400 existing destination overwrites cleanly & keeps 0o400
        ro_flood = tmp_path / "ro_flood.tif"
        _write_tif(ro_flood, np.full((2, 2), 9, dtype=np.uint8))
        os.chmod(ro_flood, 0o400)
        detect_sar_flood(
            sar_2x2,
            str(ro_flood),
            method="threshold",
            threshold=-15.0,
            speckle_method=None,
        )
        assert (os.stat(ro_flood).st_mode & 0o777) == 0o400

        os.chmod(px0, 0o400)
        interpolate_temporal_stack([t0, t1], str(perm_dir), dates=[0, 1])
        assert (os.stat(px0).st_mode & 0o777) == 0o400

    # 7. Clear-mask NoData pixel (255 != 0) still marks a temporal gap;
    #    cloud-mask nodata=0 is rejected upfront
    t_mid = _write_tif(tmp_path / "m_mid.tif", np.array([[99.0]], dtype=np.float32))
    cm_ok = _write_tif(
        tmp_path / "cm_ok.tif", np.array([[1]], dtype=np.uint8), nodata=255
    )
    cm_nd = _write_tif(
        tmp_path / "cm_nd.tif", np.array([[255]], dtype=np.uint8), nodata=255
    )
    outs_mnd = interpolate_temporal_stack(
        [t0, t_mid, t1],
        str(tmp_path / "mask_nodata_out"),
        dates=[0, 1, 2],
        cloud_mask_paths=[cm_ok, cm_nd, cm_ok],
        mask_type="clear",
    )
    with rasterio.open(outs_mnd[1]) as sm:
        assert float(sm.read(1)[0, 0]) == pytest.approx(20.0)

    cm_zero_nd = _write_tif(
        tmp_path / "cm_zero_nd.tif", np.array([[0]], dtype=np.uint8), nodata=0
    )
    with pytest.raises(ValueError, match="nodata=0"):
        interpolate_temporal_stack(
            [t0, t1],
            str(tmp_path / "cloud_nd0_out"),
            dates=[0, 1],
            cloud_mask_paths=[cm_zero_nd, cm_zero_nd],
            mask_type="cloud",
        )

    # 8. Invalid max_flood_db validates up-front before touching input rasters
    with pytest.raises(ValueError, match="max_flood_db"):
        detect_sar_flood(
            str(tmp_path / "does_not_exist.tif"),
            str(tmp_path / "never_written.tif"),
            max_flood_db=float("nan"),
        )

    # 9. Suffix path separators and reserved lock filename are rejected
    for bad_suffix in ("../escape", "sub/dir"):
        with pytest.raises(ValueError, match="path separators"):
            interpolate_temporal_stack(
                [t0, t1], str(tmp_path / "bad_suf"), dates=[0, 1], suffix=bad_suffix
            )
    lock_src_dir = tmp_path / "lock_src"
    lock_src_dir.mkdir()
    lock_named_tif = _write_tif(
        lock_src_dir / ".geoai_lock_reserved.lock",
        np.array([[10.0]], dtype=np.float32),
    )
    with pytest.raises(ValueError, match="reserved internal name"):
        interpolate_temporal_stack(
            [lock_named_tif, t1],
            str(tmp_path / "lock_collide"),
            dates=[0, 1],
            suffix="",
        )

    # 10. Failed first-publication rollback reports unremovable new outputs
    rb_fail_dir = tmp_path / "rb_fail_dir"
    real_replace = os.replace
    real_remove_rb = os.remove

    def _fail_second_install(src, dst):
        if os.path.basename(os.fspath(src)).startswith(".tmp_0001_"):
            raise OSError("simulated second install failure")
        return real_replace(src, dst)

    def _deny_first_cleanup(path, *args, **kwargs):
        if os.path.abspath(os.fspath(path)) == os.path.abspath(
            rb_fail_dir / "m0_filled.tif"
        ):
            raise PermissionError("simulated cleanup denial")
        return real_remove_rb(path, *args, **kwargs)

    monkeypatch.setattr(os, "replace", _fail_second_install)
    monkeypatch.setattr(os, "remove", _deny_first_cleanup)
    with pytest.raises(RuntimeError, match="partially installed outputs"):
        interpolate_temporal_stack([t0, t1], str(rb_fail_dir), dates=[0, 1])
    monkeypatch.undo()

    # 11. Offset-bearing ISO filenames sort by UTC instant & reject mixed naive/aware
    iso_a = _write_tif(
        tmp_path / "scene_2025-01-01T08-00-00+02-00.tif",
        np.array([[10.0]], dtype=np.float32),
    )
    iso_b = _write_tif(
        tmp_path / "scene_2025-01-01T07-00-00+00-00.tif",
        np.array([[np.nan]], dtype=np.float32),
    )
    iso_c = _write_tif(
        tmp_path / "scene_2025-01-01T09-00-00+01-00.tif",
        np.array([[30.0]], dtype=np.float32),
    )
    outs_iso = interpolate_temporal_stack(
        [iso_b, iso_c, iso_a], str(tmp_path / "iso_tz_out")
    )
    with rasterio.open(outs_iso[0]) as sb:
        assert float(sb.read(1)[0, 0]) == pytest.approx(20.0)

    naive_s = _write_tif(
        tmp_path / "scene_2025-01-01T06-30-00.tif",
        np.array([[15.0]], dtype=np.float32),
    )
    with pytest.raises(ValueError, match="Cannot mix timezone-naive"):
        interpolate_temporal_stack([iso_a, naive_s], str(tmp_path / "iso_mix_out"))

    # 12. Case-insensitive reserved lock name and active recovery-input preservation
    lock_src_upper = tmp_path / "lock_src_upper"
    lock_src_upper.mkdir()
    upper_lock_tif = _write_tif(
        lock_src_upper / ".GEOAI_LOCK_RESERVED.LOCK",
        np.array([[10.0]], dtype=np.float32),
    )
    with pytest.raises(ValueError, match="reserved internal name"):
        interpolate_temporal_stack(
            [upper_lock_tif, t1],
            str(tmp_path / "lock_upper_collide"),
            dates=[0, 1],
            suffix="",
        )

    # 13. Invalid UTC offsets (+0099, +2500) raise ValueError without fallback
    for bad_tz in ("+0099", "+2500"):
        bad_tz_tif = _write_tif(
            tmp_path / f"S2_20250101T080000{bad_tz}.tif",
            np.array([[10.0]], dtype=np.float32),
        )
        with pytest.raises(ValueError, match="Invalid UTC offset"):
            interpolate_temporal_stack(
                [bad_tz_tif, iso_a], str(tmp_path / f"bad_tz_{bad_tz[1:]}")
            )

    # 14. Active recovery-input preservation (including samefile aliases)
    rec_dir = tmp_path / "rec_dir"
    rec_bak = rec_dir / ".geoai_bak_retained"
    rec_bak.mkdir(parents=True)
    kept_bak_tif = _write_tif(
        rec_bak / "0000.tif", np.array([[12.0]], dtype=np.float32)
    )
    (rec_bak / ".committed").write_text('{"files": ["0000.tif"]}\n', encoding="utf-8")
    alias_dir = tmp_path / "rec_alias_dir"
    alias_dir.mkdir()
    alias_tif = alias_dir / "alias.TIF"
    os.link(kept_bak_tif, alias_tif)
    outs_rec = interpolate_temporal_stack(
        [str(alias_tif), t1], str(rec_dir), dates=[0, 1], suffix="_rec"
    )
    assert len(outs_rec) == 2
    assert os.path.isfile(kept_bak_tif)
    assert (rec_bak / ".committed").is_file()


def test_lock_timeout_atomic_vector_and_scipy_guard(tmp_path, monkeypatch):
    """Cover lock contention timeout, vector-before-raster atomicity, and scipy error."""
    import errno
    import geopandas as gpd
    from geoai.tools._io import publish_locks
    from geoai.tools.sar import _require_scipy_ndimage

    # 1. publish_locks raises TimeoutError instead of hanging under persistent contention
    target = str(tmp_path / "lock_target.tif")
    if os.name == "nt":
        import msvcrt

        def _always_busy(*_args, **_kwargs):
            raise OSError(errno.EACCES, "busy")

        monkeypatch.setattr(msvcrt, "locking", _always_busy)
    else:
        import fcntl

        def _always_busy(*_args, **_kwargs):
            raise OSError(errno.EAGAIN, "busy")

        monkeypatch.setattr(fcntl, "flock", _always_busy)

    with pytest.raises(TimeoutError, match="Timed out"):
        with publish_locks([target], timeout=0.05):
            pass
    monkeypatch.undo()

    # 2. Vector export writes atomically before raster mask; vector error aborts raster
    sar_vec_in = _write_tif(
        tmp_path / "sar_vec_in.tif",
        db_to_linear(np.full((4, 4), -22.0, dtype=np.float32)).astype(np.float32),
    )
    vec_out = tmp_path / "flood_polys.geojson"
    ras_out = tmp_path / "flood_ras.tif"

    def _fail_to_file(self, *_args, **_kwargs):
        raise IOError("simulated vector failure")

    monkeypatch.setattr(gpd.GeoDataFrame, "to_file", _fail_to_file)
    with pytest.raises(IOError, match="simulated vector failure"):
        detect_sar_flood(
            sar_vec_in,
            str(ras_out),
            method="threshold",
            threshold=-15.0,
            speckle_method=None,
            vector_output_path=str(vec_out),
        )
    monkeypatch.undo()
    assert not vec_out.exists()
    assert not ras_out.exists()

    res_vec = detect_sar_flood(
        sar_vec_in,
        str(ras_out),
        method="threshold",
        threshold=-15.0,
        speckle_method=None,
        vector_output_path=str(vec_out),
    )
    assert res_vec["vector_output_path"] == str(vec_out)
    assert vec_out.is_file()
    assert ras_out.is_file()
    assert len(gpd.read_file(vec_out)) == 1
    assert not any(p.name.startswith(".geoai_lock_") for p in tmp_path.iterdir())

    # 3. Missing scipy raises clear ImportError with install guidance
    monkeypatch.setitem(sys.modules, "scipy.ndimage", None)
    with pytest.raises(ImportError, match="pip install scipy"):
        _require_scipy_ndimage()
    monkeypatch.undo()


def test_refined_lee_void_edge_and_band_descriptions(tmp_path):
    """Verify Refined Lee smooths near NoData edges and temporal fill keeps band names."""
    arr = np.full((7, 7), np.nan, dtype=np.float64)
    arr[2:5, 1:3] = 0.25
    arr[3, 3] = 0.35  # Mild speckle spike bordering NoData on 3 sides
    filt = speckle_filter(arr, method="refined_lee", window_size=3, enl=4.0)
    assert np.isfinite(filt[3, 3])
    assert 0.25 < filt[3, 3] < 0.33

    isolated = np.full((5, 5), np.nan, dtype=np.float64)
    isolated[2, 2] = 0.5
    filt_iso = speckle_filter(isolated, method="refined_lee", window_size=3, enl=4.0)
    assert filt_iso[2, 2] == pytest.approx(0.5)

    p0 = str(tmp_path / "desc_0.tif")
    p1 = str(tmp_path / "desc_1.tif")
    for p, val in ((p0, 1.0), (p1, 3.0)):
        with rasterio.open(
            p,
            "w",
            driver="GTiff",
            height=2,
            width=2,
            count=2,
            dtype="float32",
            crs="EPSG:32648",
            transform=from_origin(500000.0, 1800000.0, 10.0, 10.0),
        ) as dst:
            dst.write(np.full((2, 2), val, dtype=np.float32), 1)
            dst.write(np.full((2, 2), val * 2.0, dtype=np.float32), 2)
            dst.set_band_description(1, "B4")
            dst.set_band_description(2, "B8")

    outs = interpolate_temporal_stack(
        [p0, p1], str(tmp_path / "desc_out"), dates=[0, 1], bands=[2, 1]
    )
    with rasterio.open(outs[0]) as src:
        assert src.descriptions == ("B8", "B4")


def test_threshold_validation_joint_rollback_and_parallel_locks(tmp_path, monkeypatch):
    """Cover strict threshold validation, joint publish rollback, and concurrent locks."""
    from geoai.tools._io import publish_locks

    # 1. Non-numeric and bool thresholds raise ValueError before opening rasters
    for bad_thr in (True, False, "bad", float("nan")):
        with pytest.raises(ValueError, match="threshold"):
            detect_sar_flood(
                str(tmp_path / "missing_sar.tif"),
                str(tmp_path / "never.tif"),
                method="threshold",
                threshold=bad_thr,
            )

    # 2. Vector install failure rolls back newly installed or pre-existing raster
    sar_in = _write_tif(
        tmp_path / "joint_in.tif",
        db_to_linear(np.full((3, 3), -22.0, dtype=np.float32)).astype(np.float32),
    )
    ras_out = tmp_path / "joint_ras.tif"
    vec_out = tmp_path / "joint_vec.geojson"
    _write_tif(ras_out, np.full((3, 3), 7, dtype=np.uint8))

    real_replace = os.replace

    def _fail_vec_replace(src, dst):
        if os.path.basename(os.fspath(src)).startswith("joint_vec"):
            raise OSError("simulated vector replace error")
        return real_replace(src, dst)

    monkeypatch.setattr(os, "replace", _fail_vec_replace)
    with pytest.raises(OSError, match="simulated vector replace error"):
        detect_sar_flood(
            sar_in,
            str(ras_out),
            method="threshold",
            threshold=-15.0,
            speckle_method=None,
            vector_output_path=str(vec_out),
        )
    monkeypatch.undo()
    assert not vec_out.exists()
    with rasterio.open(ras_out) as rsrc:
        assert int(rsrc.read(1)[0, 0]) == 7

    # 3. Distinct destination locks do not serialize each other across threads
    path_a = str(tmp_path / "parallel_a.tif")
    path_b = str(tmp_path / "parallel_b.tif")
    barrier = threading.Barrier(2)
    errs = []

    def _hold_lock(p):
        try:
            with publish_locks([p], timeout=5.0):
                barrier.wait(timeout=2.0)
        except BaseException as exc:  # pragma: no cover
            errs.append(exc)

    ta = threading.Thread(target=_hold_lock, args=(path_a,))
    tb = threading.Thread(target=_hold_lock, args=(path_b,))
    ta.start()
    tb.start()
    ta.join(timeout=5.0)
    tb.join(timeout=5.0)
    assert not errs


def test_sar_float32_overflow_promotion_and_single_band_geotiff_nodata(tmp_path):
    """Verify float32 overflow promotion and single-band GeoTIFF nodata handling."""
    # 1. Extreme ratio and dB speckle inputs stay finite without float32 overflow to inf
    vv_big = np.array([[1e20]], dtype=np.float32)
    vh_tiny = np.array([[1e-25]], dtype=np.float32)
    ratio = calculate_sar_indices(vv_big, vh_tiny, index="vv_vh_ratio")
    assert ratio.dtype == np.float64
    assert np.isfinite(ratio[0, 0])
    assert ratio[0, 0] == pytest.approx(1e45)

    filt_big = speckle_filter(
        np.full((3, 3), 400.0, dtype=np.float32),
        method="boxcar",
        window_size=3,
        is_db=True,
    )
    assert isinstance(filt_big, np.ndarray)
    assert filt_big.dtype == np.float32
    assert filt_big[1, 1] == pytest.approx(400.0, abs=1e-4)

    big_ratio_out = tmp_path / "big_ratio.tif"
    calculate_sar_indices(
        _write_tif(tmp_path / "vv_big.tif", np.array([[1e20]], dtype=np.float32)),
        _write_tif(tmp_path / "vh_tiny.tif", np.array([[1e-25]], dtype=np.float32)),
        index="vv_vh_ratio",
        output_path=str(big_ratio_out),
    )
    with rasterio.open(big_ratio_out) as br_src:
        assert br_src.dtypes[0] == "float64"
        assert np.isfinite(br_src.read(1)[0, 0])

    # 2. Multi-band GeoTIFF with numeric nodata & band=1 writes 1-band NaN GeoTIFF
    mb_path = tmp_path / "mb_nodata.tif"
    b1 = np.full((4, 4), -12.0, dtype=np.float32)
    b1[0, 0] = -9999.0
    b2 = np.full((4, 4), -18.0, dtype=np.float32)
    _write_tif(mb_path, np.stack([b1, b2], axis=0), nodata=-9999.0)
    out_1b = tmp_path / "out_1b.tif"
    speckle_filter(
        str(mb_path),
        method="lee",
        window_size=3,
        enl=4.0,
        is_db=True,
        band=1,
        output_path=str(out_1b),
    )
    with rasterio.open(out_1b) as osrc:
        assert osrc.count == 1
        assert np.isnan(osrc.nodata)
        data = osrc.read(1)
        assert np.isnan(data[0, 0])
        assert data[2, 2] == pytest.approx(-12.0, abs=1e-4)


def test_shapefile_staged_commit_and_single_scene_otsu_warning(
    tmp_path, monkeypatch, caplog
):
    """Verify Shapefile staged commit/rollback and single-scene Otsu high-dB warning."""
    import logging
    import geopandas as gpd

    sar_in = _write_tif(
        tmp_path / "shp_in.tif",
        db_to_linear(np.full((4, 4), -22.0, dtype=np.float32)).astype(np.float32),
    )
    ras_out = tmp_path / "shp_ras.tif"
    shp_out = tmp_path / "shp_vec.shp"

    # 1. Simulated .dbf replace failure rolls back both raster and .shp sidecars
    real_replace = os.replace

    def _fail_dbf_replace(src, dst):
        if os.fspath(src).lower().endswith(".dbf"):
            raise OSError("simulated dbf replace error")
        return real_replace(src, dst)

    monkeypatch.setattr(os, "replace", _fail_dbf_replace)
    with pytest.raises(OSError, match="simulated dbf replace error"):
        detect_sar_flood(
            sar_in,
            str(ras_out),
            method="threshold",
            threshold=-15.0,
            speckle_method=None,
            vector_output_path=str(shp_out),
        )
    monkeypatch.undo()
    assert not ras_out.exists()
    assert not shp_out.exists()
    assert not (tmp_path / "shp_vec.dbf").exists()

    # 2. Normal Shapefile export publishes all companions cleanly
    res_shp = detect_sar_flood(
        sar_in,
        str(ras_out),
        method="threshold",
        threshold=-15.0,
        speckle_method=None,
        vector_output_path=str(shp_out),
    )
    assert res_shp["vector_output_path"] == str(shp_out)
    assert ras_out.is_file()
    assert shp_out.is_file()
    assert (tmp_path / "shp_vec.dbf").is_file()
    assert len(gpd.read_file(shp_out)) == 1
    assert not any(p.name.startswith(".geoai_stage_") for p in tmp_path.iterdir())
    assert not any(p.name.startswith(".geoai_bak_") for p in tmp_path.iterdir())

    # 3. Single-scene Otsu on all-land scene (> -12 dB) logs warning
    land_db = np.tile(np.array([[-10.0, -6.0]], dtype=np.float32), (4, 2))
    land_tif = _write_tif(tmp_path / "all_land.tif", db_to_linear(land_db))
    caplog.set_level(logging.WARNING, logger="geoai.tools.sar")
    detect_sar_flood(
        land_tif,
        str(tmp_path / "all_land_out.tif"),
        method="otsu",
        speckle_method=None,
    )
    assert any("max_flood_db" in rec.message for rec in caplog.records)


def test_tiled_otsu_small_flood_and_fallback(tmp_path, caplog):
    """Verify split-based bimodal tiled_otsu beats global Otsu and handles fallback."""
    import logging

    import geoai
    from geoai.tools.sar import DUAL_POL_MODES, FLOOD_METHODS

    assert "tiled_otsu" in FLOOD_METHODS
    assert DUAL_POL_MODES == ("fused", "union", "intersection")
    assert geoai.DUAL_POL_MODES == DUAL_POL_MODES

    rng = np.random.default_rng(7)
    # 128x128 scene with ~3.1% flood pocket (20x25 px) inside noisy land
    scene_db = rng.normal(-9.0, 2.0, size=(128, 128)).astype(np.float32)
    scene_db[10:30, 10:35] = rng.normal(-22.0, 0.8, size=(20, 25)).astype(np.float32)
    sar_tif = _write_tif(tmp_path / "small_flood.tif", scene_db)

    res_global = detect_sar_flood(
        sar_tif,
        str(tmp_path / "global_otsu.tif"),
        method="otsu",
        is_db=True,
        speckle_method=None,
    )
    res_tiled = detect_sar_flood(
        sar_tif,
        str(tmp_path / "tiled_otsu.tif"),
        method="tiled_otsu",
        is_db=True,
        speckle_method=None,
        tile_size=32,
        min_bimodality=2.0,
    )
    assert res_tiled["method"] == "tiled_otsu"
    assert res_tiled["bimodal_tiles_used"] >= 1
    assert res_tiled["threshold_used"] < -12.0
    # Tiled Otsu hits the true 500-px flood pocket accurately with fewer false positives
    assert abs(res_tiled["flood_pixels"] - 500) < 15
    assert res_tiled["flood_pixels"] <= res_global["flood_pixels"]

    # Unimodal scene falls back to global Otsu with a warning and bimodal_tiles_used=0
    uni_db = rng.normal(-9.0, 0.6, size=(64, 64)).astype(np.float32)
    uni_tif = _write_tif(tmp_path / "unimodal.tif", uni_db)
    caplog.set_level(logging.WARNING, logger="geoai.tools.sar")
    res_fb = detect_sar_flood(
        uni_tif,
        str(tmp_path / "unimodal_out.tif"),
        method="tiled_otsu",
        is_db=True,
        speckle_method=None,
        tile_size=32,
        min_bimodality=3.0,
    )
    assert res_fb["bimodal_tiles_used"] == 0
    assert any("falling back to global Otsu" in r.message for r in caplog.records)

    for bad_ts in (8, True):
        with pytest.raises(ValueError, match="tile_size"):
            detect_sar_flood(
                sar_tif,
                str(tmp_path / "bad_ts.tif"),
                method="tiled_otsu",
                is_db=True,
                tile_size=bad_ts,
            )
    for bad_mb in (0.0, -1.0, float("nan"), True):
        with pytest.raises(ValueError, match="min_bimodality"):
            detect_sar_flood(
                sar_tif,
                str(tmp_path / "bad_mb.tif"),
                method="tiled_otsu",
                is_db=True,
                min_bimodality=bad_mb,
            )


def test_hysteresis_region_growing_and_hole_filling(tmp_path):
    """Verify grow_threshold expands only connected seeds and fills interior holes."""
    db = np.full((24, 24), -8.0, dtype=np.float32)
    # Core deep flood seed
    db[6:14, 6:14] = -21.0
    # Shallow connected fringe (missed by -18 dB core, caught by -13 dB grow)
    db[6:14, 14:17] = -15.0
    # Isolated dry-field dip at -15 dB (must NOT be flagged by hysteresis)
    db[19:21, 19:21] = -15.0
    # Small interior hole (4 px) inside the core flood
    db[9:11, 9:11] = -8.0
    # NoData pixel inside the core flood (must stay NoData=255, never filled)
    db[7, 7] = np.nan
    # Steep DEM blocking one row of the shallow fringe
    dem = np.zeros((24, 24), dtype=np.float32)
    dem[6:14, 16] = 20.0
    sar_tif = _write_tif(tmp_path / "hyst_sar.tif", db, nodata=np.nan)
    dem_tif = _write_tif(tmp_path / "hyst_dem.tif", dem)
    perm = np.zeros((24, 24), dtype=np.uint8)
    perm[12, 12] = 1
    perm_tif = _write_tif(tmp_path / "hyst_perm.tif", perm)

    with pytest.raises(ValueError, match="grow_threshold"):
        detect_sar_flood(
            sar_tif,
            str(tmp_path / "bad_grow.tif"),
            method="threshold",
            threshold=-18.0,
            grow_threshold=-20.0,
            is_db=True,
            speckle_method=None,
        )
    with pytest.raises(ValueError, match="max_hole_pixels"):
        detect_sar_flood(
            sar_tif,
            str(tmp_path / "bad_hole.tif"),
            method="threshold",
            threshold=-18.0,
            max_hole_pixels=-1,
            is_db=True,
            speckle_method=None,
        )

    out_tif = tmp_path / "hyst_out.tif"
    res = detect_sar_flood(
        sar_tif,
        str(out_tif),
        method="threshold",
        threshold=-18.0,
        grow_threshold=-13.0,
        max_hole_pixels=6,
        dem_path=dem_tif,
        max_slope_deg=10.0,
        permanent_water_path=perm_tif,
        is_db=True,
        speckle_method=None,
    )
    with rasterio.open(out_tif) as src:
        mask = src.read(1)
    # Fringe col 14 connected to core is grown; col 16 (steep) is excluded
    assert mask[8, 14] == 1
    assert mask[8, 16] == 0
    # Isolated speckle dip is NOT flagged
    assert mask[19, 19] == 0
    # 4-pixel interior hole is filled
    assert np.all(mask[9:11, 9:11] == 1)
    # NoData pixel stays 255 and permanent water stays 0
    assert mask[7, 7] == 255
    assert mask[12, 12] == 0
    assert res["permanent_water_excluded_pixels"] == 1
    assert res["open_water_pixels"] == int(np.sum(mask == 1))


def test_dual_pol_modes_and_double_bounce_detection(tmp_path):
    """Verify VV+VH fused/union/intersection modes and double-bounce class 2."""
    import geopandas as gpd

    h, w = 24, 24
    pre_vv = np.full((h, w), -9.0, dtype=np.float32)
    pre_vh = np.full((h, w), -16.0, dtype=np.float32)
    dur_vv = pre_vv.copy()
    dur_vh = pre_vh.copy()

    # Region A: calm open-water flood (both VV and VH drop sharply)
    dur_vv[2:7, 2:7] = -21.0
    dur_vh[2:7, 2:7] = -27.0
    # Region B: wind-roughened flood (VV stays bright at -9 dB, VH drops to -26 dB)
    dur_vh[2:7, 10:15] = -26.0
    # Region C: flooded vegetation double-bounce (VV jumps +5 dB, VH rises +1 dB)
    dur_vv[12:17, 2:7] = -4.0
    dur_vh[12:17, 2:7] = -15.0
    # Region D: dense crop canopy growth (VV rises +3.5 dB, VH rises +5 dB) -> reject
    dur_vv[12:17, 10:15] = -5.5
    dur_vh[12:17, 10:15] = -11.0

    pre_vv_p = _write_tif(tmp_path / "pre_vv.tif", pre_vv)
    pre_vh_p = _write_tif(tmp_path / "pre_vh.tif", pre_vh)
    dur_vv_p = _write_tif(tmp_path / "dur_vv.tif", dur_vv)
    dur_vh_p = _write_tif(tmp_path / "dur_vh.tif", dur_vh)

    # Validation checks
    with pytest.raises(ValueError, match="dual_pol_mode"):
        detect_sar_flood(
            dur_vv_p,
            str(tmp_path / "bad_dp.tif"),
            during_vh_path=dur_vh_p,
            dual_pol_mode="invalid",
            is_db=True,
        )
    with pytest.raises(ValueError, match="double_bounce_db requires"):
        detect_sar_flood(
            dur_vv_p,
            str(tmp_path / "bad_db.tif"),
            double_bounce_db=3.0,
            is_db=True,
        )
    with pytest.raises(ValueError, match="pre_vh_path is required"):
        detect_sar_flood(
            dur_vv_p,
            str(tmp_path / "missing_pre_vh.tif"),
            pre_flood_path=pre_vv_p,
            during_vh_path=dur_vh_p,
            is_db=True,
        )
    with pytest.raises(ValueError, match="vh_band must differ"):
        detect_sar_flood(
            dur_vv_p,
            str(tmp_path / "same_band.tif"),
            band=1,
            vh_band=1,
            is_db=True,
        )
    with pytest.raises(ValueError, match="would overwrite an input"):
        detect_sar_flood(
            dur_vv_p,
            dur_vh_p,
            pre_flood_path=pre_vv_p,
            during_vh_path=dur_vh_p,
            pre_vh_path=pre_vh_p,
            is_db=True,
        )

    # Union recovers both Region A and wind-roughened Region B + double-bounce C only
    union_tif = tmp_path / "dp_union.tif"
    union_vec = tmp_path / "dp_union.geojson"
    res_u = detect_sar_flood(
        dur_vv_p,
        str(union_tif),
        pre_flood_path=pre_vv_p,
        during_vh_path=dur_vh_p,
        pre_vh_path=pre_vh_p,
        method="log_ratio",
        threshold=-4.0,
        dual_pol_mode="union",
        double_bounce_db=3.0,
        min_area_pixels=4,
        vector_output_path=str(union_vec),
        is_db=True,
        speckle_method=None,
    )
    assert res_u["dual_pol_mode"] == "union"
    assert res_u["vh_threshold_used"] == -4.0
    assert res_u["open_water_pixels"] == 50  # Region A (25) + Region B (25)
    assert res_u["double_bounce_pixels"] == 25  # Region C only (D rejected)
    assert res_u["flood_pixels"] == 75
    gdf = gpd.read_file(union_vec)
    assert set(gdf["flood_type"].tolist()) == {"open_water", "double_bounce"}

    # Intersection keeps only Region A (both VV and VH drop)
    res_i = detect_sar_flood(
        dur_vv_p,
        str(tmp_path / "dp_inter.tif"),
        pre_flood_path=pre_vv_p,
        during_vh_path=dur_vh_p,
        pre_vh_path=pre_vh_p,
        method="log_ratio",
        threshold=-4.0,
        dual_pol_mode="intersection",
        is_db=True,
        speckle_method=None,
    )
    assert res_i["open_water_pixels"] == 25

    # Fused multi-band input (band=1 VV, vh_band=2 VH) with 2-date baseline Z-score
    mb_pre1 = _write_tif(
        tmp_path / "mb_pre1.tif", np.stack([pre_vv - 0.5, pre_vh - 0.5], axis=0)
    )
    mb_pre2 = _write_tif(
        tmp_path / "mb_pre2.tif", np.stack([pre_vv + 0.5, pre_vh + 0.5], axis=0)
    )
    mb_dur = _write_tif(tmp_path / "mb_dur.tif", np.stack([dur_vv, dur_vh], axis=0))
    res_f = detect_sar_flood(
        mb_dur,
        str(tmp_path / "dp_fused.tif"),
        pre_flood_path=[mb_pre1, mb_pre2],
        band=1,
        vh_band=2,
        method="auto",
        dual_pol_mode="fused",
        double_bounce_db=3.0,
        is_db=True,
        speckle_method=None,
    )
    assert res_f["method"] == "zscore"
    assert res_f["dual_pol_mode"] == "fused"
    assert res_f["open_water_pixels"] == 50
    assert res_f["double_bounce_pixels"] == 25


def test_sar_flood_validation_perm_water_count_and_tile_cap(tmp_path):
    """Verify ignored-arg validation, faithful perm_water count, and tile cap."""
    from geoai.tools.sar import _TILED_OTSU_MAX_TILES, _tiled_otsu_threshold

    rng = np.random.default_rng(19)
    # 1. Silently ignored dual-pol arguments now raise ValueError
    vv = _write_tif(tmp_path / "val_vv.tif", np.full((16, 16), -10.0, dtype=np.float32))
    vh = _write_tif(tmp_path / "val_vh.tif", np.full((16, 16), -17.0, dtype=np.float32))
    with pytest.raises(ValueError, match="vh_max_flood_db"):
        detect_sar_flood(
            vv,
            str(tmp_path / "err_vh_cap.tif"),
            vh_max_flood_db=-20.0,
            is_db=True,
        )
    with pytest.raises(ValueError, match="dual_pol_mode"):
        detect_sar_flood(
            vv,
            str(tmp_path / "err_dp_mode.tif"),
            dual_pol_mode="union",
            is_db=True,
        )
    with pytest.raises(ValueError, match="pre_vh_path requires pre_flood_path"):
        detect_sar_flood(
            vv,
            str(tmp_path / "err_pre_vh_no_pre.tif"),
            during_vh_path=vh,
            pre_vh_path=vh,
            is_db=True,
        )
    with pytest.raises(ValueError, match="pre_vh_path cannot be combined with vh_band"):
        detect_sar_flood(
            vv,
            str(tmp_path / "err_pre_vh_with_vh_band.tif"),
            pre_flood_path=vv,
            vh_band=2,
            pre_vh_path=vh,
            is_db=True,
        )

    # 2. permanent_water_excluded_pixels counts seed, grown fringe, filled hole, and double-bounce
    pre = np.full((24, 24), -9.0, dtype=np.float32)
    dur = pre.copy()
    # Core open-water seed
    dur[4:12, 4:12] = -21.0
    # Hysteresis-grown shallow fringe
    dur[4:12, 12:14] = -15.0
    # Interior hole (2 px) inside core
    dur[7:9, 7] = -9.0
    # Double-bounce patch (+5 dB jump)
    dur[16:20, 4:8] = -4.0

    perm = np.zeros((24, 24), dtype=np.uint8)
    perm[5, 5] = 1  # in seed
    perm[6, 12] = 1  # in hysteresis-grown fringe
    perm[7, 7] = 1  # in interior hole that hole filling would fill
    perm[17, 5] = 1  # in double-bounce patch

    res = detect_sar_flood(
        _write_tif(tmp_path / "pw_dur.tif", dur),
        str(tmp_path / "pw_out.tif"),
        pre_flood_path=_write_tif(tmp_path / "pw_pre.tif", pre),
        method="threshold",
        threshold=-8.0,
        grow_threshold=-4.0,
        max_hole_pixels=6,
        double_bounce_db=3.0,
        permanent_water_path=_write_tif(tmp_path / "pw_mask.tif", perm),
        is_db=True,
        speckle_method=None,
    )
    assert res["permanent_water_excluded_pixels"] == 4
    with rasterio.open(tmp_path / "pw_out.tif") as src:
        out_m = src.read(1)
    assert out_m[5, 5] == 0
    assert out_m[6, 12] == 0
    assert out_m[7, 7] == 0
    assert out_m[17, 5] == 0

    # 3. _tiled_otsu_threshold caps evaluated tiles on large rasters
    big = rng.normal(-9.0, 1.5, size=(600, 600)).astype(np.float32)
    big[0:100, 0:100] = rng.normal(-22.0, 0.8, size=(100, 100)).astype(np.float32)
    valid = np.ones(big.shape, dtype=bool)
    thr, n_tiles = _tiled_otsu_threshold(big, valid, tile_size=16, min_bimodality=2.0)
    assert 1 <= n_tiles <= _TILED_OTSU_MAX_TILES
    assert thr < -12.0


def test_permanent_water_count_ignores_min_area(tmp_path):
    """Excluded permanent-water pixels are counted before min-area filtering."""
    scene = np.full((20, 20), -8.0, dtype=np.float32)
    scene[2:8, 2:8] = -21.0
    scene[15, 15:17] = -21.0  # 2-px patch on permanent water, below min area
    water = np.zeros((20, 20), dtype=np.uint8)
    water[14:17, 14:18] = 1
    res = detect_sar_flood(
        _write_tif(tmp_path / "scene.tif", scene),
        str(tmp_path / "out.tif"),
        method="threshold",
        threshold=-18.0,
        is_db=True,
        speckle_method=None,
        permanent_water_path=_write_tif(tmp_path / "water.tif", water),
        min_area_pixels=5,
    )
    assert res["flood_pixels"] == 36
    assert res["permanent_water_excluded_pixels"] == 2


def test_hole_fill_respects_min_area(tmp_path):
    """Hole filling must not create isolated patches below min_area_pixels."""
    scene = np.full((7, 7), -21.0, dtype=np.float32)
    scene[2:5, 2:5] = -8.0
    water = np.zeros((7, 7), dtype=np.uint8)
    water[2:5, 2:5] = 1
    water[3, 3] = 0
    out = str(tmp_path / "out.tif")
    res = detect_sar_flood(
        _write_tif(tmp_path / "scene.tif", scene),
        out,
        method="threshold",
        threshold=-18.0,
        is_db=True,
        speckle_method=None,
        permanent_water_path=_write_tif(tmp_path / "water.tif", water),
        min_area_pixels=4,
        max_hole_pixels=9,
    )
    assert res["flood_pixels"] == 40
    with rasterio.open(out) as src:
        assert src.read(1)[3, 3] == 0


def test_alignment_tolerance_keeps_absolute_floor(tmp_path):
    """Sub-1e-6 degree offsets on fine geographic grids stay accepted."""
    scene = np.full((16, 16), -8.0, dtype=np.float32)
    scene[4:8, 4:8] = -21.0
    paths = []
    for name, left in (("during.tif", 105.0), ("pre.tif", 105.0 + 5e-7)):
        path = str(tmp_path / name)
        with rasterio.open(
            path,
            "w",
            driver="GTiff",
            height=16,
            width=16,
            count=1,
            dtype="float32",
            crs="EPSG:4326",
            transform=from_origin(left, 10.0, 1e-4, 1e-4),
        ) as dst:
            dst.write(scene if name == "during.tif" else np.full_like(scene, -8.0), 1)
        paths.append(path)
    res = detect_sar_flood(
        paths[0],
        str(tmp_path / "out.tif"),
        pre_flood_path=paths[1],
        is_db=True,
        speckle_method=None,
    )
    assert res["flood_pixels"] == 16


def _dual_pol_scene(tmp_path):
    """Write a VV/VH pair with 8,000 flood pixels and VH 7 dB darker than VV.

    Args:
        tmp_path: Directory to write the GeoTIFFs to.

    Returns:
        Tuple of VV path, VH path, and the boolean flood truth mask.
    """
    rng = np.random.default_rng(0)
    truth = np.zeros((256, 256), dtype=bool)
    truth[100:180, 100:200] = True
    noise = rng.normal(0.0, 1.0, size=(2, 256, 256))
    vv = (np.where(truth, -20.0, -9.0) + noise[0]).astype(np.float32)
    vh = (np.where(truth, -27.0, -16.0) + noise[1]).astype(np.float32)
    return (
        _write_tif(tmp_path / "vv.tif", vv),
        _write_tif(tmp_path / "vh.tif", vh),
        truth,
    )


@pytest.mark.parametrize("mode", ["union", "intersection"])
@pytest.mark.parametrize(
    "thresholds",
    [
        {},
        {"threshold": -15.0, "vh_threshold": -22.0},
        {"vh_threshold": -22.0},
        {"grow_threshold": -13.0, "vh_grow_threshold": -20.0},
        {"vh_grow_threshold": -20.0},
        {
            "threshold": -17.0,
            "vh_threshold": -24.0,
            "grow_threshold": -13.0,
            "vh_grow_threshold": -20.0,
        },
    ],
)
def test_dual_pol_separate_vh_thresholds(tmp_path, mode, thresholds):
    """Separate VH thresholds recover the flood extent in single-scene modes."""
    vv, vh, truth = _dual_pol_scene(tmp_path)
    out = str(tmp_path / "out.tif")
    res = detect_sar_flood(
        vv,
        out,
        during_vh_path=vh,
        dual_pol_mode=mode,
        is_db=True,
        speckle_method=None,
        **thresholds,
    )
    with rasterio.open(out) as src:
        errors = np.count_nonzero((src.read(1) == 1) != truth)
    assert errors <= 80  # within 1% of the 8,000 flood pixels
    if "vh_threshold" in thresholds:
        assert res["vh_threshold_used"] == thresholds["vh_threshold"]


def test_dual_pol_vh_threshold_validation(tmp_path):
    """Missing, meaningless, or inconsistent VH thresholds raise ValueError."""
    vv, vh, _ = _dual_pol_scene(tmp_path)

    def run(**kwargs):
        return detect_sar_flood(
            vv,
            str(tmp_path / "out.tif"),
            is_db=True,
            speckle_method=None,
            **kwargs,
        )

    for mode in ("union", "intersection"):
        dual = {"during_vh_path": vh, "dual_pol_mode": mode}
        with pytest.raises(ValueError, match="vh_threshold is required"):
            run(threshold=-15.0, **dual)
        with pytest.raises(ValueError, match="vh_grow_threshold is required"):
            run(grow_threshold=-12.0, **dual)
        with pytest.raises(ValueError, match=r"vh_grow_threshold \(-26.0\) must be"):
            run(vh_threshold=-24.0, vh_grow_threshold=-26.0, **dual)
    for name in ("vh_threshold", "vh_grow_threshold"):
        with pytest.raises(ValueError, match=f"{name} requires dual-pol"):
            run(**{name: -20.0})
        with pytest.raises(ValueError, match=f"{name} is not used"):
            run(during_vh_path=vh, **{name: -20.0})
        for bad in (float("nan"), True, "x"):
            with pytest.raises(ValueError, match=f"{name} must be finite"):
                run(during_vh_path=vh, dual_pol_mode="union", **{name: bad})


def test_dual_pol_baseline_vh_threshold_defaults_to_shared(tmp_path):
    """Baseline mode shares thresholds unless VH values are given."""
    pre = np.full((20, 20), -8.0, dtype=np.float32)
    vv = pre.copy()
    vh = pre - 7.0
    vv[2:6, 2:6] -= 6.0
    vh[2:6, 2:6] -= 6.0
    vh[2:6, 6:8] -= 2.5  # weaker VH-only drop next to the core flood
    paths = {
        "pre_flood_path": _write_tif(tmp_path / "pre_vv.tif", pre),
        "pre_vh_path": _write_tif(tmp_path / "pre_vh.tif", pre - 7.0),
        "during_vh_path": _write_tif(tmp_path / "vh.tif", vh),
    }
    during = _write_tif(tmp_path / "vv.tif", vv)

    def run(**kwargs):
        return detect_sar_flood(
            during,
            str(tmp_path / "out.tif"),
            method="log_ratio",
            dual_pol_mode="union",
            is_db=True,
            speckle_method=None,
            **paths,
            **kwargs,
        )

    shared = run(threshold=-4.0)
    assert (shared["flood_pixels"], shared["vh_threshold_used"]) == (16, -4.0)
    separate = run(threshold=-4.0, vh_threshold=-2.0)
    assert (separate["flood_pixels"], separate["vh_threshold_used"]) == (24, -2.0)
    assert run(threshold=-4.0, grow_threshold=-2.0)["flood_pixels"] == 24
    grown = run(threshold=-4.0, grow_threshold=-3.0, vh_grow_threshold=-2.0)
    assert grown["flood_pixels"] == 24


def test_min_area_counts_filled_holes(tmp_path):
    """A ring that reaches min_area_pixels once its hole is filled is kept."""
    scene = np.full((5, 5), -8.0, dtype=np.float32)
    scene[1:4, 1:4] = -21.0
    scene[2, 2] = -8.0
    res = detect_sar_flood(
        _write_tif(tmp_path / "ring.tif", scene),
        str(tmp_path / "out.tif"),
        threshold=-18.0,
        is_db=True,
        speckle_method=None,
        min_area_pixels=9,
        max_hole_pixels=1,
    )
    assert res["flood_pixels"] == 9


@pytest.mark.parametrize("mode, fringe_vv", [("union", -9.0), ("intersection", -14.0)])
def test_dual_pol_vh_grow_threshold_controls_fringe(tmp_path, mode, fringe_vv):
    """vh_grow_threshold decides whether a VH fringe joins the flood."""
    vv = np.full((32, 32), -9.0, dtype=np.float32)
    vh = np.full((32, 32), -16.0, dtype=np.float32)
    vv[8:16, 8:16], vh[8:16, 8:16] = -20.0, -27.0
    vv[8:16, 16:18], vh[8:16, 16:18] = fringe_vv, -21.0
    vv_path = _write_tif(tmp_path / "vv.tif", vv)
    vh_path = _write_tif(tmp_path / "vh.tif", vh)
    counts = [
        detect_sar_flood(
            vv_path,
            str(tmp_path / "out.tif"),
            during_vh_path=vh_path,
            dual_pol_mode=mode,
            is_db=True,
            speckle_method=None,
            threshold=-15.0,
            vh_threshold=-22.0,
            grow_threshold=-13.0,
            vh_grow_threshold=vh_grow,
        )["flood_pixels"]
        for vh_grow in (-22.0, -20.0)
    ]
    assert counts == [64, 80]


@pytest.mark.parametrize("mode", ["fused", "union", "intersection"])
def test_double_bounce_multiband_single_baseline(tmp_path, mode):
    """vh_band with one multi-band baseline separates double-bounce from canopy."""
    pre = np.stack([np.full((20, 20), -9.0), np.full((20, 20), -16.0)])
    pre = pre.astype(np.float32)
    during = pre.copy()
    during[:, 2:6, 2:6] -= 11.0  # open water
    during[0, 10:14, 2:6] += 5.0  # double-bounce: VV rises more than VH
    during[1, 10:14, 2:6] += 1.0
    during[0, 10:14, 10:14] += 3.5  # canopy growth: VH rises more than VV
    during[1, 10:14, 10:14] += 5.0
    res = detect_sar_flood(
        _write_tif(tmp_path / "during.tif", during),
        str(tmp_path / "out.tif"),
        pre_flood_path=_write_tif(tmp_path / "pre.tif", pre),
        method="log_ratio",
        vh_band=2,
        dual_pol_mode=mode,
        double_bounce_db=3.0,
        is_db=True,
        speckle_method=None,
    )
    assert res["open_water_pixels"] == 16
    assert res["double_bounce_pixels"] == 16
    expected = np.zeros((20, 20), dtype=np.uint8)
    expected[2:6, 2:6] = 1
    expected[10:14, 2:6] = 2
    with rasterio.open(tmp_path / "out.tif") as src:
        np.testing.assert_array_equal(src.read(1), expected)
