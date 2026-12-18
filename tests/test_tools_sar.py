"""Offline unit tests for geoai.tools.sar and interpolate_temporal_stack."""

from __future__ import annotations

import os
import sys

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
    """SAR and temporal interpolation exports are reachable via lazy geoai imports."""
    import geoai
    import geoai.tools

    assert geoai.detect_sar_flood is detect_sar_flood
    assert geoai.interpolate_temporal_stack is interpolate_temporal_stack
    assert geoai.tools.speckle_filter is speckle_filter
    assert "detect_sar_flood" in geoai.tools.__all__
    assert "interpolate_temporal_stack" in geoai.tools.__all__
    assert "torch" not in sys.modules
    assert "leafmap" not in sys.modules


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
