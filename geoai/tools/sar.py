"""Synthetic Aperture Radar (SAR) processing and flood mapping utilities.

Provides NumPy/SciPy/Rasterio utilities for pre-calibrated / terrain-corrected
SAR GeoTIFFs (such as Sentinel-1 RTC products): decibel conversions, speckle
filtering (Lee, Refined Lee, median, boxcar), dual-polarization indices, and
open-water flood detection with optional DEM slope masking and permanent-water
exclusion.
"""

from __future__ import annotations

from contextlib import contextmanager
import logging
import math
import os
from numbers import Integral
from pathlib import Path
import tempfile
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

from ._io import (
    create_temp_path,
    pin_destination_path,
    preserve_existing_mode,
    publish_locks,
    remove_stale_sidecars,
    validate_destination_path,
)

try:
    import rasterio

    RASTERIO_AVAILABLE = True
except ImportError:
    RASTERIO_AVAILABLE = False

logger = logging.getLogger(__name__)

__all__ = [
    "SPECKLE_METHODS",
    "SAR_INDICES",
    "FLOOD_METHODS",
    "DUAL_POL_MODES",
    "linear_to_db",
    "db_to_linear",
    "speckle_filter",
    "calculate_sar_indices",
    "detect_sar_flood",
]

SPECKLE_METHODS = ("lee", "refined_lee", "median", "boxcar")
SAR_INDICES = ("vv_vh_ratio", "vh_vv_ratio", "ndi", "rvi")
FLOOD_METHODS = ("auto", "otsu", "tiled_otsu", "log_ratio", "zscore", "threshold")
DUAL_POL_MODES = ("fused", "union", "intersection")

# Split-based tiled Otsu selection guards (Martinis et al., SBA)
_TILED_OTSU_MIN_MINOR_FRAC: float = 0.10
# Splitting an ideal unimodal Gaussian yields normalized between-class variance
# 2/pi ≈ 0.6366; 0.72 adds a finite-sample margin above unimodal sampling jitter
# while keeping genuinely bimodal water/land boundary tiles.
_TILED_OTSU_MIN_BC_RATIO: float = 0.72
# Cap evaluated overlapping tiles on very large scenes (e.g. 32 x 32 = 1024).
_TILED_OTSU_MAX_TILES: int = 1024

# Double-bounce flooded vegetation/urban heuristics
_DOUBLE_BOUNCE_MIN_VV_DB: float = -12.0
_DOUBLE_BOUNCE_MIN_VV_VH_DIFF_DB: float = -0.5

_PathLike = Union[str, os.PathLike]
_ArrayOrPath = Union[np.ndarray, _PathLike]


def _check_rasterio_available() -> None:
    if not RASTERIO_AVAILABLE:
        raise ImportError(
            "rasterio is required for SAR GeoTIFF I/O operations. "
            "Please install it with: pip install rasterio"
        )


def _check_vector_export_available() -> None:
    """Ensure optional geopandas and shapely packages are available for vector export."""
    try:
        import geopandas  # noqa: F401
        import shapely.geometry  # noqa: F401
    except ImportError as exc:
        raise ImportError(
            "Vector export (vector_output_path) requires 'geopandas' and 'shapely'. "
            "Install them with: pip install geopandas shapely"
        ) from exc


def _require_scipy_ndimage():
    """Import and return ``scipy.ndimage`` with an explicit install hint."""
    try:
        import scipy.ndimage as ndimage
    except ImportError as exc:
        raise ImportError(
            "scipy is required for SAR filtering and flood post-processing. "
            "Please install it with: pip install scipy"
        ) from exc
    return ndimage


def _nodata_mask(arr: np.ndarray, nodata: Optional[float]) -> np.ndarray:
    """Return a boolean mask where elements equal *nodata*, handling NaN safely."""
    if nodata is None:
        return np.zeros(arr.shape, dtype=bool)
    if isinstance(nodata, (float, np.floating)) and np.isnan(float(nodata)):
        return np.isnan(arr)
    return arr == nodata


def _result_float_dtype(arr: np.ndarray) -> np.dtype:
    return np.dtype(np.float64) if arr.dtype == np.float64 else np.dtype(np.float32)


def _cast_float_output(arr64: np.ndarray, target_dtype: np.dtype) -> np.ndarray:
    """Cast *arr64* to *target_dtype*, keeping float64 if float32 would overflow."""
    if target_dtype == np.float32:
        finite = np.isfinite(arr64)
        if np.any(finite) and np.any(
            np.abs(arr64[finite]) > float(np.finfo(np.float32).max)
        ):
            return arr64
    return arr64.astype(target_dtype, copy=False)


def _read_raster_bands(
    path: _PathLike, bands: Optional[Sequence[int]] = None
) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    """Read selected bands (or all) as float64 + per-band validity mask."""
    _check_rasterio_available()
    path_str = os.fspath(path)
    if not os.path.exists(path_str):
        raise FileNotFoundError(f"Raster file does not exist: {path_str}")
    with rasterio.open(path_str) as src:
        band_ids = list(range(1, src.count + 1)) if bands is None else list(bands)
        if not band_ids:
            raise ValueError("At least one band index must be requested.")
        for b in band_ids:
            if b < 1 or b > src.count:
                raise ValueError(
                    f"Band index {b} out of range [1, {src.count}] for '{path_str}'."
                )
        arr = src.read(band_ids).astype(np.float64)
        valid = np.ones(arr.shape, dtype=bool)
        nodata = src.nodata
        for idx, b in enumerate(band_ids):
            band_mask = src.read_masks(b)
            valid[idx] = (band_mask > 0) & np.isfinite(arr[idx])
            if nodata is not None:
                valid[idx] &= ~_nodata_mask(arr[idx], nodata)
        profile = src.profile.copy()
        profile["_crs"] = src.crs
        profile["_res"] = src.res
        profile["_bounds"] = src.bounds
    return arr, valid, profile


def _check_aligned_profiles(
    ref_profile: Dict[str, Any],
    other_profile: Dict[str, Any],
    other_name: str,
    tolerance: Optional[float] = None,
) -> None:
    """Ensure two raster profiles match in CRS, dimensions, resolution, bounds, and transform.

    When *tolerance* is ``None``, a pixel-size-relative tolerance
    (``max(1e-6, 1e-4 * min(|dx|, |dy|))``) is used so alignment checks scale
    with coarse grids while never being stricter than ``1e-6`` CRS units.
    """
    if other_profile["_crs"] != ref_profile["_crs"]:
        raise ValueError(
            f"CRS mismatch for '{other_name}': "
            f"{other_profile['_crs']} != {ref_profile['_crs']}."
        )
    if (
        other_profile["width"] != ref_profile["width"]
        or other_profile["height"] != ref_profile["height"]
    ):
        raise ValueError(
            f"Dimension mismatch for '{other_name}': "
            f"{other_profile['width']}x{other_profile['height']} != "
            f"{ref_profile['width']}x{ref_profile['height']}."
        )
    res_o, res_r = other_profile["_res"], ref_profile["_res"]
    if tolerance is None:
        min_px = min(abs(float(res_r[0])), abs(float(res_r[1])))
        tol = max(1e-6, 1e-4 * min_px)
    else:
        tol = float(tolerance)
    if abs(res_o[0] - res_r[0]) > tol or abs(res_o[1] - res_r[1]) > tol:
        raise ValueError(f"Resolution mismatch for '{other_name}': {res_o} != {res_r}.")
    bo, br = other_profile["_bounds"], ref_profile["_bounds"]
    if (
        abs(bo.left - br.left) > tol
        or abs(bo.bottom - br.bottom) > tol
        or abs(bo.right - br.right) > tol
        or abs(bo.top - br.top) > tol
    ):
        raise ValueError(f"Bounds mismatch for '{other_name}': {bo} != {br}.")
    if "transform" in ref_profile and "transform" in other_profile:
        to = tuple(other_profile["transform"])[:6]
        tr = tuple(ref_profile["transform"])[:6]
        if not np.allclose(to, tr, rtol=0.0, atol=tol):
            raise ValueError(f"Transform mismatch for '{other_name}': {to} != {tr}.")


@contextmanager
def _staged_geotiff(
    output_path: _PathLike,
    data: np.ndarray,
    ref_profile: Dict[str, Any],
    dtype: str = "float32",
    nodata: Optional[float] = np.nan,
):
    """Stage a 2D or 3D (C, H, W) array to a temp GeoTIFF next to destination."""
    _check_rasterio_available()
    out_str = os.fspath(output_path)
    real_parent, pinned_out = pin_destination_path(out_str)
    validate_destination_path(pinned_out)
    os.makedirs(real_parent, exist_ok=True)
    arr = data[np.newaxis, :, :] if data.ndim == 2 else data
    out_dtype = dtype
    if dtype == "float32" and np.issubdtype(arr.dtype, np.floating):
        finite = np.isfinite(arr)
        if np.any(finite) and np.any(
            np.abs(arr[finite]) > float(np.finfo(np.float32).max)
        ):
            out_dtype = "float64"
    profile = {
        "driver": "GTiff",
        "height": int(arr.shape[1]),
        "width": int(arr.shape[2]),
        "count": int(arr.shape[0]),
        "dtype": out_dtype,
        "crs": ref_profile.get("crs", ref_profile.get("_crs")),
        "transform": ref_profile["transform"],
        "compress": "lzw",
        "nodata": nodata,
    }
    stage_dir = tempfile.mkdtemp(dir=real_parent, prefix=".geoai_stage_")
    tmp_path: Optional[str] = None
    try:
        tmp_path = create_temp_path(stage_dir, ".tmp_geoai_", ".tif")
        with rasterio.open(tmp_path, "w", **profile) as dst:
            dst.write(arr.astype(out_dtype, copy=False))
        yield out_str, pinned_out, tmp_path
    finally:
        if tmp_path is not None and os.path.lexists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass
        try:
            os.rmdir(stage_dir)
        except OSError:
            pass


def _write_geotiff(
    output_path: _PathLike,
    data: np.ndarray,
    ref_profile: Dict[str, Any],
    dtype: str = "float32",
    nodata: Optional[float] = np.nan,
) -> str:
    """Write a 2D or 3D (C, H, W) array atomically to GeoTIFF."""
    with _staged_geotiff(output_path, data, ref_profile, dtype, nodata) as (
        out_str,
        pinned_out,
        tmp_path,
    ):
        with publish_locks([pinned_out]):
            validate_destination_path(pinned_out)
            preserve_existing_mode(tmp_path, pinned_out)
            os.replace(tmp_path, pinned_out)
            remove_stale_sidecars(pinned_out)
    return out_str


def _write_flood_outputs(
    output_path: _PathLike,
    out_mask: np.ndarray,
    ref_profile: Dict[str, Any],
    gdf: Optional[Any],
    vector_output_path: Optional[_PathLike],
) -> Tuple[str, Optional[str]]:
    """Stage flood raster (and optional vector) before publishing together."""
    if vector_output_path is None:
        return (
            _write_geotiff(
                output_path, out_mask, ref_profile, dtype="uint8", nodata=255
            ),
            None,
        )

    vec_out_str = os.fspath(vector_output_path)
    vec_parent, pinned_vec = pin_destination_path(vec_out_str)
    validate_destination_path(pinned_vec, check_sidecars=False)
    os.makedirs(vec_parent, exist_ok=True)
    ext = os.path.splitext(pinned_vec)[1].lower()

    def _write_vec(target_path: str) -> None:
        if ext in (".parquet", ".geoparquet", ".pq"):
            gdf.to_parquet(target_path)
        else:
            gdf.to_file(target_path)

    with _staged_geotiff(
        output_path, out_mask, ref_profile, dtype="uint8", nodata=255
    ) as (out_str, pinned_out, tmp_tif):
        stage_vec_dir = tempfile.mkdtemp(dir=vec_parent, prefix=".geoai_stage_")
        tmp_vec = os.path.join(stage_vec_dir, os.path.basename(pinned_vec))
        try:
            _write_vec(tmp_vec)
            staged_names = sorted(os.listdir(stage_vec_dir))
            if not staged_names:
                raise RuntimeError(
                    f"Vector writer produced no output files for '{vec_out_str}'."
                )
            pairs = [(tmp_tif, pinned_out)] + [
                (
                    os.path.join(stage_vec_dir, name),
                    os.path.join(vec_parent, name),
                )
                for name in staged_names
            ]
            with publish_locks([dst for _, dst in pairs]):
                validate_destination_path(pinned_out)
                for _, dst in pairs[1:]:
                    validate_destination_path(dst, check_sidecars=False)
                for src, dst in pairs:
                    preserve_existing_mode(src, dst)

                commit_log: List[Tuple[str, Optional[str], bool]] = []
                try:
                    for src, dst in pairs:
                        bak_path: Optional[str] = None
                        if os.path.lexists(dst):
                            bak_path = create_temp_path(
                                os.path.dirname(dst), ".geoai_bak_", ".tmp"
                            )
                            try:
                                os.replace(dst, bak_path)
                            except BaseException:
                                if os.path.lexists(bak_path):
                                    try:
                                        os.remove(bak_path)
                                    except OSError:
                                        pass
                                raise
                        commit_log.append((dst, bak_path, False))
                        os.replace(src, dst)
                        commit_log[-1] = (dst, bak_path, True)
                except BaseException:
                    for dst, bak_path, installed in reversed(commit_log):
                        if bak_path is not None and os.path.lexists(bak_path):
                            try:
                                os.replace(bak_path, dst)
                            except OSError:
                                pass
                        elif installed and os.path.lexists(dst):
                            try:
                                os.remove(dst)
                            except OSError:
                                pass
                    raise

                for _, bak_path, _ in commit_log:
                    if bak_path is not None and os.path.lexists(bak_path):
                        try:
                            os.remove(bak_path)
                        except OSError:
                            pass
                remove_stale_sidecars(pinned_out)
        finally:
            for leftover in os.listdir(stage_vec_dir):
                leftover_path = os.path.join(stage_vec_dir, leftover)
                if os.path.lexists(leftover_path):
                    try:
                        os.remove(leftover_path)
                    except OSError:
                        pass
            try:
                os.rmdir(stage_vec_dir)
            except OSError:
                pass
    return out_str, vec_out_str


def linear_to_db(
    values: Any,
    min_linear: float = 1e-10,
    nodata: Optional[float] = None,
) -> Union[np.ndarray, float]:
    """Convert linear SAR backscatter intensity/power to decibels (dB).

    Uses ``10 * log10(x)``. Non-positive values (``<= 0``), non-finite
    values, and ``nodata`` entries are mapped to ``NaN``. Positive values
    below ``min_linear`` are clamped to ``min_linear`` before applying ``log10``.

    Args:
        values: Scalar or array-like linear backscatter values.
        min_linear: Minimum positive floor applied to valid positive pixels.
            Defaults to ``1e-10``.
        nodata: Optional NoData value to treat as ``NaN``.

    Returns:
        Array (or Python ``float`` for scalar input) in decibels (dB).

    Raises:
        ValueError: If ``min_linear`` is not positive and finite.
    """
    if (
        isinstance(min_linear, bool)
        or not isinstance(min_linear, (int, float, np.number))
        or not np.isfinite(float(min_linear))
        or float(min_linear) <= 0.0
    ):
        raise ValueError(f"min_linear must be finite and > 0, got {min_linear!r}.")

    raw = np.asarray(values)
    is_scalar = raw.ndim == 0
    out_dtype = _result_float_dtype(raw)
    arr = raw.astype(np.float64, copy=False)
    invalid = (~np.isfinite(arr)) | _nodata_mask(arr, nodata) | (arr <= 0.0)
    out = np.full(arr.shape, np.nan, dtype=np.float64)
    valid = ~invalid
    if np.any(valid):
        clipped = np.maximum(arr[valid], float(min_linear))
        out[valid] = 10.0 * np.log10(clipped)
    if is_scalar:
        return float(out.item())
    return out.astype(out_dtype, copy=False)


def db_to_linear(
    values: Any,
    nodata: Optional[float] = None,
) -> Union[np.ndarray, float]:
    """Convert decibel (dB) SAR backscatter values to linear intensity/power.

    Uses ``10 ** (db / 10)``. Non-finite and ``nodata`` values become ``NaN``.

    Args:
        values: Scalar or array-like SAR backscatter values in decibels (dB).
        nodata: Optional NoData value to treat as ``NaN``.

    Returns:
        Array (or Python ``float`` for scalar input) in linear power scale.
        ``float32`` array inputs automatically promote to ``float64`` if any
        converted linear value exceeds the representable ``float32`` range.
    """
    raw = np.asarray(values)
    is_scalar = raw.ndim == 0
    out_dtype = _result_float_dtype(raw)
    arr = raw.astype(np.float64, copy=False)
    valid = np.isfinite(arr) & (~_nodata_mask(arr, nodata))
    out = np.full(arr.shape, np.nan, dtype=np.float64)
    if np.any(valid):
        # Guard extreme values above 3000 dB to prevent float64 overflow warnings
        safe_db = np.clip(arr[valid], -3000.0, 3000.0)
        out[valid] = np.power(10.0, safe_db / 10.0)
    if is_scalar:
        return float(out.item())
    return _cast_float_output(out, out_dtype)


def _local_valid_stats(
    arr: np.ndarray, valid: np.ndarray, window_size: int
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute NaN-aware local mean and variance using uniform_filter."""
    uniform_filter = _require_scipy_ndimage().uniform_filter

    n_area = float(window_size * window_size)
    valid_f = valid.astype(np.float64)
    arr_zero = np.where(valid, arr, 0.0)
    count = uniform_filter(valid_f, size=window_size, mode="nearest") * n_area
    sum_x = uniform_filter(arr_zero, size=window_size, mode="nearest") * n_area
    sum_x2 = (
        uniform_filter(arr_zero * arr_zero, size=window_size, mode="nearest") * n_area
    )
    safe_count = np.where(count > 1e-9, count, 1.0)
    mean_x = np.where(valid & (count > 1e-9), sum_x / safe_count, np.nan)
    raw_var = (sum_x2 / safe_count) - np.where(
        valid & (count > 1e-9), mean_x * mean_x, 0.0
    )
    var_x = np.where(valid & (count > 1e-9), np.maximum(0.0, raw_var), np.nan)
    return mean_x, var_x


def _directional_lee_stats(
    arr: np.ndarray, valid: np.ndarray, window_size: int
) -> Tuple[np.ndarray, np.ndarray]:
    """Select minimum-variance stats across 8 directional half-plane sub-windows.

    This is a simplified Refined Lee approximation using oriented half-plane
    masks rather than full SNAP-style 3x3 sub-block gradient analysis with
    edge-aligned directional windows.
    """
    correlate = _require_scipy_ndimage().correlate

    half = window_size // 2
    yy, xx = np.mgrid[-half : half + 1, -half : half + 1]
    # 8 directional half-plane masks (each includes the center pixel)
    half_masks = [
        yy <= 0,
        yy >= 0,
        xx <= 0,
        xx >= 0,
        (yy - xx) <= 0,
        (yy - xx) >= 0,
        (yy + xx) <= 0,
        (yy + xx) >= 0,
    ]
    valid_f = valid.astype(np.float64)
    arr_zero = np.where(valid, arr, 0.0)
    arr2_zero = arr_zero * arr_zero

    best_mean = np.full(arr.shape, np.nan, dtype=np.float64)
    best_var = np.full(arr.shape, np.inf, dtype=np.float64)
    min_samples = 3.0
    for mask in half_masks:
        kernel = mask.astype(np.float64)
        cnt = correlate(valid_f, kernel, mode="nearest")
        safe_cnt = np.where(cnt > 1e-9, cnt, 1.0)
        mean_k = correlate(arr_zero, kernel, mode="nearest") / safe_cnt
        mean2_k = correlate(arr2_zero, kernel, mode="nearest") / safe_cnt
        var_k = np.maximum(0.0, mean2_k - mean_k * mean_k)
        better = valid & (cnt >= min_samples) & (var_k < best_var)
        best_var = np.where(better, var_k, best_var)
        best_mean = np.where(better, mean_k, best_mean)

    fallback = valid & (~np.isfinite(best_mean))
    if np.any(fallback):
        fb_mean, fb_var = _local_valid_stats(arr, valid, window_size)
        best_mean = np.where(fallback, fb_mean, best_mean)
        best_var = np.where(fallback, fb_var, best_var)

    best_var = np.where(valid & np.isfinite(best_mean), best_var, np.nan)
    return best_mean, best_var


def _speckle_filter_2d(
    band_arr: np.ndarray,
    valid: np.ndarray,
    method: str,
    window_size: int,
    enl: float,
    is_db: bool,
) -> np.ndarray:
    """Apply a single-band 2D speckle filter in linear power domain."""
    import warnings
    from numpy.lib.stride_tricks import sliding_window_view

    arr = band_arr.astype(np.float64, copy=False)
    if is_db:
        linear = db_to_linear(np.where(valid, arr, np.nan))
        work = np.asarray(linear, dtype=np.float64)
        work_valid = valid & np.isfinite(work) & (work > 0.0)
    else:
        work = arr
        work_valid = valid & np.isfinite(work)

    if method == "boxcar":
        mean_x, _ = _local_valid_stats(work, work_valid, window_size)
        filtered = mean_x
    elif method == "median":
        if np.all(work_valid):
            median_filter = _require_scipy_ndimage().median_filter
            filtered = median_filter(work, size=window_size, mode="nearest")
        else:
            pad = window_size // 2
            masked_in = np.where(work_valid, work, np.nan)
            padded = np.pad(masked_in, pad, mode="edge")
            filtered = np.full(work.shape, np.nan, dtype=np.float64)
            bytes_per_row = max(1, work.shape[1] * (window_size**2) * 8)
            chunk_rows = max(1, (64 * 1024 * 1024) // bytes_per_row)
            with warnings.catch_warnings():
                warnings.filterwarnings(
                    "ignore", "All-NaN slice encountered", RuntimeWarning
                )
                for r0 in range(0, work.shape[0], chunk_rows):
                    r1 = min(work.shape[0], r0 + chunk_rows)
                    sub = padded[r0 : r1 + 2 * pad, :]
                    win_view = sliding_window_view(sub, (window_size, window_size))
                    filtered[r0:r1, :] = np.nanmedian(win_view, axis=(-2, -1))
        filtered = np.where(work_valid, filtered, np.nan)
    else:
        # Multiplicative Lee / Refined Lee in linear intensity scale
        if np.any(work_valid & (work < 0.0)):
            raise ValueError(
                f"Speckle method '{method}' expects non-negative linear backscatter "
                "values (set is_db=True if your input raster is already in decibels)."
            )
        if method == "refined_lee":
            mean_x, var_x = _directional_lee_stats(work, work_valid, window_size)
        else:
            mean_x, var_x = _local_valid_stats(work, work_valid, window_size)
        sigma_v2 = 1.0 / float(enl)
        var_noise = (mean_x * mean_x) * sigma_v2
        var_signal = np.maximum(0.0, (var_x - var_noise) / (1.0 + sigma_v2))
        denom = var_signal + var_noise
        weight = np.where(
            work_valid & (denom > 1e-30),
            var_signal / np.maximum(denom, 1e-30),
            0.0,
        )
        filtered = np.where(work_valid, mean_x + weight * (work - mean_x), np.nan)

    if is_db:
        out = np.full(filtered.shape, np.nan, dtype=np.float64)
        pos = work_valid & np.isfinite(filtered) & (filtered > 0.0)
        if np.any(pos):
            out[pos] = 10.0 * np.log10(filtered[pos])
        return out
    return filtered


def _validate_speckle_params(method: str, window_size: int, enl: float) -> str:
    """Validate speckle filtering parameters and return normalized method name."""
    method_norm = str(method).strip().lower()
    if method_norm not in SPECKLE_METHODS:
        raise ValueError(
            f"Unsupported speckle method '{method}'. Choose from {SPECKLE_METHODS}."
        )
    if (
        isinstance(window_size, bool)
        or not isinstance(window_size, Integral)
        or window_size < 3
        or window_size % 2 == 0
    ):
        raise ValueError(
            f"window_size must be an odd integer >= 3, got {window_size!r}."
        )
    if (
        isinstance(enl, bool)
        or not isinstance(enl, (int, float, np.number))
        or not np.isfinite(float(enl))
        or float(enl) <= 0.0
    ):
        raise ValueError(f"enl must be finite and > 0, got {enl!r}.")
    return method_norm


def speckle_filter(
    image: _ArrayOrPath,
    method: str = "lee",
    window_size: int = 5,
    enl: float = 4.0,
    nodata: Optional[float] = None,
    is_db: bool = False,
    band: Optional[int] = None,
    output_path: Optional[_PathLike] = None,
) -> Union[np.ndarray, str]:
    """Reduce multiplicative radar speckle noise in a SAR array or GeoTIFF.

    Args:
        image: 2D ``(H, W)`` or 3D ``(C, H, W)`` NumPy array, or path to a GeoTIFF.
        method: Filter algorithm: ``'lee'`` (default), ``'refined_lee'``,
            ``'median'``, or ``'boxcar'``. Note that ``'refined_lee'`` uses a
            simplified 8-direction minimum-variance half-plane approximation and
            results may differ from SNAP's Refined Lee implementation.
        window_size: Odd spatial window size ``>= 3``. Defaults to ``5``.
        enl: Equivalent Number of Looks used to estimate speckle variance in Lee
            filters (typical Sentinel-1 IW GRD/RTC is ~4.4). Defaults to ``4.0``.
        nodata: Optional NoData value treated as invalid.
        is_db: If ``True``, convert decibel input to linear power before
            filtering and convert the filtered output back to decibels.
        band: Optional 1-indexed band when reading a GeoTIFF.
        output_path: Optional output GeoTIFF path (supported when ``image`` is a
            GeoTIFF path; returns the written path).

    Returns:
        Filtered float array (matching 2D/3D shape; ``float32`` arrays promote to
        ``float64`` if any filtered value exceeds ``float32`` range) when
        ``output_path`` is ``None``, or ``output_path`` as ``str`` when writing
        a GeoTIFF.

    Raises:
        ValueError: If parameters or input shapes are invalid.
    """
    method_norm = _validate_speckle_params(method, window_size, enl)

    is_path_input = isinstance(image, (str, os.PathLike))
    if output_path is not None and not is_path_input:
        raise ValueError(
            "output_path can only be written directly when `image` is a GeoTIFF path."
        )

    if is_path_input:
        bands = [band] if band is not None else None
        arr, valid, profile = _read_raster_bands(image, bands=bands)
        if nodata is not None:
            valid &= ~_nodata_mask(arr, nodata)
        out_dtype = np.dtype(np.float32)
        was_2d = band is not None
    else:
        raw = np.asarray(image)
        if raw.ndim not in (2, 3):
            raise ValueError(
                f"Expected a 2D (H, W) or 3D (C, H, W) array, got shape {raw.shape}."
            )
        out_dtype = _result_float_dtype(raw)
        was_2d = raw.ndim == 2
        arr = raw[np.newaxis, :, :] if was_2d else raw
        arr = arr.astype(np.float64, copy=False)
        valid = np.isfinite(arr) & (~_nodata_mask(arr, nodata))
        profile = None

    filtered_bands = [
        _speckle_filter_2d(
            arr[i],
            valid[i],
            method=method_norm,
            window_size=int(window_size),
            enl=float(enl),
            is_db=is_db,
        )
        for i in range(arr.shape[0])
    ]
    out_arr = np.stack(filtered_bands, axis=0)
    if output_path is not None and profile is not None:
        return _write_geotiff(
            output_path,
            out_arr,
            profile,
            dtype="float32",
            nodata=np.nan,
        )
    result = out_arr[0] if was_2d else out_arr
    return _cast_float_output(result, out_dtype)


def calculate_sar_indices(
    vv: _ArrayOrPath,
    vh: Optional[_ArrayOrPath] = None,
    index: str = "vv_vh_ratio",
    is_db: bool = False,
    nodata: Optional[float] = None,
    vv_band: int = 1,
    vh_band: Optional[int] = None,
    output_path: Optional[_PathLike] = None,
) -> Union[np.ndarray, str]:
    """Compute dual-polarization SAR indices from VV and VH bands.

    Supported indices (computed in linear intensity/power scale):
    - ``'vv_vh_ratio'``: ``VV / VH``
    - ``'vh_vv_ratio'``: ``VH / VV``
    - ``'ndi'``: Normalized Difference Index ``(VV - VH) / (VV + VH)``
    - ``'rvi'``: Dual-polarization Radar Vegetation Index ``4 * VH / (VV + VH)``

    Args:
        vv: 2D VV array, path to single-band VV GeoTIFF (with ``vh`` path), or
            path to multi-band GeoTIFF containing VV and VH (when ``vh is None``).
        vh: Optional 2D VH array or path to single-band VH GeoTIFF.
        index: Index name from ``SAR_INDICES``. Defaults to ``'vv_vh_ratio'``.
        is_db: Whether input values are in decibels (converted to linear before
            computing indices). Defaults to ``False``.
        nodata: Optional NoData value treated as ``NaN``.
        vv_band: 1-indexed VV band when reading from a GeoTIFF. Defaults to ``1``.
        vh_band: 1-indexed VH band. Defaults to ``2`` when reading a single
            multi-band GeoTIFF (``vh=None``) and ``1`` when reading a separate
            ``vh`` GeoTIFF file.
        output_path: Optional GeoTIFF path when reading GeoTIFF inputs.

    Returns:
        2D float array of index values (``float32`` promotes to ``float64`` if
        any value exceeds ``float32`` range), or ``output_path`` when saving
        GeoTIFF.
    """
    idx_norm = str(index).strip().lower()
    if idx_norm not in SAR_INDICES:
        raise ValueError(f"Unsupported SAR index '{index}'. Choose from {SAR_INDICES}.")

    profile: Optional[Dict[str, Any]] = None
    vv_is_path = isinstance(vv, (str, os.PathLike))
    vh_is_path = isinstance(vh, (str, os.PathLike))

    if output_path is not None and not vv_is_path:
        raise ValueError(
            "output_path can only be written directly when `vv` is a GeoTIFF path."
        )

    if vv_is_path and vh is None:
        vh_b = 2 if vh_band is None else int(vh_band)
        if vv_band == vh_b:
            raise ValueError("vv_band and vh_band must differ for a multi-band file.")
        arr, valid, profile = _read_raster_bands(vv, bands=[vv_band, vh_b])
        vv_arr, vh_arr = arr[0], arr[1]
        vv_valid, vh_valid = valid[0], valid[1]
        out_dtype = np.dtype(np.float32)
    elif vv_is_path and vh_is_path:
        vh_b = 1 if vh_band is None else int(vh_band)
        vv_3d, vv_v, profile = _read_raster_bands(vv, bands=[vv_band])
        vh_3d, vh_v, vh_profile = _read_raster_bands(vh, bands=[vh_b])
        _check_aligned_profiles(profile, vh_profile, os.fspath(vh))
        vv_arr, vh_arr = vv_3d[0], vh_3d[0]
        vv_valid, vh_valid = vv_v[0], vh_v[0]
        out_dtype = np.dtype(np.float32)
    elif not vv_is_path and vh is not None and not vh_is_path:
        vv_raw = np.asarray(vv)
        vh_raw = np.asarray(vh)
        if vv_raw.ndim != 2 or vh_raw.ndim != 2 or vv_raw.shape != vh_raw.shape:
            raise ValueError(
                f"Expected matching 2D VV and VH arrays, got {vv_raw.shape} and {vh_raw.shape}."
            )
        out_dtype = (
            np.dtype(np.float64)
            if (vv_raw.dtype == np.float64 or vh_raw.dtype == np.float64)
            else np.dtype(np.float32)
        )
        vv_arr = vv_raw.astype(np.float64, copy=False)
        vh_arr = vh_raw.astype(np.float64, copy=False)
        vv_valid = np.isfinite(vv_arr)
        vh_valid = np.isfinite(vh_arr)
    else:
        raise ValueError(
            "Provide matching arrays `(vv, vh)`, two GeoTIFF paths `(vv, vh)`, "
            "or a single multi-band GeoTIFF path `vv` with `vh=None`."
        )

    valid = vv_valid & vh_valid
    if nodata is not None:
        valid &= (~_nodata_mask(vv_arr, nodata)) & (~_nodata_mask(vh_arr, nodata))

    if is_db:
        vv_lin = np.asarray(
            db_to_linear(np.where(valid, vv_arr, np.nan)), dtype=np.float64
        )
        vh_lin = np.asarray(
            db_to_linear(np.where(valid, vh_arr, np.nan)), dtype=np.float64
        )
    else:
        vv_lin = vv_arr
        vh_lin = vh_arr

    valid &= (
        np.isfinite(vv_lin) & np.isfinite(vh_lin) & (vv_lin >= 0.0) & (vh_lin >= 0.0)
    )
    out = np.full(vv_lin.shape, np.nan, dtype=np.float64)

    if idx_norm == "vv_vh_ratio":
        ok = valid & (vh_lin > 0.0)
        out[ok] = vv_lin[ok] / vh_lin[ok]
    elif idx_norm == "vh_vv_ratio":
        ok = valid & (vv_lin > 0.0)
        out[ok] = vh_lin[ok] / vv_lin[ok]
    else:
        denom = vv_lin + vh_lin
        ok = valid & (denom > 0.0)
        if idx_norm == "ndi":
            out[ok] = (vv_lin[ok] - vh_lin[ok]) / denom[ok]
        else:  # rvi
            out[ok] = (4.0 * vh_lin[ok]) / denom[ok]

    if output_path is not None and profile is not None:
        return _write_geotiff(output_path, out, profile, dtype="float32", nodata=np.nan)
    return _cast_float_output(out, out_dtype)


def _otsu_threshold(values: np.ndarray, nbins: int = 256) -> float:
    """Compute Otsu's threshold for a 1D array of finite scalar values."""
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        raise ValueError("Cannot compute Otsu threshold on empty/all-NaN data.")
    vmin = float(np.min(finite))
    vmax = float(np.max(finite))
    if vmax - vmin <= 1e-12:
        return vmin

    counts, bin_edges = np.histogram(finite, bins=nbins, range=(vmin, vmax))
    centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])
    counts_f = counts.astype(np.float64)
    weight1 = np.cumsum(counts_f)
    weight2 = np.cumsum(counts_f[::-1])[::-1]
    mean1 = np.cumsum(counts_f * centers) / np.maximum(weight1, 1e-12)
    mean2 = (np.cumsum((counts_f * centers)[::-1]) / np.maximum(weight2[::-1], 1e-12))[
        ::-1
    ]
    variance = weight1[:-1] * weight2[1:] * ((mean1[:-1] - mean2[1:]) ** 2)
    idx = int(np.argmax(variance))
    # Return the bin boundary separating dark class (0..idx) from bright class (idx+1..N-1)
    return float(bin_edges[idx + 1])


def _tiled_otsu_threshold(
    signal: np.ndarray,
    valid: np.ndarray,
    tile_size: int = 256,
    min_bimodality: float = 2.0,
    require_negative_dark: bool = False,
    max_dark_mean: Optional[float] = None,
) -> Tuple[float, int]:
    """Compute a split-based bimodal Otsu threshold (Martinis et al., SBA).

    Evaluates overlapping tiles across *signal* (stride capped so at most
    ``_TILED_OTSU_MAX_TILES`` tiles are evaluated on very large rasters),
    retains tiles whose two-class Otsu split satisfies:

    - At least ``_TILED_OTSU_MIN_MINOR_FRAC`` (10%) of valid pixels per class.
    - Normalized between-class variance ratio ``>= _TILED_OTSU_MIN_BC_RATIO``
      (0.72, above the ``2/pi ≈ 0.6366`` unimodal Gaussian split ceiling).
    - Ashman's ``D >= min_bimodality``.

    Returns ``(median_threshold, num_tiles)``, falling back to global Otsu
    with ``num_tiles=0`` if no tile passes all bimodality checks.
    """
    h, w = signal.shape
    th = min(int(tile_size), h)
    tw = min(int(tile_size), w)
    stride_r = max(8, th // 2)
    stride_c = max(8, tw // 2)

    max_grid = int(math.isqrt(_TILED_OTSU_MAX_TILES))
    if h > th and max_grid > 1:
        stride_r = max(stride_r, math.ceil((h - th) / (max_grid - 1)))
    if w > tw and max_grid > 1:
        stride_c = max(stride_c, math.ceil((w - tw) / (max_grid - 1)))

    row_starts = list(range(0, max(1, h - th + 1), stride_r))
    if row_starts[-1] != max(0, h - th):
        row_starts.append(max(0, h - th))
    col_starts = list(range(0, max(1, w - tw + 1), stride_c))
    if col_starts[-1] != max(0, w - tw):
        col_starts.append(max(0, w - tw))

    valid_finite = valid & np.isfinite(signal)
    min_valid = 4 if (th * tw) < 64 else max(16, (th * tw) // 4)
    selected: List[float] = []

    for r0 in row_starts:
        r1 = r0 + th
        for c0 in col_starts:
            c1_idx = c0 + tw
            vals = signal[r0:r1, c0:c1_idx][valid_finite[r0:r1, c0:c1_idx]]
            if vals.size < min_valid:
                continue
            if float(np.max(vals) - np.min(vals)) <= 1e-12:
                continue
            t_sub = _otsu_threshold(vals)
            mask1 = vals < t_sub
            n1 = int(np.count_nonzero(mask1))
            n2 = vals.size - n1
            if n1 < 2 or n2 < 2:
                continue
            if (min(n1, n2) / vals.size) < _TILED_OTSU_MIN_MINOR_FRAC:
                continue
            c1 = vals[mask1]
            c2 = vals[~mask1]
            mu1 = float(np.mean(c1))
            mu2 = float(np.mean(c2))
            if (mu2 - mu1) <= 1e-6:
                continue
            if require_negative_dark and mu1 >= 0.0:
                continue
            if max_dark_mean is not None and mu1 > float(max_dark_mean):
                continue
            var_total = float(np.var(vals))
            if var_total <= 1e-12:
                continue
            w1 = n1 / vals.size
            w2 = n2 / vals.size
            bc_ratio = (w1 * w2 * ((mu2 - mu1) ** 2)) / var_total
            if bc_ratio < _TILED_OTSU_MIN_BC_RATIO:
                continue
            var1 = float(np.var(c1))
            var2 = float(np.var(c2))
            denom = math.sqrt(var1 + var2)
            ashman_d = (
                float("inf")
                if denom <= 1e-9
                else (math.sqrt(2.0) * (mu2 - mu1) / denom)
            )
            if ashman_d >= float(min_bimodality):
                selected.append(t_sub)

    if selected:
        return float(np.median(selected)), len(selected)

    logger.warning(
        "tiled_otsu found no bimodal tiles with Ashman's D >= %.2f; "
        "falling back to global Otsu.",
        float(min_bimodality),
    )
    return _otsu_threshold(signal[valid_finite]), 0


def _fill_small_flood_holes(
    flood: np.ndarray,
    fillable: np.ndarray,
    max_hole_pixels: int,
) -> np.ndarray:
    """Fill interior non-flood holes up to *max_hole_pixels* within *fillable*."""
    if max_hole_pixels <= 0 or np.all(flood):
        return flood
    ndimage_label = _require_scipy_ndimage().label
    conn4 = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=int)
    labels, num_features = ndimage_label(~flood, structure=conn4)
    if num_features == 0:
        return flood
    sizes = np.bincount(labels.ravel())
    keep = (sizes > 0) & (sizes <= int(max_hole_pixels))
    keep[0] = False
    # Exclude components touching the outer raster boundary (not interior holes)
    border_ids = np.unique(
        np.concatenate([labels[0, :], labels[-1, :], labels[:, 0], labels[:, -1]])
    )
    keep[border_ids] = False
    if not np.any(keep):
        return flood
    return flood | (keep[labels] & fillable)


def _filter_min_area(mask: np.ndarray, min_area_pixels: int) -> np.ndarray:
    """Remove 8-connected components smaller than *min_area_pixels*."""
    if min_area_pixels <= 1 or not np.any(mask):
        return mask
    ndimage_label = _require_scipy_ndimage().label
    labeled, num_features = ndimage_label(mask, structure=np.ones((3, 3), dtype=int))
    if num_features == 0:
        return mask
    sizes = np.bincount(labeled.ravel())
    keep = sizes >= int(min_area_pixels)
    keep[0] = False
    return keep[labeled]


def _postprocess_open_water(
    seed: np.ndarray,
    grow: np.ndarray,
    fillable: np.ndarray,
    *,
    use_hysteresis: bool,
    min_area_pixels: int,
    max_hole_pixels: int,
) -> np.ndarray:
    """Apply optional hysteresis propagation, hole filling, and min-area filtering."""
    if use_hysteresis:
        ndimage_prop = _require_scipy_ndimage().binary_propagation
        out = ndimage_prop(seed, mask=grow, structure=np.ones((3, 3), dtype=bool))
    else:
        out = seed
    if max_hole_pixels > 0:
        out = _fill_small_flood_holes(out, fillable, int(max_hole_pixels))
    # Filter last so patch sizes include filled holes and no undersized patch remains
    return _filter_min_area(out, min_area_pixels)


def _detect_double_bounce(
    during_vv_db: np.ndarray,
    pre_vv_ref_db: Optional[np.ndarray],
    during_vh_db: Optional[np.ndarray],
    pre_vh_ref_db: Optional[np.ndarray],
    *,
    valid: np.ndarray,
    open_water: np.ndarray,
    allowed: np.ndarray,
    use_dual_pol: bool,
    double_bounce_db: Optional[float],
    min_area_pixels: int,
) -> np.ndarray:
    """Flag inundated vegetation/urban double-bounce (class 2) pixels."""
    if double_bounce_db is None or pre_vv_ref_db is None:
        return np.zeros(valid.shape, dtype=bool)
    vv_rise = during_vv_db - pre_vv_ref_db
    db_flood = (
        valid
        & (~open_water)
        & allowed
        & (during_vv_db >= _DOUBLE_BOUNCE_MIN_VV_DB)
        & (vv_rise >= float(double_bounce_db))
    )
    if use_dual_pol and during_vh_db is not None and pre_vh_ref_db is not None:
        vh_rise = during_vh_db - pre_vh_ref_db
        db_flood &= (vv_rise - vh_rise) >= _DOUBLE_BOUNCE_MIN_VV_VH_DIFF_DB
    return _filter_min_area(db_flood, min_area_pixels)


def _resolve_channel_threshold(
    signal: np.ndarray,
    valid: np.ndarray,
    effective_method: str,
    threshold: Optional[float],
    pre_paths: Sequence[_PathLike],
    tile_size: int,
    min_bimodality: float,
    max_flood_db: Optional[float],
    channel_label: str,
) -> Tuple[float, bool, int]:
    """Return ``(threshold_value, use_strict_lt, bimodal_tiles_used)``."""
    if effective_method == "threshold":
        if threshold is None:
            raise ValueError(
                "Method 'threshold' requires an explicit `threshold` value."
            )
        return float(threshold), False, 0
    if effective_method == "log_ratio":
        return (float(threshold) if threshold is not None else -3.0), False, 0
    if effective_method == "zscore":
        return (float(threshold) if threshold is not None else -2.0), False, 0
    if threshold is not None:
        return float(threshold), False, 0

    valid_vals = signal[valid]
    if effective_method == "tiled_otsu":
        thr_used, bimodal_tiles = _tiled_otsu_threshold(
            signal,
            valid,
            tile_size=int(tile_size),
            min_bimodality=float(min_bimodality),
            require_negative_dark=bool(pre_paths),
            max_dark_mean=max_flood_db if not pre_paths else None,
        )
    else:
        thr_used = _otsu_threshold(valid_vals)
        bimodal_tiles = 0

    use_strict_lt = float(np.max(valid_vals) - np.min(valid_vals)) > 1e-12
    if (
        not pre_paths
        and effective_method in ("otsu", "tiled_otsu")
        and max_flood_db is None
        and thr_used > -12.0
    ):
        logger.warning(
            "Single-scene %s (%s) selected a high threshold (%.2f dB > -12.0 dB), "
            "which can over-flag land pixels when little or no open water is "
            "present. Consider setting %s or providing "
            "pre_flood_path.",
            effective_method,
            channel_label,
            thr_used,
            (
                "vh_max_flood_db (e.g. -20.0)"
                if channel_label == "VH"
                else "max_flood_db (e.g. -14.0)"
            ),
        )
    return thr_used, use_strict_lt, bimodal_tiles


def _classify_channel(
    signal: np.ndarray,
    during_db: np.ndarray,
    valid: np.ndarray,
    effective_method: str,
    threshold: Optional[float],
    grow_threshold: Optional[float],
    cap_db: Optional[float],
    pre_paths: Sequence[_PathLike],
    tile_size: int,
    min_bimodality: float,
    channel_label: str,
    grow_name: str = "grow_threshold",
) -> Tuple[np.ndarray, np.ndarray, float, int]:
    """Classify one SAR signal into ``(seed_mask, grow_mask, thr, bimodal_tiles)``."""
    thr_used, use_strict, bimodal_tiles = _resolve_channel_threshold(
        signal=signal,
        valid=valid,
        effective_method=effective_method,
        threshold=threshold,
        pre_paths=pre_paths,
        tile_size=tile_size,
        min_bimodality=min_bimodality,
        max_flood_db=cap_db,
        channel_label=channel_label,
    )
    if grow_threshold is not None and float(grow_threshold) < thr_used:
        raise ValueError(
            f"{grow_name} ({grow_threshold}) must be >= effective threshold "
            f"({thr_used:.4f}) for {channel_label}."
        )
    seed = valid & ((signal < thr_used) if use_strict else (signal <= thr_used))
    if pre_paths and threshold is None:
        seed &= signal < 0.0
    if cap_db is not None:
        seed &= during_db <= float(cap_db)

    if grow_threshold is not None:
        grow = valid & (signal <= float(grow_threshold))
        if pre_paths and threshold is None:
            grow &= signal < 0.0
        if cap_db is not None:
            grow &= during_db <= float(cap_db)
    else:
        grow = seed
    return seed, grow, thr_used, bimodal_tiles


def _pixel_area_m2(profile: Dict[str, Any]) -> Optional[float]:
    """Compute nominal pixel area in m^2 (converting projected linear units)."""
    crs = profile.get("_crs")
    res_x, res_y = profile["_res"]
    if crs is None:
        return None
    if crs.is_projected:
        t = profile["transform"]
        unit_to_m = float(crs.linear_units_factor[1])
        area_crs_units = abs(float(t.a) * float(t.e) - float(t.b) * float(t.d))
        return float(area_crs_units * (unit_to_m**2))
    if crs.is_geographic:
        b = profile["_bounds"]
        lat_mid = 0.5 * (b.bottom + b.top)
        m_per_deg_lat = 111320.0
        m_per_deg_lon = 111320.0 * max(math.cos(math.radians(lat_mid)), 1e-6)
        return float(abs(res_x) * m_per_deg_lon * abs(res_y) * m_per_deg_lat)
    return None


def _nan_gradient_axis0(arr: np.ndarray, spacing: float) -> np.ndarray:
    """Compute NaN-aware gradient along axis 0 using one-sided differences at void edges."""
    n = arr.shape[0]
    finite = np.isfinite(arr)
    grad = np.full(arr.shape, np.nan, dtype=np.float64)
    if n < 2:
        return grad

    m0 = finite[0] & finite[1]
    if np.any(m0):
        grad[0, m0] = (arr[1, m0] - arr[0, m0]) / spacing

    mn = finite[-2] & finite[-1]
    if np.any(mn):
        grad[-1, mn] = (arr[-1, mn] - arr[-2, mn]) / spacing

    if n > 2:
        mid = finite[1:-1]
        prev_ok = finite[:-2]
        next_ok = finite[2:]
        both = mid & prev_ok & next_ok
        fwd = mid & (~prev_ok) & next_ok
        bwd = mid & prev_ok & (~next_ok)

        g_mid = grad[1:-1]
        if np.any(both):
            g_mid[both] = (arr[2:][both] - arr[:-2][both]) / (2.0 * spacing)
        if np.any(fwd):
            g_mid[fwd] = (arr[2:][fwd] - arr[1:-1][fwd]) / spacing
        if np.any(bwd):
            g_mid[bwd] = (arr[1:-1][bwd] - arr[:-2][bwd]) / spacing
    return grad


def _compute_slope_deg(
    dem_arr: np.ndarray, dem_valid: np.ndarray, profile: Dict[str, Any]
) -> np.ndarray:
    """Compute terrain slope in degrees from a DEM aligned to *profile* (meters elevation)."""
    crs = profile.get("_crs")
    res_x, res_y = profile["_res"]
    t = profile["transform"]
    if crs is not None and crs.is_geographic:
        b = profile["_bounds"]
        lat_mid = 0.5 * (b.bottom + b.top)
        dy_m = float(abs(res_y) * 111320.0)
        dx_m = float(abs(res_x) * 111320.0 * max(math.cos(math.radians(lat_mid)), 1e-6))
    elif crs is not None and crs.is_projected:
        unit_to_m = float(crs.linear_units_factor[1])
        dy_m = float(math.hypot(t.b, t.e) * unit_to_m)
        dx_m = float(math.hypot(t.a, t.d) * unit_to_m)
    else:
        dy_m = float(abs(res_y))
        dx_m = float(abs(res_x))
    work = np.where(dem_valid, dem_arr, np.nan)
    dz_dy = _nan_gradient_axis0(work, dy_m)
    dz_dx = _nan_gradient_axis0(work.T, dx_m).T
    grad_mag = np.hypot(dz_dx, dz_dy)
    return np.degrees(np.arctan(grad_mag))


def detect_sar_flood(
    during_flood_path: _PathLike,
    output_path: _PathLike,
    pre_flood_path: Optional[Union[_PathLike, Sequence[_PathLike]]] = None,
    band: int = 1,
    method: str = "auto",
    threshold: Optional[float] = None,
    max_flood_db: Optional[float] = None,
    is_db: bool = False,
    speckle_method: Optional[str] = "lee",
    speckle_window: int = 5,
    enl: float = 4.0,
    dem_path: Optional[_PathLike] = None,
    max_slope_deg: float = 10.0,
    exclude_dem_nodata: bool = True,
    permanent_water_path: Optional[_PathLike] = None,
    min_area_pixels: int = 0,
    vector_output_path: Optional[_PathLike] = None,
    nodata: Optional[float] = None,
    verbose: bool = True,
    *,
    tile_size: int = 256,
    min_bimodality: float = 2.0,
    grow_threshold: Optional[float] = None,
    max_hole_pixels: int = 0,
    during_vh_path: Optional[_PathLike] = None,
    pre_vh_path: Optional[Union[_PathLike, Sequence[_PathLike]]] = None,
    vh_band: Optional[int] = None,
    dual_pol_mode: str = "fused",
    vh_threshold: Optional[float] = None,
    vh_grow_threshold: Optional[float] = None,
    vh_max_flood_db: Optional[float] = None,
    double_bounce_db: Optional[float] = None,
) -> Dict[str, Any]:
    """Detect open-water (and optional double-bounce) flood extent from SAR GeoTIFFs.

    Supports three temporal modes depending on ``pre_flood_path``:
    - **Single during-flood scene** (``pre_flood_path=None``): thresholds low
      backscatter in dB using Otsu (default), split-based bimodal
      ``tiled_otsu``, or a fixed ``threshold`` (e.g. ``-15.0``).
    - **Bi-temporal change** (single ``pre_flood_path``): computes decibel change
      ``during_db - pre_db`` and classifies negative drops using Otsu,
      ``tiled_otsu``, or a fixed ``log_ratio`` drop threshold (default ``-3.0``
      dB when ``method='log_ratio'``).
    - **Temporal baseline** (list of ``>= 2`` ``pre_flood_path`` scenes):
      computes pixel-wise baseline mean and std in dB (std floored at ``0.5`` dB);
      ``method='auto'`` or ``'zscore'`` detects flood pixels using
      ``zscore <= threshold`` (default ``-2.0`` standard deviations), whereas
      ``'log_ratio'``, ``'otsu'``, ``'tiled_otsu'``, and ``'threshold'`` operate
      on the decibel drop ``during_db - mean_pre`` from the multi-date baseline.

    Additional accuracy enhancements:
    - **Split-based bimodal Otsu** (``method='tiled_otsu'``): splits the raster
      into overlapping tiles of size ``tile_size`` (at most 1024 tiles are
      evaluated, so very large scenes are sampled with a wider stride that can
      leave gaps between tiles; increase ``tile_size`` for full coverage),
      keeps only bimodal water/land tiles passing the minor-class fraction
      (``>= 0.10``), normalized between-class variance ratio (``>= 0.72``), and
      Ashman's D >= ``min_bimodality`` gates, and takes the median threshold
      (falling back to global Otsu if no tile is bimodal).
    - **Hysteresis region growing & hole filling**: supply ``grow_threshold``
      (``>=`` core threshold) to expand confident flood seeds into connected
      lower-confidence pixels, and ``max_hole_pixels`` to fill small interior
      non-flood holes without overwriting NoData, permanent water, or steep DEM
      pixels.
    - **Dual-polarization VV + VH**: pass ``during_vh_path`` (and ``pre_vh_path``
      when using pre-flood scenes) or ``vh_band`` for multi-band GeoTIFFs. Modes:
      ``'fused'`` (mean dB), ``'union'`` (VV | VH), ``'intersection'`` (VV & VH).
      In ``'fused'`` mode ``threshold`` and ``grow_threshold`` apply to the mean
      of VV and VH in dB, or to its change in dB (standard deviations for
      ``'zscore'``), not to VV alone. In ``'union'`` and
      ``'intersection'`` modes VH has its own ``vh_threshold`` and
      ``vh_grow_threshold``, because VH is usually several dB darker than VV.
    - **Double-bounce flooded vegetation/urban** (``double_bounce_db``): flags
      co-pol backscatter increases ``>= double_bounce_db`` (e.g. ``3.0`` dB)
      outside open water as class ``2`` in the output mask.

    Args:
        during_flood_path: Path to the during-flood SAR GeoTIFF.
        output_path: Path to write the uint8 flood mask (``1`` = open-water
            flood, ``2`` = double-bounce flood when enabled, ``0`` = non-flood,
            ``255`` = NoData).
        pre_flood_path: Optional dry/baseline SAR GeoTIFF path or sequence of paths.
        band: 1-indexed SAR band (typically VV) to read from input GeoTIFF(s).
            Defaults to ``1``.
        method: Detection method from ``FLOOD_METHODS`` (``'auto'``, ``'otsu'``,
            ``'tiled_otsu'``, ``'log_ratio'``, ``'zscore'``, ``'threshold'``).
            Defaults to ``'auto'``.
        threshold: Optional explicit threshold (in dB for single-scene,
            log-ratio, or baseline-mean change methods, or standard deviations
            for ``'zscore'``). When ``pre_flood_path`` is set and ``threshold``
            is ``None``, automatic detection additionally enforces a negative
            backscatter drop (``signal < 0``); an explicit ``threshold`` is
            evaluated directly via ``signal <= threshold``. Applies to the mean
            of VV and VH in ``'fused'`` dual-pol mode.
        max_flood_db: Optional upper dB cap on during-flood VV backscatter
            (e.g. ``-14.0``) to ensure flood candidates also appear dark in SAR.
            Caps apply to seeds and region growing, not to filled holes. In
            ``'union'`` mode this caps only the VV branch, so pixels detected
            in VH can exceed it.
        is_db: Set ``True`` if input GeoTIFFs are already in decibels (dB).
        speckle_method: Optional speckle filter applied before dB conversion
            (``'lee'``, ``'refined_lee'``, ``'median'``, ``'boxcar'``, or ``None``).
            Note that ``'refined_lee'`` uses a simplified 8-direction
            minimum-variance half-plane approximation (results may differ from
            SNAP's Refined Lee implementation).
        speckle_window: Odd filter window size ``>= 3``. Defaults to ``5``.
        enl: Equivalent Number of Looks for Lee filters. Defaults to ``4.0``.
        dem_path: Optional aligned DEM GeoTIFF (elevations in metres); slope is
            computed using one-sided differences adjacent to DEM voids, and
            pixels steeper than ``max_slope_deg`` are excluded to suppress
            radar shadow false positives.
        max_slope_deg: Maximum allowed slope in degrees (``>= 0``) when
            ``dem_path`` is set. Defaults to ``10.0``.
        exclude_dem_nodata: When ``True`` (default), pixels where DEM slope
            is non-finite (missing DEM data or isolated valid pixels with no
            finite neighbor along an axis) are conservatively excluded from
            flood candidates. Set ``False`` to keep flood candidates where DEM
            slope is undefined.
        permanent_water_path: Optional aligned binary mask GeoTIFF (``> 0``) of
            permanent water to exclude from new flood extent.
        min_area_pixels: Remove connected flood patches smaller than this pixel
            count. Defaults to ``0`` (keep all).
        vector_output_path: Optional vector file path (e.g. ``.geojson``, ``.gpkg``)
            to export dissolved/extracted flood polygons.
        nodata: Optional extra NoData value for SAR inputs.
        verbose: Log progress and summary metrics. Defaults to ``True``.
        tile_size: Tile edge length (in pixels, ``>= 16``) for
            ``method='tiled_otsu'``. Defaults to ``256``.
        min_bimodality: Minimum Ashman's D separation (``> 0``) for a tile to
            contribute to ``tiled_otsu``. Defaults to ``2.0``.
        grow_threshold: Optional relaxed hysteresis threshold (``>=`` core
            threshold) for 8-connected region growing from confident flood seeds.
            Applies to the mean of VV and VH in ``'fused'`` dual-pol mode.
        max_hole_pixels: Maximum interior non-flood hole area (in pixels) to
            fill inside detected open-water flood polygons. Defaults to ``0``.
        during_vh_path: Optional aligned during-flood VH GeoTIFF path for
            dual-polarization detection.
        pre_vh_path: Optional aligned pre-flood/baseline VH GeoTIFF path or
            sequence matching ``pre_flood_path``.
        vh_band: Optional 1-indexed VH band when reading dual-pol bands from
            multi-band GeoTIFF(s).
        dual_pol_mode: How to combine VV and VH in dual-pol mode: ``'fused'``
            (default), ``'union'``, or ``'intersection'``.
        vh_threshold: Optional explicit VH threshold for ``'union'`` and
            ``'intersection'`` modes, in the same units as ``threshold``.
            Required without ``pre_flood_path`` when ``threshold`` is set; with
            ``pre_flood_path`` it defaults to ``threshold``. Raises
            ``ValueError`` in ``'fused'`` mode or without VH input.
        vh_grow_threshold: Optional VH hysteresis threshold (``>=`` the VH core
            threshold) for ``'union'`` and ``'intersection'`` modes. Required
            without ``pre_flood_path`` when ``grow_threshold`` is set; with
            ``pre_flood_path`` it defaults to ``grow_threshold``. Raises
            ``ValueError`` in ``'fused'`` mode or without VH input.
        vh_max_flood_db: Optional upper dB cap on during-flood VH backscatter.
            In ``'union'`` mode this caps only the VH branch.
        double_bounce_db: Optional positive VV backscatter increase threshold
            (dB, e.g. ``3.0``) to detect flooded vegetation/urban double-bounce
            (requires ``pre_flood_path``). Written as class ``2``. Pixels must
            also have during-flood VV ``>= -12`` dB and, with VH input, a VV
            change no more than ``0.5`` dB below the VH change.

    Returns:
        Dictionary with the following keys:

        - ``output_path``: Written uint8 flood mask GeoTIFF path.
        - ``vector_output_path``: Written vector path, or ``None``.
        - ``method``: Effective detection method name.
        - ``threshold_used``: Primary (VV or fused VV+VH) threshold used.
        - ``open_water_pixels``: Count of class-``1`` open-water flood pixels.
        - ``double_bounce_pixels``: Count of class-``2`` double-bounce pixels
          (``0`` when ``double_bounce_db`` is ``None``).
        - ``flood_pixels``: Total flood pixels across classes ``1`` and ``2``
          (``open_water_pixels + double_bounce_pixels``; equals
          ``open_water_pixels`` when ``double_bounce_db`` is ``None``).
        - ``valid_pixels``: Total valid overlapping SAR pixels.
        - ``flood_fraction``: Total flood fraction
          (``flood_pixels / valid_pixels``; includes class ``2`` when enabled).
        - ``flood_area_m2``: Total flood area in square metres across classes
          ``1`` and ``2`` (or ``None`` if CRS is unknown).
        - ``permanent_water_excluded_pixels``: Count of permanent-water pixels
          that would otherwise have been flood candidates (including hysteresis
          growth, hole filling, and double-bounce detection), counted before
          min-area filtering.
        - ``bimodal_tiles_used``: Number of bimodal tiles selected by
          ``tiled_otsu`` (``0`` for other methods or global Otsu fallback).
        - ``dual_pol_mode``: Dual-polarization mode used, or ``None``.
        - ``vh_threshold_used``: Secondary VH threshold in ``'union'`` or
          ``'intersection'`` mode, or ``None``.

    Note:
        The raster mask and any vector output (including multi-file formats
        such as Shapefiles) are staged completely before publication and
        committed together under per-destination locks.
    """
    method_norm = str(method).strip().lower()
    if method_norm not in FLOOD_METHODS:
        raise ValueError(
            f"Unsupported flood detection method '{method}'. Choose from {FLOOD_METHODS}."
        )
    dual_pol_norm = str(dual_pol_mode).strip().lower()
    if dual_pol_norm not in DUAL_POL_MODES:
        raise ValueError(
            f"Unsupported dual_pol_mode '{dual_pol_mode}'. "
            f"Choose from {DUAL_POL_MODES}."
        )
    if (
        isinstance(min_area_pixels, bool)
        or not isinstance(min_area_pixels, Integral)
        or min_area_pixels < 0
    ):
        raise ValueError(
            f"min_area_pixels must be a non-negative integer, got {min_area_pixels!r}."
        )
    if (
        isinstance(max_hole_pixels, bool)
        or not isinstance(max_hole_pixels, Integral)
        or max_hole_pixels < 0
    ):
        raise ValueError(
            f"max_hole_pixels must be a non-negative integer, got {max_hole_pixels!r}."
        )
    if (
        isinstance(tile_size, bool)
        or not isinstance(tile_size, Integral)
        or tile_size < 16
    ):
        raise ValueError(f"tile_size must be an integer >= 16, got {tile_size!r}.")
    if (
        isinstance(min_bimodality, bool)
        or not isinstance(min_bimodality, (int, float, np.number))
        or not np.isfinite(float(min_bimodality))
        or float(min_bimodality) <= 0.0
    ):
        raise ValueError(
            f"min_bimodality must be finite and > 0, got {min_bimodality!r}."
        )
    if threshold is not None and (
        isinstance(threshold, bool)
        or not isinstance(threshold, (int, float, np.number))
        or not np.isfinite(float(threshold))
    ):
        raise ValueError(f"threshold must be finite, got {threshold!r}.")
    if grow_threshold is not None and (
        isinstance(grow_threshold, bool)
        or not isinstance(grow_threshold, (int, float, np.number))
        or not np.isfinite(float(grow_threshold))
    ):
        raise ValueError(f"grow_threshold must be finite, got {grow_threshold!r}.")
    for vh_name, vh_value in (
        ("vh_threshold", vh_threshold),
        ("vh_grow_threshold", vh_grow_threshold),
    ):
        if vh_value is not None and (
            isinstance(vh_value, bool)
            or not isinstance(vh_value, (int, float, np.number))
            or not np.isfinite(float(vh_value))
        ):
            raise ValueError(f"{vh_name} must be finite, got {vh_value!r}.")
    if max_flood_db is not None and (
        isinstance(max_flood_db, bool)
        or not isinstance(max_flood_db, (int, float, np.number))
        or not np.isfinite(float(max_flood_db))
    ):
        raise ValueError(f"max_flood_db must be finite, got {max_flood_db!r}.")
    if vh_max_flood_db is not None and (
        isinstance(vh_max_flood_db, bool)
        or not isinstance(vh_max_flood_db, (int, float, np.number))
        or not np.isfinite(float(vh_max_flood_db))
    ):
        raise ValueError(f"vh_max_flood_db must be finite, got {vh_max_flood_db!r}.")
    if double_bounce_db is not None and (
        isinstance(double_bounce_db, bool)
        or not isinstance(double_bounce_db, (int, float, np.number))
        or not np.isfinite(float(double_bounce_db))
        or float(double_bounce_db) <= 0.0
    ):
        raise ValueError(
            f"double_bounce_db must be finite and > 0, got {double_bounce_db!r}."
        )
    if (
        isinstance(max_slope_deg, bool)
        or not isinstance(max_slope_deg, (int, float, np.number))
        or not np.isfinite(float(max_slope_deg))
        or float(max_slope_deg) < 0.0
    ):
        raise ValueError(
            f"max_slope_deg must be finite and >= 0, got {max_slope_deg!r}."
        )
    if vh_band is not None:
        if (
            isinstance(vh_band, bool)
            or not isinstance(vh_band, Integral)
            or vh_band < 1
        ):
            raise ValueError(f"vh_band must be an integer >= 1, got {vh_band!r}.")
        if during_vh_path is None and int(vh_band) == int(band):
            raise ValueError(
                "vh_band must differ from band when during_vh_path is not provided."
            )
    sm_norm: Optional[str] = None
    if speckle_method is not None:
        sm_norm = _validate_speckle_params(speckle_method, speckle_window, enl)

    pre_paths: List[_PathLike] = []
    if pre_flood_path is not None:
        if isinstance(pre_flood_path, (str, os.PathLike)):
            pre_paths = [pre_flood_path]
        else:
            pre_paths = list(pre_flood_path)
            if not pre_paths:
                raise ValueError("pre_flood_path sequence cannot be empty.")

    if double_bounce_db is not None and not pre_paths:
        raise ValueError(
            "double_bounce_db requires pre_flood_path to measure backscatter increase."
        )

    use_dual_pol = (during_vh_path is not None) or (vh_band is not None)
    if not use_dual_pol:
        if pre_vh_path is not None:
            raise ValueError(
                "pre_vh_path requires during_vh_path or vh_band to be specified."
            )
        if vh_max_flood_db is not None:
            raise ValueError(
                "vh_max_flood_db requires dual-polarization input "
                "(during_vh_path or vh_band)."
            )
        if dual_pol_norm != "fused":
            raise ValueError(
                f"dual_pol_mode='{dual_pol_norm}' requires dual-polarization "
                "input (during_vh_path or vh_band)."
            )

    for vv_name, vv_value, vh_name, vh_value in (
        ("threshold", threshold, "vh_threshold", vh_threshold),
        ("grow_threshold", grow_threshold, "vh_grow_threshold", vh_grow_threshold),
    ):
        if vh_value is not None:
            if not use_dual_pol:
                raise ValueError(
                    f"{vh_name} requires dual-polarization input "
                    "(during_vh_path or vh_band)."
                )
            if dual_pol_norm == "fused":
                raise ValueError(
                    f"{vh_name} is not used in dual_pol_mode='fused', where "
                    f"{vv_name} applies to the mean of VV and VH. Use "
                    "dual_pol_mode='union' or 'intersection' for separate "
                    "VH thresholds."
                )
        elif (
            vv_value is not None
            and use_dual_pol
            and dual_pol_norm != "fused"
            and not pre_paths
        ):
            raise ValueError(
                f"{vh_name} is required when {vv_name} is set in "
                f"dual_pol_mode='{dual_pol_norm}' without pre_flood_path, "
                "because VV and VH have different absolute dB levels."
            )
    # Baseline change signals are comparable across channels, so VH defaults to VV
    vh_thr = threshold if vh_threshold is None else vh_threshold
    vh_grow = grow_threshold if vh_grow_threshold is None else vh_grow_threshold

    pre_vh_paths: List[_PathLike] = []
    if pre_vh_path is not None:
        if isinstance(pre_vh_path, (str, os.PathLike)):
            pre_vh_paths = [pre_vh_path]
        else:
            pre_vh_paths = list(pre_vh_path)
            if not pre_vh_paths:
                raise ValueError("pre_vh_path sequence cannot be empty.")

    if pre_vh_paths and not pre_paths:
        raise ValueError("pre_vh_path requires pre_flood_path to be specified.")

    if during_vh_path is not None and pre_paths:
        if not pre_vh_paths:
            raise ValueError(
                "pre_vh_path is required when both during_vh_path and "
                "pre_flood_path are provided."
            )
        if len(pre_vh_paths) != len(pre_paths):
            raise ValueError(
                f"Length of pre_vh_path ({len(pre_vh_paths)}) must match "
                f"pre_flood_path ({len(pre_paths)})."
            )
    elif during_vh_path is None and vh_band is not None and pre_vh_paths:
        raise ValueError(
            "pre_vh_path cannot be combined with vh_band when during_vh_path is "
            "not provided; pass multi-band pre_flood_path rasters or provide "
            "during_vh_path."
        )

    vh_band_idx = int(vh_band) if vh_band is not None else 1

    input_paths_to_protect = [during_flood_path, *pre_paths]
    if during_vh_path is not None:
        input_paths_to_protect.append(during_vh_path)
    if pre_vh_paths:
        input_paths_to_protect.extend(pre_vh_paths)
    if dem_path is not None:
        input_paths_to_protect.append(dem_path)
    if permanent_water_path is not None:
        input_paths_to_protect.append(permanent_water_path)
    protected_resolved = {
        os.path.normcase(str(Path(os.fspath(p)).resolve()))
        for p in input_paths_to_protect
    }
    protected_pinned = {
        os.path.normcase(pin_destination_path(p)[1]) for p in input_paths_to_protect
    }
    _, pinned_out = pin_destination_path(output_path)
    out_resolved = os.path.normcase(str(Path(os.fspath(output_path)).resolve()))
    if (
        out_resolved in protected_resolved
        or os.path.normcase(pinned_out) in protected_pinned
    ):
        raise ValueError(
            f"output_path '{os.fspath(output_path)}' would overwrite an input raster."
        )
    validate_destination_path(pinned_out)
    if vector_output_path is not None:
        _, pinned_vec = pin_destination_path(vector_output_path)
        vec_resolved = os.path.normcase(
            str(Path(os.fspath(vector_output_path)).resolve())
        )
        if (
            vec_resolved in protected_resolved
            or vec_resolved == out_resolved
            or os.path.normcase(pinned_vec) in protected_pinned
            or os.path.normcase(pinned_vec) == os.path.normcase(pinned_out)
        ):
            raise ValueError(
                f"vector_output_path '{os.fspath(vector_output_path)}' collides with "
                "an input or raster output path."
            )
        validate_destination_path(pinned_vec, check_sidecars=False)
        _check_vector_export_available()

    def _load_db(
        path: _PathLike, ref_prof: Optional[Dict[str, Any]], band_idx: int = band
    ) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
        arr_3d, val_3d, prof = _read_raster_bands(path, bands=[band_idx])
        if ref_prof is not None:
            _check_aligned_profiles(ref_prof, prof, os.fspath(path))
        arr2d, val2d = arr_3d[0], val_3d[0]
        if nodata is not None:
            val2d &= ~_nodata_mask(arr2d, nodata)
        if sm_norm is not None:
            arr2d = _speckle_filter_2d(
                arr2d,
                val2d,
                method=sm_norm,
                window_size=int(speckle_window),
                enl=float(enl),
                is_db=is_db,
            )
            val2d &= np.isfinite(arr2d)
        if is_db:
            db = np.where(val2d, arr2d, np.nan)
        else:
            db = np.asarray(
                linear_to_db(np.where(val2d, arr2d, np.nan)), dtype=np.float64
            )
            val2d &= np.isfinite(db)
        return db, val2d, prof

    during_vv_db, valid, ref_profile = _load_db(during_flood_path, None, band_idx=band)
    during_vh_db: Optional[np.ndarray] = None
    if use_dual_pol:
        vh_src = during_vh_path if during_vh_path is not None else during_flood_path
        during_vh_db, vh_valid, _ = _load_db(vh_src, ref_profile, band_idx=vh_band_idx)
        valid &= vh_valid

    def _effective_method_for_mode() -> str:
        if not pre_paths:
            eff = "otsu" if method_norm == "auto" else method_norm
            if eff in ("log_ratio", "zscore"):
                raise ValueError(
                    f"Method '{eff}' requires pre_flood_path to be provided."
                )
            return eff
        if len(pre_paths) == 1:
            eff = "otsu" if method_norm == "auto" else method_norm
            if eff == "zscore":
                raise ValueError(
                    "Method 'zscore' requires at least 2 baseline pre_flood_path rasters."
                )
            return eff
        return "zscore" if method_norm == "auto" else method_norm

    effective_method = _effective_method_for_mode()
    use_zscore = effective_method == "zscore"

    def _pair_baseline_signal(
        during_arr: np.ndarray,
        base_valid: np.ndarray,
        vv_paths: Sequence[_PathLike],
        vh_paths_opt: Optional[Sequence[_PathLike]] = None,
        band_idx: int = band,
    ) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray], Optional[np.ndarray]]:
        """Compute single-scene, bi-temporal, or Welford baseline signal.

        Returns ``(signal, valid, pre_main_ref, pre_aux_ref)`` where
        ``pre_aux_ref`` holds the mean VH baseline when ``vh_paths_opt`` is set
        so dual-pol fused mode avoids re-reading baseline rasters from disk.
        """
        if not vv_paths:
            return during_arr, base_valid, None, None

        def _load_scene(
            idx: int,
        ) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray]]:
            p_arr, p_val, _ = _load_db(vv_paths[idx], ref_profile, band_idx=band_idx)
            if vh_paths_opt is not None:
                h_arr, h_val, _ = _load_db(
                    vh_paths_opt[idx], ref_profile, band_idx=vh_band_idx
                )
                return p_arr, p_val & h_val, h_arr
            return p_arr, p_val, None

        if len(vv_paths) == 1:
            p_arr, pre_val, h_arr = _load_scene(0)
            v = base_valid & pre_val
            pre_sig = 0.5 * (p_arr + h_arr) if h_arr is not None else p_arr
            return (
                np.where(v, during_arr - pre_sig, np.nan),
                v,
                p_arr,
                h_arr,
            )

        count_pre = np.zeros(during_arr.shape, dtype=np.int32)
        mean_pre = np.zeros(during_arr.shape, dtype=np.float64)
        m2_pre = np.zeros(during_arr.shape, dtype=np.float64)
        mean_vv = (
            np.zeros(during_arr.shape, dtype=np.float64)
            if vh_paths_opt is not None
            else None
        )
        mean_vh = (
            np.zeros(during_arr.shape, dtype=np.float64)
            if vh_paths_opt is not None
            else None
        )
        for idx in range(len(vv_paths)):
            pdb, pval, hdb = _load_scene(idx)
            s_arr = 0.5 * (pdb + hdb) if hdb is not None else pdb
            ok = pval & np.isfinite(s_arr)
            if not np.any(ok):
                continue
            count_pre[ok] += 1
            cnt_ok = count_pre[ok]
            delta = s_arr[ok] - mean_pre[ok]
            mean_pre[ok] += delta / cnt_ok
            delta2 = s_arr[ok] - mean_pre[ok]
            m2_pre[ok] += delta * delta2
            if mean_vv is not None and mean_vh is not None and hdb is not None:
                mean_vv[ok] += (pdb[ok] - mean_vv[ok]) / cnt_ok
                mean_vh[ok] += (hdb[ok] - mean_vh[ok]) / cnt_ok

        min_obs = 2 if use_zscore else 1
        has_pre = count_pre >= min_obs
        v = base_valid & has_pre
        if use_zscore:
            sigma_pre = np.full(during_arr.shape, np.nan, dtype=np.float64)
            sigma_pre[has_pre] = np.maximum(
                np.sqrt(m2_pre[has_pre] / (count_pre[has_pre] - 1)), 0.5
            )
            sig = np.where(v, (during_arr - mean_pre) / sigma_pre, np.nan)
        else:
            sig = np.where(v, during_arr - mean_pre, np.nan)
        if mean_vv is not None and mean_vh is not None:
            return (
                sig,
                v,
                np.where(has_pre, mean_vv, np.nan),
                np.where(has_pre, mean_vh, np.nan),
            )
        return sig, v, np.where(has_pre, mean_pre, np.nan), None

    def _run_channel(
        sig: np.ndarray,
        dur_db: np.ndarray,
        cap_db: Optional[float],
        label: str,
        thr: Optional[float] = threshold,
        grow_thr: Optional[float] = grow_threshold,
        grow_name: str = "grow_threshold",
    ) -> Tuple[np.ndarray, np.ndarray, float, int]:
        return _classify_channel(
            signal=sig,
            during_db=dur_db,
            valid=valid,
            effective_method=effective_method,
            threshold=thr,
            grow_threshold=grow_thr,
            cap_db=cap_db,
            pre_paths=pre_paths,
            tile_size=int(tile_size),
            min_bimodality=float(min_bimodality),
            channel_label=label,
            grow_name=grow_name,
        )

    pre_vh_for_load: Optional[Sequence[_PathLike]] = None
    if use_dual_pol and pre_paths:
        pre_vh_for_load = pre_vh_paths if pre_vh_paths else pre_paths

    pre_vv_ref_db: Optional[np.ndarray] = None
    pre_vh_ref_db: Optional[np.ndarray] = None
    vh_thr_used: Optional[float] = None
    bimodal_tiles_used = 0

    if not use_dual_pol:
        signal_main, valid, pre_vv_ref_db, _ = _pair_baseline_signal(
            during_vv_db, valid, pre_paths, band_idx=band
        )
        if not np.any(valid):
            raise ValueError("No valid overlapping SAR pixels found.")
        seed_raw, grow_raw, thr_used, bimodal_tiles_used = _run_channel(
            signal_main, during_vv_db, max_flood_db, "VV"
        )
    elif dual_pol_norm == "fused":
        if during_vh_db is None:
            raise RuntimeError("during_vh_db was not loaded for dual-pol mode.")
        during_fused = 0.5 * (during_vv_db + during_vh_db)
        signal_fused, valid, pre_vv_ref_db, pre_vh_ref_db = _pair_baseline_signal(
            during_fused, valid, pre_paths, vh_paths_opt=pre_vh_for_load, band_idx=band
        )
        if not np.any(valid):
            raise ValueError("No valid overlapping SAR pixels found.")
        seed_raw, grow_raw, thr_used, bimodal_tiles_used = _run_channel(
            signal_fused, during_vv_db, max_flood_db, "VV+VH"
        )
        if vh_max_flood_db is not None:
            vh_cap_ok = during_vh_db <= float(vh_max_flood_db)
            seed_raw &= vh_cap_ok
            grow_raw &= vh_cap_ok
    else:  # dual_pol_mode in ("union", "intersection")
        if during_vh_db is None:
            raise RuntimeError("during_vh_db was not loaded for dual-pol mode.")
        signal_vv, valid_vv, pre_vv_ref_db, _ = _pair_baseline_signal(
            during_vv_db, valid, pre_paths, band_idx=band
        )
        signal_vh, valid_vh, pre_vh_ref_db, _ = _pair_baseline_signal(
            during_vh_db, valid, pre_vh_for_load or [], band_idx=vh_band_idx
        )
        valid = valid_vv & valid_vh
        if not np.any(valid):
            raise ValueError("No valid overlapping SAR pixels found.")
        seed_vv, grow_vv, thr_used, bt_vv = _run_channel(
            signal_vv, during_vv_db, max_flood_db, "VV"
        )
        seed_vh, grow_vh, vh_thr_used, bt_vh = _run_channel(
            signal_vh,
            during_vh_db,
            vh_max_flood_db,
            "VH",
            thr=vh_thr,
            grow_thr=vh_grow,
            grow_name=(
                "grow_threshold" if vh_grow_threshold is None else "vh_grow_threshold"
            ),
        )
        bimodal_tiles_used = bt_vv + bt_vh
        if dual_pol_norm == "union":
            seed_raw = seed_vv | seed_vh
            grow_raw = grow_vv | grow_vh
        else:
            seed_raw = seed_vv & seed_vh
            grow_raw = grow_vv & grow_vh

    slope_ok = np.ones(valid.shape, dtype=bool)
    if dem_path is not None:
        dem_3d, dem_v, dem_prof = _read_raster_bands(dem_path, bands=[1])
        _check_aligned_profiles(ref_profile, dem_prof, os.fspath(dem_path))
        slope_deg = _compute_slope_deg(dem_3d[0], dem_v[0], dem_prof)
        if exclude_dem_nodata:
            slope_ok = np.isfinite(slope_deg) & (slope_deg <= float(max_slope_deg))
        else:
            slope_ok = (~np.isfinite(slope_deg)) | (slope_deg <= float(max_slope_deg))
        seed_raw &= slope_ok
        grow_raw &= slope_ok

    perm_water = np.zeros(valid.shape, dtype=bool)
    if permanent_water_path is not None:
        pw_3d, pw_v, pw_prof = _read_raster_bands(permanent_water_path, bands=[1])
        _check_aligned_profiles(ref_profile, pw_prof, os.fspath(permanent_water_path))
        perm_water = pw_v[0] & (pw_3d[0] > 0)

    use_hyst = grow_threshold is not None or vh_grow_threshold is not None
    allowed = slope_ok & (~perm_water)
    open_water = _postprocess_open_water(
        seed_raw & (~perm_water),
        grow_raw & (~perm_water),
        valid & allowed,
        use_hysteresis=use_hyst,
        min_area_pixels=int(min_area_pixels),
        max_hole_pixels=int(max_hole_pixels),
    )
    db_flood = _detect_double_bounce(
        during_vv_db,
        pre_vv_ref_db,
        during_vh_db,
        pre_vh_ref_db,
        valid=valid,
        open_water=open_water,
        allowed=allowed,
        use_dual_pol=use_dual_pol,
        double_bounce_db=double_bounce_db,
        min_area_pixels=int(min_area_pixels),
    )

    perm_excluded = 0
    if permanent_water_path is not None and np.any(perm_water):
        # Count candidates before min-area filtering
        candidates = _postprocess_open_water(
            seed_raw,
            grow_raw,
            valid & slope_ok,
            use_hysteresis=use_hyst,
            min_area_pixels=0,
            max_hole_pixels=int(max_hole_pixels),
        )
        db_candidates = _detect_double_bounce(
            during_vv_db,
            pre_vv_ref_db,
            during_vh_db,
            pre_vh_ref_db,
            valid=valid,
            open_water=candidates,
            allowed=slope_ok & perm_water,
            use_dual_pol=use_dual_pol,
            double_bounce_db=double_bounce_db,
            min_area_pixels=0,
        )
        perm_excluded = int(np.sum((candidates & perm_water) | db_candidates))

    out_mask = np.full(open_water.shape, 255, dtype=np.uint8)
    out_mask[valid] = 0
    out_mask[open_water] = 1
    if double_bounce_db is not None:
        out_mask[db_flood] = 2

    gdf: Optional[Any] = None
    if vector_output_path is not None:
        from rasterio.features import shapes
        from shapely.geometry import shape
        import geopandas as gpd

        if double_bounce_db is not None:
            pairs_gv = [
                (shape(geom), int(val))
                for geom, val in shapes(
                    out_mask,
                    mask=((out_mask == 1) | (out_mask == 2)),
                    transform=ref_profile["transform"],
                )
                if val in (1, 2)
            ]
            if pairs_gv:
                gdf = gpd.GeoDataFrame(
                    {
                        "flood": [v for _, v in pairs_gv],
                        "flood_type": [
                            "open_water" if v == 1 else "double_bounce"
                            for _, v in pairs_gv
                        ],
                    },
                    geometry=[g for g, _ in pairs_gv],
                    crs=ref_profile["_crs"],
                )
            else:
                gdf = gpd.GeoDataFrame(
                    {
                        "flood": np.empty(0, dtype=np.int64),
                        "flood_type": np.empty(0, dtype=object),
                    },
                    geometry=gpd.GeoSeries(
                        [], dtype="geometry", crs=ref_profile["_crs"]
                    ),
                )
        else:
            geoms = [
                shape(geom)
                for geom, val in shapes(
                    out_mask, mask=(out_mask == 1), transform=ref_profile["transform"]
                )
                if val == 1
            ]
            if geoms:
                gdf = gpd.GeoDataFrame(
                    {"flood": [1] * len(geoms)},
                    geometry=geoms,
                    crs=ref_profile["_crs"],
                )
            else:
                gdf = gpd.GeoDataFrame(
                    {"flood": np.empty(0, dtype=np.int64)},
                    geometry=gpd.GeoSeries(
                        [], dtype="geometry", crs=ref_profile["_crs"]
                    ),
                )

    out_written, vec_written = _write_flood_outputs(
        output_path, out_mask, ref_profile, gdf, vector_output_path
    )

    open_water_pixels = int(np.sum(open_water))
    double_bounce_pixels = int(np.sum(db_flood))
    flood_pixels = open_water_pixels + double_bounce_pixels
    valid_pixels = int(np.sum(valid))
    pix_area = _pixel_area_m2(ref_profile)
    flood_area_m2 = float(flood_pixels * pix_area) if pix_area is not None else None
    flood_fraction = float(flood_pixels / valid_pixels) if valid_pixels > 0 else 0.0

    if verbose:
        logger.info(
            "SAR flood detection (%s, thr=%.3f): %d/%d valid pixels (%.2f%%)",
            effective_method,
            thr_used,
            flood_pixels,
            valid_pixels,
            100.0 * flood_fraction,
        )

    return {
        "output_path": out_written,
        "vector_output_path": vec_written,
        "method": effective_method,
        "threshold_used": thr_used,
        "flood_pixels": flood_pixels,
        "open_water_pixels": open_water_pixels,
        "double_bounce_pixels": double_bounce_pixels,
        "valid_pixels": valid_pixels,
        "flood_fraction": flood_fraction,
        "flood_area_m2": flood_area_m2,
        "permanent_water_excluded_pixels": perm_excluded,
        "bimodal_tiles_used": bimodal_tiles_used,
        "dual_pol_mode": dual_pol_norm if use_dual_pol else None,
        "vh_threshold_used": vh_thr_used,
    }
