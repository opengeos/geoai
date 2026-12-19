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
    "linear_to_db",
    "db_to_linear",
    "speckle_filter",
    "calculate_sar_indices",
    "detect_sar_flood",
]

SPECKLE_METHODS = ("lee", "refined_lee", "median", "boxcar")
SAR_INDICES = ("vv_vh_ratio", "vh_vv_ratio", "ndi", "rvi")
FLOOD_METHODS = ("auto", "otsu", "log_ratio", "zscore", "threshold")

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
    tolerance: float = 1e-6,
) -> None:
    """Ensure two raster profiles match in CRS, dimensions, resolution, bounds, and transform."""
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
    if abs(res_o[0] - res_r[0]) > tolerance or abs(res_o[1] - res_r[1]) > tolerance:
        raise ValueError(f"Resolution mismatch for '{other_name}': {res_o} != {res_r}.")
    bo, br = other_profile["_bounds"], ref_profile["_bounds"]
    if (
        abs(bo.left - br.left) > tolerance
        or abs(bo.bottom - br.bottom) > tolerance
        or abs(bo.right - br.right) > tolerance
        or abs(bo.top - br.top) > tolerance
    ):
        raise ValueError(f"Bounds mismatch for '{other_name}': {bo} != {br}.")
    if "transform" in ref_profile and "transform" in other_profile:
        to = tuple(other_profile["transform"])[:6]
        tr = tuple(ref_profile["transform"])[:6]
        if not np.allclose(to, tr, rtol=0.0, atol=tolerance):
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
) -> Dict[str, Any]:
    """Detect open-water flood extent from calibrated/RTC SAR GeoTIFF imagery.

    Supports three modes depending on ``pre_flood_path``:
    - **Single during-flood scene** (``pre_flood_path=None``): thresholds low
      backscatter in dB using Otsu (default) or a fixed ``threshold`` (e.g. ``-15.0``).
    - **Bi-temporal change** (single ``pre_flood_path``): computes decibel change
      ``during_db - pre_db`` and classifies negative drops using Otsu or a fixed
      ``log_ratio`` drop threshold (default ``-3.0`` dB when ``method='log_ratio'``).
    - **Temporal baseline** (list of ``>= 2`` ``pre_flood_path`` scenes):
      computes pixel-wise baseline mean and std in dB (std floored at ``0.5`` dB);
      ``method='auto'`` or ``'zscore'`` detects flood pixels using
      ``zscore <= threshold`` (default ``-2.0`` standard deviations), whereas
      ``'log_ratio'``, ``'otsu'``, and ``'threshold'`` operate on the decibel
      drop ``during_db - mean_pre`` from the multi-date baseline mean.

    Note:
        Single-channel SAR open-water mapping excels on non-vegetated floodplains
        and open water; dense urban streets and flooded vegetation/mangroves may
        exhibit double-bounce high backscatter rather than dark specular return.

    Args:
        during_flood_path: Path to the during-flood SAR GeoTIFF.
        output_path: Path to write the binary uint8 flood mask (``1`` = flood,
            ``0`` = non-flood, ``255`` = NoData).
        pre_flood_path: Optional dry/baseline SAR GeoTIFF path or sequence of paths.
        band: 1-indexed SAR band to read from input GeoTIFF(s). Defaults to ``1``.
        method: Detection method from ``FLOOD_METHODS`` (``'auto'``, ``'otsu'``,
            ``'log_ratio'``, ``'zscore'``, ``'threshold'``). Defaults to ``'auto'``.
        threshold: Optional explicit threshold (in dB for single-scene,
            log-ratio, or baseline-mean change methods, or standard deviations
            for ``'zscore'``). When ``pre_flood_path`` is set and ``threshold``
            is ``None``, automatic detection additionally enforces a negative
            backscatter drop (``signal < 0``); an explicit ``threshold`` is
            evaluated directly via ``signal <= threshold``.
        max_flood_db: Optional upper dB cap on ``during_flood_path`` backscatter
            (e.g. ``-14.0``) to ensure flood candidates also appear dark in SAR.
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

    Returns:
        Dictionary with ``output_path``, ``vector_output_path``, ``method``,
        ``threshold_used``, ``flood_pixels``, ``valid_pixels``, ``flood_fraction``,
        ``flood_area_m2``, and ``permanent_water_excluded_pixels``.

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
    if (
        isinstance(min_area_pixels, bool)
        or not isinstance(min_area_pixels, Integral)
        or min_area_pixels < 0
    ):
        raise ValueError(
            f"min_area_pixels must be a non-negative integer, got {min_area_pixels!r}."
        )
    if threshold is not None and (
        isinstance(threshold, bool)
        or not isinstance(threshold, (int, float, np.number))
        or not np.isfinite(float(threshold))
    ):
        raise ValueError(f"threshold must be finite, got {threshold!r}.")
    if max_flood_db is not None and (
        isinstance(max_flood_db, bool)
        or not isinstance(max_flood_db, (int, float, np.number))
        or not np.isfinite(float(max_flood_db))
    ):
        raise ValueError(f"max_flood_db must be finite, got {max_flood_db!r}.")
    if (
        isinstance(max_slope_deg, bool)
        or not isinstance(max_slope_deg, (int, float, np.number))
        or not np.isfinite(float(max_slope_deg))
        or float(max_slope_deg) < 0.0
    ):
        raise ValueError(
            f"max_slope_deg must be finite and >= 0, got {max_slope_deg!r}."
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

    input_paths_to_protect = [during_flood_path, *pre_paths]
    if dem_path is not None:
        input_paths_to_protect.append(dem_path)
    if permanent_water_path is not None:
        input_paths_to_protect.append(permanent_water_path)
    protected_resolved = {
        os.path.normcase(str(Path(os.fspath(p)).resolve()))
        for p in input_paths_to_protect
    }
    _, pinned_out = pin_destination_path(output_path)
    out_resolved = os.path.normcase(str(Path(os.fspath(output_path)).resolve()))
    if out_resolved in protected_resolved:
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
            or os.path.normcase(pinned_vec) == os.path.normcase(pinned_out)
        ):
            raise ValueError(
                f"vector_output_path '{os.fspath(vector_output_path)}' collides with "
                "an input or raster output path."
            )
        validate_destination_path(pinned_vec, check_sidecars=False)
        _check_vector_export_available()

    def _load_db(
        path: _PathLike, ref_prof: Optional[Dict[str, Any]]
    ) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
        arr_3d, val_3d, prof = _read_raster_bands(path, bands=[band])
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

    during_db, valid, ref_profile = _load_db(during_flood_path, None)

    if not pre_paths:
        effective_method = "otsu" if method_norm == "auto" else method_norm
        if effective_method in ("log_ratio", "zscore"):
            raise ValueError(
                f"Method '{effective_method}' requires pre_flood_path to be provided."
            )
        signal = during_db
    elif len(pre_paths) == 1:
        effective_method = "otsu" if method_norm == "auto" else method_norm
        if effective_method == "zscore":
            raise ValueError(
                "Method 'zscore' requires at least 2 baseline pre_flood_path rasters."
            )
        pre_db, pre_valid, _ = _load_db(pre_paths[0], ref_profile)
        valid &= pre_valid
        signal = during_db - pre_db
    else:
        effective_method = "zscore" if method_norm == "auto" else method_norm
        # Stream Welford online mean and variance across baseline scenes without stacking
        count_pre = np.zeros(during_db.shape, dtype=np.int32)
        mean_pre = np.zeros(during_db.shape, dtype=np.float64)
        m2_pre = np.zeros(during_db.shape, dtype=np.float64)
        for p in pre_paths:
            pdb, pval, _ = _load_db(p, ref_profile)
            ok = pval & np.isfinite(pdb)
            if not np.any(ok):
                continue
            count_pre[ok] += 1
            delta = pdb[ok] - mean_pre[ok]
            mean_pre[ok] += delta / count_pre[ok]
            delta2 = pdb[ok] - mean_pre[ok]
            m2_pre[ok] += delta * delta2

        use_zscore = effective_method == "zscore"
        min_obs = 2 if use_zscore else 1
        has_pre = count_pre >= min_obs
        if use_zscore:
            sigma_pre = np.full(during_db.shape, np.nan, dtype=np.float64)
            sigma_pre[has_pre] = np.maximum(
                np.sqrt(m2_pre[has_pre] / (count_pre[has_pre] - 1)), 0.5
            )
            valid &= has_pre
            signal = np.where(valid, (during_db - mean_pre) / sigma_pre, np.nan)
        else:
            valid &= has_pre
            signal = np.where(valid, during_db - mean_pre, np.nan)

    if not np.any(valid):
        raise ValueError("No valid overlapping SAR pixels found.")

    use_strict_otsu = False
    if effective_method == "threshold":
        if threshold is None:
            raise ValueError(
                "Method 'threshold' requires an explicit `threshold` value."
            )
        thr_used = float(threshold)
    elif effective_method == "log_ratio":
        thr_used = float(threshold) if threshold is not None else -3.0
    elif effective_method == "zscore":
        thr_used = float(threshold) if threshold is not None else -2.0
    else:  # otsu
        if threshold is None:
            valid_vals = signal[valid]
            thr_used = _otsu_threshold(valid_vals)
            # Strict < for bin-edge Otsu unless distribution is constant (single value)
            use_strict_otsu = float(np.max(valid_vals) - np.min(valid_vals)) > 1e-12
            if not pre_paths and max_flood_db is None and thr_used > -12.0:
                logger.warning(
                    "Single-scene Otsu selected a high threshold (%.2f dB > -12.0 dB), "
                    "which can over-flag land pixels when little or no open water is "
                    "present. Consider setting max_flood_db (e.g. -14.0) or providing "
                    "pre_flood_path.",
                    thr_used,
                )
        else:
            thr_used = float(threshold)

    flood = valid & ((signal < thr_used) if use_strict_otsu else (signal <= thr_used))
    # Automatic two-scene/baseline change detection requires an actual backscatter drop
    if pre_paths and threshold is None:
        flood &= signal < 0.0
    if max_flood_db is not None:
        flood &= during_db <= float(max_flood_db)

    if dem_path is not None:
        dem_3d, dem_v, dem_prof = _read_raster_bands(dem_path, bands=[1])
        _check_aligned_profiles(ref_profile, dem_prof, os.fspath(dem_path))
        slope_deg = _compute_slope_deg(dem_3d[0], dem_v[0], dem_prof)
        if exclude_dem_nodata:
            slope_ok = np.isfinite(slope_deg) & (slope_deg <= float(max_slope_deg))
        else:
            slope_ok = (~np.isfinite(slope_deg)) | (slope_deg <= float(max_slope_deg))
        flood &= slope_ok

    perm_excluded = 0
    if permanent_water_path is not None:
        pw_3d, pw_v, pw_prof = _read_raster_bands(permanent_water_path, bands=[1])
        _check_aligned_profiles(ref_profile, pw_prof, os.fspath(permanent_water_path))
        perm_water = pw_v[0] & (pw_3d[0] > 0)
        perm_excluded = int(np.sum(flood & perm_water))
        flood &= ~perm_water

    if min_area_pixels > 1:
        ndimage_label = _require_scipy_ndimage().label
        labeled, num_features = ndimage_label(
            flood, structure=np.ones((3, 3), dtype=int)
        )
        if num_features > 0:
            sizes = np.bincount(labeled.ravel())
            keep = sizes >= int(min_area_pixels)
            keep[0] = False
            flood = keep[labeled]

    out_mask = np.full(flood.shape, 255, dtype=np.uint8)
    out_mask[valid] = 0
    out_mask[flood] = 1

    gdf: Optional[Any] = None
    if vector_output_path is not None:
        from rasterio.features import shapes
        from shapely.geometry import shape
        import geopandas as gpd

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
                geometry=gpd.GeoSeries([], dtype="geometry", crs=ref_profile["_crs"]),
            )

    out_written, vec_written = _write_flood_outputs(
        output_path, out_mask, ref_profile, gdf, vector_output_path
    )

    flood_pixels = int(np.sum(flood))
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
        "valid_pixels": valid_pixels,
        "flood_fraction": flood_fraction,
        "flood_area_m2": flood_area_m2,
        "permanent_water_excluded_pixels": perm_excluded,
    }
