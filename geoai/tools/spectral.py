"""Lightweight spectral and hyperspectral preprocessing utilities.

Provides NumPy/SciPy/Rasterio implementations of classical optical and
hyperspectral preprocessing steps without deep-learning dependencies:

- :func:`savitzky_golay_smooth`: Savitzky-Golay smoothing (or smoothed
  derivatives) along the spectral axis with strict NoData isolation.
- :func:`continuum_removal`: Upper-convex-hull continuum removal via Andrew's
  monotone chain (avoiding Qhull degeneracy failures) for arbitrary strictly
  increasing wavelength grids.
- :func:`spectral_derivative`: 1st- and 2nd-order spectral derivatives via
  :func:`numpy.gradient`, supporting non-uniform band spacing.
- :func:`dark_object_subtraction`: additive haze correction with two-pass
  whole-scene dark-object estimation for seamless windowed GeoTIFF output.

This module keeps top-level imports restricted to standard library modules,
NumPy, and ``geoai.tools._io`` so importing ``geoai`` or ``geoai.tools`` stays
lightweight and does not eagerly import ``scipy`` or ``torch``.
"""

from __future__ import annotations

import logging
import math
import numbers
import os
import tempfile
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from typing import Any, Union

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
    from rasterio.windows import Window

    RASTERIO_AVAILABLE = True
except ImportError:
    RASTERIO_AVAILABLE = False

logger = logging.getLogger(__name__)

__all__ = [
    "DOS_METHODS",
    "SPECTRAL_DERIVATIVE_ORDERS",
    "continuum_removal",
    "dark_object_subtraction",
    "savitzky_golay_smooth",
    "spectral_derivative",
]

SPECTRAL_DERIVATIVE_ORDERS = (1, 2)
DOS_METHODS = ("min", "percentile")
_SAVGOL_MODES = ("mirror", "constant", "nearest", "wrap", "interp")
_MAX_EXACT_DOS_SAMPLES = 50_000_000
# Hyperspectral cubes hold hundreds of bands, so tiles are smaller than in the
# other raster tools: a 1024 x 1024 tile of 200 bands peaks near 10 GB.
_DEFAULT_WINDOW_SIZE = 256
_PathLike = Union[str, os.PathLike]


def _check_rasterio_available() -> None:
    """Raise an informative ImportError when rasterio is not installed."""
    if not RASTERIO_AVAILABLE:
        raise ImportError(
            "rasterio is required for file-based spectral preprocessing. "
            "Install it with: pip install rasterio"
        )


def _is_path_like(value: Any) -> bool:
    """Return True if *value* is a string or ``os.PathLike``."""
    return isinstance(value, (str, os.PathLike))


def _validate_nodata(nodata: numbers.Real | None) -> int | float | None:
    """Validate an optional numeric NoData sentinel, preserving integers exactly."""
    if nodata is None:
        return None
    if isinstance(nodata, bool) or not isinstance(nodata, numbers.Real):
        raise ValueError(f"nodata must be a real number or None, got {nodata!r}.")
    if isinstance(nodata, (int, np.integer)):
        return int(nodata)
    return float(nodata)


def _validate_window_size(window_size: int | None) -> int | None:
    """Validate an optional positive integer tile size."""
    if window_size is None:
        return None
    if (
        isinstance(window_size, bool)
        or not isinstance(window_size, (int, np.integer))
        or int(window_size) < 1
    ):
        raise ValueError(
            f"window_size must be a positive integer or None, got {window_size!r}."
        )
    return int(window_size)


def _resolve_spectral_axis(ndim: int, axis: int | None) -> int:
    """Resolve and validate the spectral axis for 1D, 2D, or 3D arrays."""
    if axis is None:
        if ndim == 1:
            return 0
        if ndim == 2:
            return 1
        if ndim == 3:
            return 0
        raise ValueError(
            f"Cannot infer spectral axis for {ndim}D array; specify axis explicitly."
        )
    if isinstance(axis, bool) or not isinstance(axis, (int, np.integer)):
        raise ValueError(f"axis must be an integer or None, got {axis!r}.")
    ax = int(axis)
    if ax < -ndim or ax >= ndim:
        raise ValueError(
            f"axis {ax} is out of bounds for array with {ndim} dimensions."
        )
    return ax % ndim


def _validate_wavelengths(
    wavelengths: Sequence[float] | None, n_bands: int
) -> np.ndarray:
    """Return a validated, strictly increasing 1D float64 wavelength array."""
    if wavelengths is None:
        return np.arange(n_bands, dtype=np.float64)
    wl = np.asarray(wavelengths, dtype=np.float64)
    if wl.ndim != 1 or wl.size != n_bands:
        raise ValueError(
            f"wavelengths must be a 1D sequence of length {n_bands}, "
            f"got shape {wl.shape}."
        )
    if not np.all(np.isfinite(wl)):
        raise ValueError("wavelengths must contain only finite values.")
    if n_bands >= 2 and not np.all(np.diff(wl) > 0.0):
        raise ValueError("wavelengths must be strictly increasing.")
    return wl


def _nodata_equals_native(raw_arr: np.ndarray, nodata: numbers.Real) -> np.ndarray:
    """Compare *raw_arr* against *nodata* in *raw_arr*'s original numeric dtype."""
    if not isinstance(nodata, (int, np.integer)) and math.isnan(float(nodata)):
        if np.issubdtype(raw_arr.dtype, np.floating):
            return np.isnan(raw_arr)
        return np.zeros(raw_arr.shape, dtype=bool)
    if np.issubdtype(raw_arr.dtype, np.floating):
        nd_float = float(nodata)
        with np.errstate(over="ignore"):
            nd_native = raw_arr.dtype.type(nd_float)
        if math.isfinite(nd_float) and not np.isfinite(nd_native):
            return np.zeros(raw_arr.shape, dtype=bool)
        return np.asarray(raw_arr == nd_native, dtype=bool)
    if np.issubdtype(raw_arr.dtype, np.integer):
        if isinstance(nodata, (int, np.integer)):
            nd_int = int(nodata)
        else:
            nd_float = float(nodata)
            if not math.isfinite(nd_float) or nd_float != math.trunc(nd_float):
                return np.zeros(raw_arr.shape, dtype=bool)
            nd_int = int(nd_float)
        info = np.iinfo(raw_arr.dtype)
        if nd_int < info.min or nd_int > info.max:
            return np.zeros(raw_arr.shape, dtype=bool)
        return np.asarray(raw_arr == raw_arr.dtype.type(nd_int), dtype=bool)
    return np.asarray(
        np.asarray(raw_arr, dtype=np.float64) == float(nodata), dtype=bool
    )


def _valid_pixel_mask(
    raw: np.ndarray, nodata: numbers.Real | None
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(float64_data, boolean_valid_mask)`` honoring masks, NoData, and finiteness."""
    raw_data = np.ma.getdata(raw)
    nd_mask = _nodata_equals_native(raw_data, nodata) if nodata is not None else None
    arr = np.asarray(raw_data, dtype=np.float64)
    valid = np.isfinite(arr)
    if np.ma.isMaskedArray(raw):
        valid &= ~np.ma.getmaskarray(raw)
    if nd_mask is not None:
        valid &= ~nd_mask
    return arr, valid


def _iter_windows(height: int, width: int, window_size: int | None) -> Iterator[Any]:
    """Yield rasterio windows covering ``(height, width)``."""
    if window_size is None:
        yield Window(0, 0, width, height)
        return
    for row_off in range(0, height, window_size):
        win_h = min(window_size, height - row_off)
        for col_off in range(0, width, window_size):
            win_w = min(window_size, width - col_off)
            yield Window(col_off, row_off, win_w, win_h)


@contextmanager
def _atomic_geotiff_stage(
    output_path: _PathLike,
) -> Iterator[tuple[str, str, str]]:
    """Reserve a temporary GeoTIFF path beside *output_path* for atomic publish."""
    out_str = os.fspath(output_path)
    real_parent, pinned_out = pin_destination_path(out_str)
    validate_destination_path(pinned_out)
    os.makedirs(real_parent, exist_ok=True)
    stage_dir = tempfile.mkdtemp(dir=real_parent, prefix=".geoai_stage_")
    tmp_path: str | None = None
    try:
        tmp_path = create_temp_path(stage_dir, ".tmp_geoai_", ".tif")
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


def _resolve_file_nodata(src: Any, nodata: numbers.Real | None) -> numbers.Real | None:
    """Return the NoData sentinel for *src*, preferring its own finite tag.

    Args:
        src: Open rasterio dataset.
        nodata: Validated sentinel supplied by the caller, if any.

    Returns:
        The sentinel to mask, or ``None`` when neither source defines one.
    """
    if src.nodata is None or math.isnan(float(src.nodata)):
        return nodata
    tagged = float(src.nodata)
    # Compare in the raster dtype: 0.1 and float32(0.1) are the same sentinel.
    sentinel = np.array([tagged], dtype=src.dtypes[0])
    if nodata is not None and not _nodata_equals_native(sentinel, nodata)[0]:
        logger.warning(
            "Ignoring nodata=%s: '%s' is tagged with nodata=%s.",
            nodata,
            src.name,
            tagged,
        )
    return tagged


def _write_float32_geotiff(
    src: Any,
    output_path: _PathLike,
    window_size: int | None,
    block_fn: Callable[[np.ndarray], np.ndarray],
) -> str:
    """Apply *block_fn* to each window of *src* and publish a float32 GeoTIFF.

    The output profile is built from scratch rather than copied from *src*,
    because block sizes and compression of other formats (JPEG 2000, VRT, JPEG)
    are not always valid for a float32 GeoTIFF.

    Args:
        src: Open rasterio dataset to read from.
        output_path: Destination GeoTIFF path.
        window_size: Tile size in pixels, or ``None`` for a full-scene read.
        block_fn: Maps a masked ``(C, H, W)`` block to an array of equal shape.

    Returns:
        The output path as a string.
    """
    profile = {
        "driver": "GTiff",
        "height": src.height,
        "width": src.width,
        "count": src.count,
        "dtype": "float32",
        "crs": src.crs,
        "transform": src.transform,
        "nodata": float("nan"),
        "compress": "deflate",
        "tiled": True,
        # Large float outputs can pass the 4 GB classic TIFF limit.
        "BIGTIFF": "IF_SAFER",
    }
    gcps, gcps_crs = src.gcps
    if gcps and src.transform.is_identity:
        del profile["transform"]
        profile.update(gcps=gcps, crs=gcps_crs)
    with _atomic_geotiff_stage(output_path) as (out_str, pinned_out, tmp_path):
        with rasterio.open(tmp_path, "w", **profile) as dst:
            dst.update_tags(**src.tags())
            if src.rpcs:
                dst.rpcs = src.rpcs
            # Band descriptions often carry the wavelengths.
            dst.descriptions = src.descriptions
            for win in _iter_windows(src.height, src.width, window_size):
                block = block_fn(src.read(window=win, masked=True))
                dst.write(block.astype(np.float32), window=win)
        with publish_locks([pinned_out]):
            validate_destination_path(pinned_out)
            preserve_existing_mode(tmp_path, pinned_out)
            os.replace(tmp_path, pinned_out)
            remove_stale_sidecars(pinned_out)
    return out_str


def _apply_spectral_fn_to_array(
    raw: np.ndarray,
    axis: int | None,
    nodata: numbers.Real | None,
    fn_2d: Callable[[np.ndarray, int], np.ndarray],
    fill_value: float = float("nan"),
) -> np.ndarray:
    """Apply a vectorized spectral transform ``(N_valid, B) -> (N_valid, B)`` along *axis*."""
    arr, valid = _valid_pixel_mask(raw, nodata)
    ax = _resolve_spectral_axis(arr.ndim, axis)
    moved = np.moveaxis(arr, ax, -1)
    moved_valid = np.moveaxis(valid, ax, -1)
    orig_shape = moved.shape
    n_bands = orig_shape[-1]

    flat = moved.reshape(-1, n_bands)
    flat_valid = np.all(moved_valid.reshape(-1, n_bands), axis=1)
    out_flat = np.full(flat.shape, fill_value, dtype=np.float64)
    if np.any(flat_valid):
        out_flat[flat_valid] = fn_2d(flat[flat_valid], n_bands)
    return np.moveaxis(out_flat.reshape(orig_shape), -1, ax)


def _apply_windowed_spectral_op(
    data: _PathLike | np.ndarray,
    output_path: _PathLike | None,
    axis: int | None,
    nodata: numbers.Real | None,
    window_size: int | None,
    fn_2d: Callable[[np.ndarray, int], np.ndarray],
    validate_bands: Callable[[int], None] | None = None,
) -> str | np.ndarray:
    """Run a per-pixel spectral operation on an array or GeoTIFF file path."""
    nd = _validate_nodata(nodata)
    win_sz = _validate_window_size(window_size)

    if not _is_path_like(data):
        if output_path is not None:
            raise ValueError(
                "output_path is only supported when data is a raster file path."
            )
        arr_raw = np.asanyarray(data)
        ax = _resolve_spectral_axis(arr_raw.ndim, axis)
        if validate_bands is not None:
            validate_bands(arr_raw.shape[ax])
        return _apply_spectral_fn_to_array(
            arr_raw, axis=ax, nodata=nd, fn_2d=fn_2d, fill_value=float("nan")
        )

    _check_rasterio_available()
    with rasterio.open(data) as src:
        n_bands = src.count
        if validate_bands is not None:
            validate_bands(n_bands)
        eff_nd = _resolve_file_nodata(src, nd)
        out_nd = float("nan")

        if output_path is None:
            raw = src.read(masked=True)
            res = _apply_spectral_fn_to_array(
                raw, axis=0, nodata=eff_nd, fn_2d=fn_2d, fill_value=out_nd
            )
            return res.astype(np.float32)

        return _write_float32_geotiff(
            src,
            output_path,
            win_sz,
            lambda block: _apply_spectral_fn_to_array(
                block, axis=0, nodata=eff_nd, fn_2d=fn_2d, fill_value=out_nd
            ),
        )


def savitzky_golay_smooth(
    data: _PathLike | np.ndarray,
    output_path: _PathLike | None = None,
    *,
    window_length: int = 11,
    polyorder: int = 2,
    deriv: int = 0,
    delta: float = 1.0,
    mode: str = "interp",
    axis: int | None = None,
    nodata: float | None = None,
    window_size: int | None = _DEFAULT_WINDOW_SIZE,
) -> str | np.ndarray:
    """Apply Savitzky-Golay smoothing (or smoothed derivatives) along spectra.

    Only pixels whose bands are all valid (finite and not NoData) are filtered;
    invalid pixels are preserved as ``NaN`` (array output) or the output NoData
    sentinel (GeoTIFF output) so they never contaminate valid spectra.

    Args:
        data: 1D, 2D, or 3D NumPy array, or path to a multi-band GeoTIFF.
        output_path: Destination GeoTIFF path when ``data`` is a file path.
            When ``None``, returns a NumPy array (``float32`` for raster files,
            ``float64`` for in-memory arrays).
        window_length: Odd positive filter length (``>= 3`` and ``<= n_bands``).
        polyorder: Polynomial order (``0 <= polyorder < window_length``).
        deriv: Derivative order (``>= 0``). Defaults to ``0`` (smoothing).
        delta: Sample spacing for derivative scaling (must be ``> 0``).
        mode: Boundary extension mode passed to
            :func:`scipy.signal.savgol_filter`.
        axis: Spectral axis for array inputs. Defaults to ``0`` (1D), ``1``
            (2D, one spectrum per row), or ``0`` (3D, rasterio ``(C, H, W)``).
        nodata: Optional NoData sentinel for arrays or untagged GeoTIFFs.
            Ignored, with a warning, when a file has its own finite NoData tag.
        window_size: Tile size in pixels for GeoTIFF I/O. Defaults to 256,
            since memory grows with the band count. Pass ``None`` for a
            single full-scene read.

    Returns:
        Output GeoTIFF path string when ``output_path`` is provided, else the
        filtered NumPy array.
    """
    if (
        isinstance(window_length, bool)
        or not isinstance(window_length, (int, np.integer))
        or int(window_length) < 3
        or int(window_length) % 2 == 0
    ):
        raise ValueError(
            f"window_length must be an odd integer >= 3, got {window_length!r}."
        )
    wl_int = int(window_length)

    if (
        isinstance(polyorder, bool)
        or not isinstance(polyorder, (int, np.integer))
        or int(polyorder) < 0
        or int(polyorder) >= wl_int
    ):
        raise ValueError(
            f"polyorder must satisfy 0 <= polyorder < window_length ({wl_int}), "
            f"got {polyorder!r}."
        )
    poly_int = int(polyorder)

    if (
        isinstance(deriv, bool)
        or not isinstance(deriv, (int, np.integer))
        or int(deriv) < 0
    ):
        raise ValueError(f"deriv must be a non-negative integer, got {deriv!r}.")
    deriv_int = int(deriv)

    if (
        isinstance(delta, bool)
        or not isinstance(delta, numbers.Real)
        or not math.isfinite(float(delta))
        or float(delta) <= 0.0
    ):
        raise ValueError(f"delta must be a finite positive number, got {delta!r}.")
    delta_f = float(delta)

    if mode not in _SAVGOL_MODES:
        raise ValueError(
            f"Unsupported mode {mode!r}. Choose from: {', '.join(_SAVGOL_MODES)}."
        )

    def _validate_bands(n_bands: int) -> None:
        if wl_int > n_bands:
            raise ValueError(
                f"window_length ({wl_int}) cannot exceed the number of bands ({n_bands})."
            )

    def _run_savgol(valid_2d: np.ndarray, _n_bands: int) -> np.ndarray:
        from scipy.signal import savgol_filter

        return savgol_filter(
            valid_2d,
            window_length=wl_int,
            polyorder=poly_int,
            deriv=deriv_int,
            delta=delta_f,
            axis=-1,
            mode=mode,
        )

    return _apply_windowed_spectral_op(
        data=data,
        output_path=output_path,
        axis=axis,
        nodata=nodata,
        window_size=window_size,
        fn_2d=_run_savgol,
        validate_bands=_validate_bands,
    )


def _upper_hull_continuum(wl: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Compute continuum-removed reflectance ``y / c`` via Andrew's monotone chain."""
    n = wl.size
    wl_list = wl.tolist()
    y_list = y.tolist()
    hull_idx: list[int] = []
    for i in range(n):
        xi = wl_list[i]
        yi = y_list[i]
        while len(hull_idx) >= 2:
            j = hull_idx[-2]
            k = hull_idx[-1]
            xj, yj = wl_list[j], y_list[j]
            xk, yk = wl_list[k], y_list[k]
            cross = (xk - xj) * (yi - yj) - (yk - yj) * (xi - xj)
            if cross >= 0.0:
                hull_idx.pop()
            else:
                break
        hull_idx.append(i)

    idx_arr = np.asarray(hull_idx, dtype=np.int64)
    continuum = np.interp(wl, wl[idx_arr], y[idx_arr])
    out = np.full(n, np.nan, dtype=np.float64)
    nonzero = continuum != 0.0
    out[nonzero] = y[nonzero] / continuum[nonzero]
    zero_pair = (~nonzero) & (y == 0.0)
    out[zero_pair] = 1.0
    return out


def continuum_removal(
    data: _PathLike | np.ndarray,
    output_path: _PathLike | None = None,
    *,
    wavelengths: Sequence[float] | None = None,
    axis: int | None = None,
    nodata: float | None = None,
    window_size: int | None = _DEFAULT_WINDOW_SIZE,
) -> str | np.ndarray:
    """Compute upper-convex-hull continuum-removed reflectance spectra.

    Uses Andrew's monotone chain in :math:`O(B)` per spectrum to avoid Qhull
    degeneracy errors on flat or collinear spectra. Upper-hull vertices (and
    both endpoints) evaluate to ``1.0`` and absorption features fall below
    ``1.0``.

    Args:
        data: 1D, 2D, or 3D NumPy array, or path to a multi-band GeoTIFF.
        output_path: Destination GeoTIFF path when ``data`` is a file path.
        wavelengths: Optional strictly increasing 1D band centers matching the
            spectral axis length. Defaults to uniform indices ``0..B-1``.
        axis: Spectral axis for array inputs. Defaults to ``0`` (1D), ``1``
            (2D), or ``0`` (3D ``(C, H, W)``).
        nodata: Optional NoData sentinel for arrays or untagged GeoTIFFs.
            Ignored, with a warning, when a file has its own finite NoData tag.
        window_size: Tile size in pixels for GeoTIFF I/O. Defaults to 256,
            since memory grows with the band count. Pass ``None`` for a
            single full-scene read.

    Returns:
        Output GeoTIFF path string when ``output_path`` is provided, else the
        continuum-removed NumPy array.
    """
    wl_holder: list[np.ndarray] = []

    def _validate_bands(n_bands: int) -> None:
        if n_bands < 3:
            raise ValueError(
                f"continuum_removal requires at least 3 bands, got {n_bands}."
            )
        wl_holder.clear()
        wl_holder.append(_validate_wavelengths(wavelengths, n_bands))

    def _run_cr(valid_2d: np.ndarray, n_bands: int) -> np.ndarray:
        wl = wl_holder[0] if wl_holder else _validate_wavelengths(wavelengths, n_bands)
        out = np.empty_like(valid_2d, dtype=np.float64)
        for i in range(valid_2d.shape[0]):
            out[i] = _upper_hull_continuum(wl, valid_2d[i])
        return out

    return _apply_windowed_spectral_op(
        data=data,
        output_path=output_path,
        axis=axis,
        nodata=nodata,
        window_size=window_size,
        fn_2d=_run_cr,
        validate_bands=_validate_bands,
    )


def spectral_derivative(
    data: _PathLike | np.ndarray,
    output_path: _PathLike | None = None,
    *,
    order: int = 1,
    wavelengths: Sequence[float] | None = None,
    axis: int | None = None,
    nodata: float | None = None,
    window_size: int | None = _DEFAULT_WINDOW_SIZE,
) -> str | np.ndarray:
    """Compute 1st- or 2nd-order spectral derivatives using ``numpy.gradient``.

    Supports arbitrary strictly increasing (including non-uniform) wavelength
    grids. Second-order derivatives apply :func:`numpy.gradient` twice against
    the same ``wavelengths`` grid so non-uniform spacing stays accurate.

    Args:
        data: 1D, 2D, or 3D NumPy array, or path to a multi-band GeoTIFF.
        output_path: Destination GeoTIFF path when ``data`` is a file path.
        order: Derivative order (``1`` or ``2``). Defaults to ``1``.
        wavelengths: Optional strictly increasing 1D band centers matching the
            spectral axis length. Defaults to uniform indices ``0..B-1``.
        axis: Spectral axis for array inputs. Defaults to ``0`` (1D), ``1``
            (2D), or ``0`` (3D ``(C, H, W)``).
        nodata: Optional NoData sentinel for arrays or untagged GeoTIFFs.
            Ignored, with a warning, when a file has its own finite NoData tag.
        window_size: Tile size in pixels for GeoTIFF I/O. Defaults to 256,
            since memory grows with the band count. Pass ``None`` for a
            single full-scene read.

    Returns:
        Output GeoTIFF path string when ``output_path`` is provided, else the
        derivative NumPy array.
    """
    if (
        isinstance(order, bool)
        or not isinstance(order, (int, np.integer))
        or int(order) not in SPECTRAL_DERIVATIVE_ORDERS
    ):
        raise ValueError(
            f"Unsupported derivative order {order!r}. "
            f"Choose from: {SPECTRAL_DERIVATIVE_ORDERS}."
        )
    order_int = int(order)
    wl_holder: list[np.ndarray] = []

    def _validate_bands(n_bands: int) -> None:
        if n_bands < order_int + 1:
            raise ValueError(
                f"order={order_int} derivative requires at least {order_int + 1} bands, "
                f"got {n_bands}."
            )
        wl_holder.clear()
        wl_holder.append(_validate_wavelengths(wavelengths, n_bands))

    def _run_deriv(valid_2d: np.ndarray, n_bands: int) -> np.ndarray:
        wl = wl_holder[0] if wl_holder else _validate_wavelengths(wavelengths, n_bands)
        edge_order = 2 if n_bands >= 3 else 1
        out = np.gradient(valid_2d, wl, axis=-1, edge_order=edge_order)
        if order_int == 2:
            out = np.gradient(out, wl, axis=-1, edge_order=edge_order)
        return out

    return _apply_windowed_spectral_op(
        data=data,
        output_path=output_path,
        axis=axis,
        nodata=nodata,
        window_size=window_size,
        fn_2d=_run_deriv,
        validate_bands=_validate_bands,
    )


def _validate_haze_values(haze_values: Sequence[float], n_bands: int) -> np.ndarray:
    """Validate an explicit per-band haze vector."""
    hv = np.asarray(haze_values, dtype=np.float64)
    if hv.ndim != 1 or hv.size != n_bands:
        raise ValueError(
            f"haze_values must be a 1D sequence of length {n_bands}, "
            f"got shape {hv.shape}."
        )
    if not np.all(np.isfinite(hv)):
        raise ValueError("haze_values must contain only finite values.")
    return hv


def _estimate_haze_from_array(
    arr: np.ndarray,
    valid: np.ndarray,
    spectral_axis: int,
    method: str,
    percentile: float,
    min_value: float | None,
) -> np.ndarray:
    """Estimate per-band dark-object haze vector from an in-memory array."""
    moved = np.moveaxis(arr, spectral_axis, 0)
    moved_valid = np.moveaxis(valid, spectral_axis, 0)
    n_bands = moved.shape[0]
    haze = np.zeros(n_bands, dtype=np.float64)
    for b in range(n_bands):
        band_vals = moved[b][moved_valid[b]]
        if min_value is not None:
            band_vals = band_vals[band_vals > min_value]
        if band_vals.size == 0:
            haze[b] = 0.0
        elif method == "min":
            haze[b] = float(np.min(band_vals))
        else:
            haze[b] = float(np.percentile(band_vals, percentile))
    return haze


def _sample_mask(win: Any, width: int, stride: int) -> np.ndarray:
    """Select about one pixel in *stride*, independently of the window layout.

    The scene-wide pixel index goes through the SplitMix64 finalizer. Taking it
    modulo *stride* instead would read only a few columns for some widths.

    Args:
        win: Rasterio window to build the mask for.
        width: Full scene width in pixels.
        stride: Average number of pixels per sample.

    Returns:
        Boolean mask with the shape of *win*.
    """
    rows = np.arange(win.row_off, win.row_off + win.height, dtype=np.uint64)
    cols = np.arange(win.col_off, win.col_off + win.width, dtype=np.uint64)
    x = rows[:, None] * np.uint64(width) + cols[None, :]
    x = (x ^ (x >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    x = (x ^ (x >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    x ^= x >> np.uint64(31)
    return x <= np.uint64((2**64 - 1) // stride)


def _estimate_haze_from_geotiff(
    src: Any,
    nodata: numbers.Real | None,
    window_size: int | None,
    method: str,
    percentile: float,
    min_value: float | None,
) -> np.ndarray:
    """Pass 1: accumulate whole-scene per-band dark-object haze across windows."""
    n_bands = src.count
    if method == "min":
        mins = np.full(n_bands, np.inf, dtype=np.float64)
        for win in _iter_windows(src.height, src.width, window_size):
            raw_win = src.read(window=win, masked=True)
            arr_win, valid_win = _valid_pixel_mask(raw_win, nodata)
            for b in range(n_bands):
                vals = arr_win[b][valid_win[b]]
                if min_value is not None:
                    vals = vals[vals > min_value]
                if vals.size > 0:
                    wmin = float(np.min(vals))
                    mins[b] = min(mins[b], wmin)
        return np.where(np.isfinite(mins), mins, 0.0)

    total_elements = n_bands * src.height * src.width
    stride = max(1, math.ceil(total_elements / _MAX_EXACT_DOS_SAMPLES))
    chunks: list[list[np.ndarray]] = [[] for _ in range(n_bands)]
    fallback_mins = np.full(n_bands, np.inf, dtype=np.float64)
    for win in _iter_windows(src.height, src.width, window_size):
        raw_win = src.read(window=win, masked=True)
        arr_win, valid_win = _valid_pixel_mask(raw_win, nodata)
        if stride > 1:
            sample_mask = _sample_mask(win, src.width, stride)
        else:
            sample_mask = None
        for b in range(n_bands):
            all_vals = arr_win[b][valid_win[b]]
            if min_value is not None:
                all_vals = all_vals[all_vals > min_value]
            if all_vals.size > 0:
                fallback_mins[b] = min(fallback_mins[b], float(np.min(all_vals)))
            band_valid = (
                valid_win[b] & sample_mask if sample_mask is not None else valid_win[b]
            )
            vals = arr_win[b][band_valid]
            if min_value is not None:
                vals = vals[vals > min_value]
            if vals.size > 0:
                chunks[b].append(np.array(vals, copy=True))

    haze = np.zeros(n_bands, dtype=np.float64)
    for b in range(n_bands):
        if chunks[b]:
            pooled = np.concatenate(chunks[b])
            haze[b] = float(np.percentile(pooled, percentile))
        elif np.isfinite(fallback_mins[b]):
            haze[b] = float(fallback_mins[b])
    return haze


def _subtract_haze_block(
    raw: np.ndarray,
    haze: np.ndarray,
    spectral_axis: int,
    nodata: numbers.Real | None,
    clip_min: float | None,
    fill_value: float,
) -> np.ndarray:
    """Subtract per-band haze vector from valid pixels and optionally clip."""
    arr, valid = _valid_pixel_mask(raw, nodata)
    shape = [1] * arr.ndim
    shape[spectral_axis] = haze.size
    haze_bc = haze.reshape(shape)
    out = np.full(arr.shape, fill_value, dtype=np.float64)
    out_vals = arr - haze_bc
    if clip_min is not None:
        out_vals = np.maximum(out_vals, clip_min)
    out[valid] = out_vals[valid]
    return out


def dark_object_subtraction(
    data: _PathLike | np.ndarray,
    output_path: _PathLike | None = None,
    *,
    method: str = "percentile",
    percentile: float = 1.0,
    min_value: float | None = 0.0,
    haze_values: Sequence[float] | None = None,
    nodata: float | None = None,
    clip_min: float | None = 0.0,
    window_size: int | None = _DEFAULT_WINDOW_SIZE,
    return_haze: bool = False,
    axis: int | None = None,
) -> str | np.ndarray | tuple[str | np.ndarray, np.ndarray]:
    """Apply dark object subtraction (additive haze correction) per band.

    Subtracts the dark-object value itself, in the units of the input. Unlike
    the DOS1 reflectance model, it does not assume that dark objects reflect 1%
    and does not convert radiance to reflectance.

    For GeoTIFF inputs with ``haze_values=None``, uses two-pass processing:
    Pass 1 estimates scene-wide per-band dark-object haze across all windows
    (using exact pooling up to 50M elements, or a deterministic sample of about
    that many above the threshold, which holds roughly 400 MB); Pass 2 subtracts the fixed haze vector
    per window so tiled outputs have zero seams.

    Args:
        data: 1D, 2D, or 3D NumPy array, or path to a multi-band GeoTIFF.
        output_path: Destination GeoTIFF path when ``data`` is a file path.
        method: Dark-object estimator when ``haze_values`` is ``None``. One of
            ``"min"`` or ``"percentile"``. Defaults to ``"percentile"``.
        percentile: Percentile in ``[0, 100]`` used when
            ``method="percentile"``. Defaults to ``1.0``.
        min_value: Optional strict lower bound (``value > min_value``) applied
            when searching for dark pixels to exclude zero-padded borders.
            Defaults to ``0.0``; pass ``None`` to disable filtering.
        haze_values: Optional explicit per-band additive haze values to
            subtract instead of estimating them from the scene.
        nodata: Optional NoData sentinel for arrays or untagged GeoTIFFs.
            Ignored, with a warning, when a file has its own finite NoData tag.
        clip_min: Optional lower clip applied to corrected valid values.
            Defaults to ``0.0``; pass ``None`` to keep negative values.
        window_size: Tile size in pixels for GeoTIFF I/O. Defaults to 256,
            since memory grows with the band count. Pass ``None`` for a
            single full-scene pass.
        return_haze: If ``True``, return ``(result, haze_array)``.
        axis: Spectral axis for array inputs. Defaults to ``0`` (1D), ``1``
            (2D), or ``0`` (3D ``(C, H, W)``).

    Returns:
        Corrected GeoTIFF path string (when ``output_path`` is set) or NumPy
        array, or a ``(result, haze_array)`` tuple when ``return_haze=True``.
    """
    method_key = method.lower()
    if method_key not in DOS_METHODS:
        raise ValueError(
            f"Unsupported DOS method {method!r}. Choose from: {', '.join(DOS_METHODS)}."
        )
    if (
        isinstance(percentile, bool)
        or not isinstance(percentile, numbers.Real)
        or not math.isfinite(float(percentile))
        or float(percentile) < 0.0
        or float(percentile) > 100.0
    ):
        raise ValueError(
            f"percentile must be finite and in [0, 100], got {percentile!r}."
        )
    pct_f = float(percentile)

    if min_value is not None:
        if (
            isinstance(min_value, bool)
            or not isinstance(min_value, numbers.Real)
            or not math.isfinite(float(min_value))
        ):
            raise ValueError(
                f"min_value must be a finite real number or None, got {min_value!r}."
            )
        min_val_f: float | None = float(min_value)
    else:
        min_val_f = None

    if clip_min is not None:
        if (
            isinstance(clip_min, bool)
            or not isinstance(clip_min, numbers.Real)
            or not math.isfinite(float(clip_min))
        ):
            raise ValueError(
                f"clip_min must be a finite real number or None, got {clip_min!r}."
            )
        clip_min_f: float | None = float(clip_min)
    else:
        clip_min_f = None

    nd = _validate_nodata(nodata)
    win_sz = _validate_window_size(window_size)

    if not _is_path_like(data):
        if output_path is not None:
            raise ValueError(
                "output_path is only supported when data is a raster file path."
            )
        arr_raw = np.asanyarray(data)
        ax = _resolve_spectral_axis(arr_raw.ndim, axis)
        n_bands = arr_raw.shape[ax]
        arr, valid = _valid_pixel_mask(arr_raw, nd)
        haze = (
            _validate_haze_values(haze_values, n_bands)
            if haze_values is not None
            else _estimate_haze_from_array(arr, valid, ax, method_key, pct_f, min_val_f)
        )
        corrected = _subtract_haze_block(
            arr_raw,
            haze=haze,
            spectral_axis=ax,
            nodata=nd,
            clip_min=clip_min_f,
            fill_value=float("nan"),
        )
        return (corrected, haze) if return_haze else corrected

    _check_rasterio_available()
    with rasterio.open(data) as src:
        n_bands = src.count
        eff_nd = _resolve_file_nodata(src, nd)
        out_nd = float("nan")
        haze = (
            _validate_haze_values(haze_values, n_bands)
            if haze_values is not None
            else _estimate_haze_from_geotiff(
                src, eff_nd, win_sz, method_key, pct_f, min_val_f
            )
        )

        if output_path is None:
            raw = src.read(masked=True)
            corrected = _subtract_haze_block(
                raw,
                haze=haze,
                spectral_axis=0,
                nodata=eff_nd,
                clip_min=clip_min_f,
                fill_value=out_nd,
            ).astype(np.float32)
            return (corrected, haze) if return_haze else corrected

        out_str = _write_float32_geotiff(
            src,
            output_path,
            win_sz,
            lambda block: _subtract_haze_block(
                block,
                haze=haze,
                spectral_axis=0,
                nodata=eff_nd,
                clip_min=clip_min_f,
                fill_value=out_nd,
            ),
        )
        return (out_str, haze) if return_haze else out_str
