"""Unified multi-sensor raster normalization statistics and transforms.

Provides streaming out-of-core computation of per-band normalization statistics
(exact parallel Welford mean/std and robust percentile bounds) across GeoTIFF
rasters, atomic JSON persistence (``normalization.json``), and layout-aware
normalization transforms for ``(C, H, W)``, ``(H, W, C)``, and ``(H, W)`` arrays.
"""

from __future__ import annotations

import json
import logging
import os
import tempfile
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

logger = logging.getLogger(__name__)

__all__ = [
    "NORMALIZATION_STATS_FILENAME",
    "compute_raster_normalization_stats",
    "save_normalization_stats",
    "load_normalization_stats",
    "apply_normalization",
    "resolve_normalization_stats",
]

NORMALIZATION_STATS_FILENAME = "normalization.json"
_RASTER_EXTENSIONS = (".tif", ".tiff")


def _resolve_raster_paths(
    raster_paths: Union[str, os.PathLike, Sequence[Union[str, os.PathLike]]],
) -> List[str]:
    """Expand a single path, directory, or sequence of raster paths."""
    if isinstance(raster_paths, (str, os.PathLike)):
        path_str = os.fspath(raster_paths)
        if os.path.isdir(path_str):
            paths = sorted(
                os.path.join(path_str, fname)
                for fname in os.listdir(path_str)
                if fname.lower().endswith(_RASTER_EXTENSIONS)
                and os.path.isfile(os.path.join(path_str, fname))
            )
        elif os.path.isfile(path_str):
            paths = [path_str]
        else:
            raise FileNotFoundError(f"Raster path not found: {path_str}")
    else:
        paths = [os.fspath(p) for p in raster_paths]
        for p in paths:
            if not os.path.isfile(p):
                raise FileNotFoundError(f"Raster file not found: {p}")

    if not paths:
        raise ValueError("No raster files found to compute normalization statistics.")
    return paths


def _band_nodata_value(
    src: Any, band_index_1based: int, explicit_nodata: Optional[float]
) -> Optional[float]:
    """Return the effective nodata value for a 1-based band index."""
    if explicit_nodata is not None:
        return explicit_nodata
    nodatavals = getattr(src, "nodatavals", None)
    idx0 = band_index_1based - 1
    if nodatavals is not None and 0 <= idx0 < len(nodatavals):
        val = nodatavals[idx0]
        if val is not None:
            return val
    return getattr(src, "nodata", None)


def _is_nan_scalar(val: Any) -> bool:
    """Return True if ``val`` is a NaN scalar (including NumPy float scalars)."""
    try:
        return bool(np.isnan(val))
    except (TypeError, ValueError):
        return False


def _valid_band_values(band_arr: np.ndarray, nodata_val: Optional[float]) -> np.ndarray:
    """Flatten a 2D band array and filter out non-finite and nodata values."""
    flat = band_arr.reshape(-1)
    if np.issubdtype(flat.dtype, np.floating):
        mask = np.isfinite(flat)
    else:
        mask = np.ones(flat.shape, dtype=bool)

    if nodata_val is not None and not _is_nan_scalar(nodata_val):
        mask &= flat != nodata_val

    return flat[mask].astype(np.float64, copy=False)


def _merge_welford(
    count_a: int,
    mean_a: float,
    m2_a: float,
    values_b: np.ndarray,
) -> Tuple[int, float, float]:
    """Merge a batch of float64 samples into running Welford accumulators.

    Uses Chan's parallel variance formula in float64 so the streaming result
    matches full-array ``np.mean`` / ``np.std`` to floating-point precision.
    """
    n_b = int(values_b.size)
    if n_b == 0:
        return count_a, mean_a, m2_a
    mean_b = float(np.mean(values_b))
    diff_b = values_b - mean_b
    m2_b = float(np.dot(diff_b, diff_b))
    if count_a == 0:
        return n_b, mean_b, m2_b
    new_count = count_a + n_b
    delta = mean_b - mean_a
    new_mean = mean_a + delta * (n_b / new_count)
    new_m2 = m2_a + m2_b + (delta * delta) * (count_a * n_b / new_count)
    return new_count, new_mean, new_m2


def compute_raster_normalization_stats(
    raster_paths: Union[str, os.PathLike, Sequence[Union[str, os.PathLike]]],
    method: str = "welford",
    percentiles: Tuple[float, float] = (2.0, 98.0),
    bands: Optional[Sequence[int]] = None,
    nodata: Optional[float] = None,
    max_samples_per_raster: int = 100000,
) -> Dict[str, Any]:
    """Compute per-band normalization statistics across multi-band GeoTIFFs.

    Streams rasters in row strips so large scenes do not need to fit in RAM.
    NaN, Inf, and raster/explicit ``nodata`` pixels are excluded from every
    statistic.

    Args:
        raster_paths: A single raster path, a directory containing GeoTIFFs, or
            a sequence of raster file paths.
        method: Statistic method to compute. One of ``"welford"`` (exact
            streaming mean and standard deviation), ``"percentile"`` (robust
            lower/upper percentiles), or ``"both"``. Defaults to ``"welford"``.
        percentiles: Tuple ``(low, high)`` of percentiles in ``[0, 100]`` used
            when ``method`` is ``"percentile"`` or ``"both"``.
            Defaults to ``(2.0, 98.0)``.
        bands: Optional 1-based band indices to include. If None, uses all
            bands from the first raster.
        nodata: Optional explicit nodata value overriding ``src.nodata`` on all
            input rasters.
        max_samples_per_raster: Maximum valid pixel samples retained per raster
            per band for percentile estimation. Defaults to 100000.

    Returns:
        Dictionary containing JSON-serializable normalization statistics:
        ``method``, ``num_bands``, ``bands``, ``min``, ``max``, ``count``, plus
        ``mean`` / ``std`` (for ``"welford"`` or ``"both"``) and ``percentiles``
        / ``p_low`` / ``p_high`` (for ``"percentile"`` or ``"both"``).

    Raises:
        FileNotFoundError: If any input raster path does not exist.
        ValueError: If ``method``, ``percentiles``, ``bands``, or pixel counts
            are invalid.
    """
    import rasterio
    from rasterio.windows import Window

    method_norm = str(method).lower()
    if method_norm not in ("welford", "percentile", "both"):
        raise ValueError(
            f"Unsupported normalization method: {method!r}. "
            "Use 'welford', 'percentile', or 'both'."
        )

    if len(percentiles) != 2:
        raise ValueError("percentiles must be a 2-tuple of (low, high).")
    p_low_q, p_high_q = float(percentiles[0]), float(percentiles[1])
    if not (0.0 <= p_low_q < p_high_q <= 100.0):
        raise ValueError(
            f"percentiles must satisfy 0 <= low < high <= 100, got {percentiles}."
        )
    if max_samples_per_raster <= 0:
        raise ValueError(
            f"max_samples_per_raster must be > 0, got {max_samples_per_raster}."
        )

    paths = _resolve_raster_paths(raster_paths)

    with rasterio.open(paths[0]) as first_src:
        if bands is None:
            resolved_bands = list(range(1, first_src.count + 1))
        else:
            resolved_bands = [int(b) for b in bands]
            if not resolved_bands or any(
                b < 1 or b > first_src.count for b in resolved_bands
            ):
                raise ValueError(
                    f"bands={resolved_bands} out of range for raster with "
                    f"{first_src.count} bands."
                )

    num_bands = len(resolved_bands)
    counts = [0] * num_bands
    means = [0.0] * num_bands
    m2s = [0.0] * num_bands
    mins = [float("inf")] * num_bands
    maxs = [float("-inf")] * num_bands

    need_percentiles = method_norm in ("percentile", "both")
    percentile_samples: List[List[Tuple[np.ndarray, int]]] = [
        [] for _ in range(num_bands)
    ]

    strip_height = 512
    observed_nodatas: List[Optional[float]] = []

    for raster_idx, rpath in enumerate(paths):
        with rasterio.open(rpath) as src:
            if max(resolved_bands) > src.count:
                raise ValueError(
                    f"Raster {rpath!r} has {src.count} bands, cannot read "
                    f"bands {resolved_bands}."
                )

            band_nodatas = [
                _band_nodata_value(src, b_idx, nodata) for b_idx in resolved_bands
            ]
            for nd_val in band_nodatas:
                if nd_val is None or _is_nan_scalar(nd_val):
                    observed_nodatas.append(None)
                else:
                    observed_nodatas.append(float(nd_val))
            # Per-band bounded reservoir buffers prevent holding strip views in RAM
            # and eliminate periodic column-locking bias on wide rasters.
            reservoirs: List[Optional[np.ndarray]] = [None] * num_bands
            seen_in_raster = [0] * num_bands
            band_rngs = (
                [np.random.default_rng((0, raster_idx, i)) for i in range(num_bands)]
                if need_percentiles
                else []
            )

            for row_off in range(0, src.height, strip_height):
                win_h = min(strip_height, src.height - row_off)
                window = Window(0, row_off, src.width, win_h)
                strip_data = src.read(resolved_bands, window=window)

                for i in range(num_bands):
                    vals = _valid_band_values(strip_data[i], band_nodatas[i])
                    if vals.size == 0:
                        continue

                    counts[i], means[i], m2s[i] = _merge_welford(
                        counts[i], means[i], m2s[i], vals
                    )
                    v_min = float(np.min(vals))
                    v_max = float(np.max(vals))
                    if v_min < mins[i]:
                        mins[i] = v_min
                    if v_max > maxs[i]:
                        maxs[i] = v_max

                    if need_percentiles:
                        k = max_samples_per_raster
                        if reservoirs[i] is None:
                            reservoirs[i] = np.empty(k, dtype=np.float64)
                        res_buf = reservoirs[i]
                        assert res_buf is not None
                        seen = seen_in_raster[i]
                        n_vals = int(vals.size)

                        if seen < k:
                            take = min(n_vals, k - seen)
                            res_buf[seen : seen + take] = vals[:take]
                            seen += take
                            rem = vals[take:]
                        else:
                            rem = vals

                        if rem.size > 0:
                            # Exact vectorized Algorithm R reservoir sampling
                            chunk_size = 262144
                            rng = band_rngs[i]
                            for c_off in range(0, int(rem.size), chunk_size):
                                chunk = rem[c_off : c_off + chunk_size]
                                c_len = int(chunk.size)
                                high = np.arange(
                                    seen + 1, seen + c_len + 1, dtype=np.int64
                                )
                                slots = rng.integers(0, high)
                                accept = slots < k
                                if np.any(accept):
                                    res_buf[slots[accept]] = chunk[accept]
                                seen += c_len

                        seen_in_raster[i] = seen

            if need_percentiles:
                for i in range(num_bands):
                    n_kept = min(seen_in_raster[i], max_samples_per_raster)
                    if n_kept > 0 and reservoirs[i] is not None:
                        percentile_samples[i].append(
                            (reservoirs[i][:n_kept].copy(), seen_in_raster[i])
                        )

    for i in range(num_bands):
        if counts[i] == 0:
            raise ValueError(
                f"Band {resolved_bands[i]} has no valid (non-nodata, finite) pixels "
                "across the provided rasters."
            )

    stats: Dict[str, Any] = {
        "method": method_norm,
        "num_bands": num_bands,
        "bands": resolved_bands,
        "count": counts,
        "min": mins,
        "max": maxs,
    }
    if nodata is not None and not _is_nan_scalar(nodata):
        stats["nodata"] = float(nodata)
    elif observed_nodatas and all(v is not None for v in observed_nodatas):
        unique_nd = set(observed_nodatas)
        if len(unique_nd) == 1:
            common_nd = next(iter(unique_nd))
            assert common_nd is not None
            stats["nodata"] = float(common_nd)

    if method_norm in ("welford", "both"):
        stds = [float(np.sqrt(max(m2s[i] / counts[i], 0.0))) for i in range(num_bands)]
        stats["mean"] = means
        stats["std"] = stds

    if need_percentiles:
        p_low_list: List[float] = []
        p_high_list: List[float] = []
        for i in range(num_bands):
            entries = percentile_samples[i]
            if len(entries) == 1:
                lo, hi = np.percentile(entries[0][0], [p_low_q, p_high_q])
            else:
                # Weight each raster's reservoir samples by valid-pixel count so
                # small tiles do not outweigh large scenes in pooled percentiles.
                all_vals = np.concatenate([arr for arr, _ in entries])
                all_weights = np.concatenate(
                    [
                        np.full(
                            arr.size, float(n_valid) / float(arr.size), dtype=np.float64
                        )
                        for arr, n_valid in entries
                    ]
                )
                if np.all(all_weights == all_weights[0]):
                    lo, hi = np.percentile(all_vals, [p_low_q, p_high_q])
                else:
                    order = np.argsort(all_vals)
                    v_sorted = all_vals[order]
                    w_sorted = all_weights[order]
                    cum_w = np.cumsum(w_sorted)
                    cdf = (cum_w - 0.5 * w_sorted) / cum_w[-1]
                    lo, hi = np.interp(
                        [p_low_q / 100.0, p_high_q / 100.0], cdf, v_sorted
                    )
            p_low_list.append(float(lo))
            p_high_list.append(float(hi))
        stats["percentiles"] = [p_low_q, p_high_q]
        stats["p_low"] = p_low_list
        stats["p_high"] = p_high_list

    return stats


def save_normalization_stats(
    stats: Dict[str, Any], path: Union[str, os.PathLike]
) -> str:
    """Save normalization statistics atomically to a JSON file.

    Args:
        stats: Normalization statistics dictionary produced by
            :func:`compute_raster_normalization_stats`.
        path: Output file path (for example ``"output/normalization.json"``).

    Returns:
        Absolute path to the saved JSON file.
    """

    def _json_default(obj: Any) -> Any:
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, np.generic):
            return obj.item()
        raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")

    out_path = os.path.abspath(os.fspath(path))
    parent = os.path.dirname(out_path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    tmp_path: Optional[str] = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=parent or ".",
            prefix=f".{os.path.basename(out_path)}.",
            suffix=".tmp",
            delete=False,
        ) as fh:
            tmp_path = fh.name
            json.dump(stats, fh, indent=2, default=_json_default)
        os.replace(tmp_path, out_path)
        tmp_path = None
    finally:
        if tmp_path is not None and os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass
    return out_path


def load_normalization_stats(path: Union[str, os.PathLike]) -> Dict[str, Any]:
    """Load normalization statistics from a JSON file.

    Args:
        path: Path to a JSON file written by :func:`save_normalization_stats`
            or compatible ``normalization.json`` sidecar.

    Returns:
        Parsed normalization statistics dictionary.

    Raises:
        FileNotFoundError: If ``path`` does not exist.
        ValueError: If the JSON content is not a valid normalization dict.
    """
    in_path = os.fspath(path)
    if not os.path.isfile(in_path):
        raise FileNotFoundError(f"Normalization stats file not found: {in_path}")
    with open(in_path, "r", encoding="utf-8") as fh:
        data = json.load(fh)
    if not isinstance(data, dict):
        raise ValueError(
            f"Expected JSON object in {in_path}, got {type(data).__name__}."
        )
    has_zscore = ("mean" in data and "std" in data) or (
        "means" in data and "stds" in data
    )
    has_percentile = "p_low" in data and "p_high" in data
    has_minmax = ("mins" in data and "maxs" in data) or (
        "min" in data and "max" in data
    )
    if not (has_zscore or has_percentile or has_minmax):
        raise ValueError(
            f"Normalization stats file {in_path} does not contain recognizable "
            "mean/std, p_low/p_high, or min/max keys."
        )
    return data


def resolve_normalization_stats(
    normalization_stats: Optional[Union[Dict[str, Any], str, os.PathLike]],
) -> Optional[Dict[str, Any]]:
    """Resolve a stats dict or JSON file path into a stats dict (or None)."""
    if normalization_stats is None:
        return None
    if isinstance(normalization_stats, (str, os.PathLike)):
        return load_normalization_stats(normalization_stats)
    if isinstance(normalization_stats, dict):
        return normalization_stats
    raise TypeError(
        "normalization_stats must be a dict, file path, or None, "
        f"got {type(normalization_stats).__name__}."
    )


def apply_normalization(
    array: np.ndarray,
    stats: Union[Dict[str, Any], str, os.PathLike],
    clip: Union[bool, Tuple[float, float]] = True,
    channel_first: Optional[bool] = None,
    eps: float = 1e-6,
) -> np.ndarray:
    """Apply multi-band normalization statistics to an image array.

    Supports ``(C, H, W)``, ``(H, W, C)``, and single-band ``(H, W)`` arrays
    of any integer or floating dtype. Always returns a ``float32`` array with
    the same shape and layout as the input.

    For z-score / Welford statistics (``mean`` and ``std``), computes
    ``(x - mean) / std`` with zero-variance channels guarded by ``eps``.
    Boolean ``clip=True`` applies ``[0.0, 1.0]`` clipping for percentile and
    min-max scaling; passing a ``(low, high)`` tuple clips any method to that
    range.

    Args:
        array: Input numpy array of shape ``(C, H, W)``, ``(H, W, C)``, or
            ``(H, W)``.
        stats: Normalization statistics dict or path to a JSON stats file.
        clip: If True, clip percentile/min-max normalized values to ``[0, 1]``.
            If a 2-tuple ``(low, high)``, clip any normalized output to that
            range. If False, do not clip. Defaults to True.
        channel_first: Optional explicit layout flag. When True, treats 3D
            input as ``(C, H, W)``; when False, treats 3D input as
            ``(H, W, C)``. When None, infers layout from channel count.
        eps: Minimum denominator below which scaling falls back to 1.0 to avoid
            division by zero. Defaults to 1e-6.

    Returns:
        Normalized ``np.float32`` array matching the input shape.

    Raises:
        ValueError: If array dimensionality or channel count is incompatible
            with ``stats``.
    """
    resolved = resolve_normalization_stats(stats)
    assert resolved is not None

    method = str(resolved.get("method", resolved.get("mode", ""))).lower()

    has_minmax_keys = ("mins" in resolved and "maxs" in resolved) or (
        "min" in resolved and "max" in resolved
    )
    use_percentile = method == "percentile" or (
        method == "" and "p_low" in resolved and "p_high" in resolved
    )
    use_minmax = method == "minmax" or (
        method == ""
        and has_minmax_keys
        and "mean" not in resolved
        and "means" not in resolved
    )

    if use_percentile:
        low_vec = np.asarray(resolved["p_low"], dtype=np.float64)
        high_vec = np.asarray(resolved["p_high"], dtype=np.float64)
        mode_kind = "range"
    elif use_minmax:
        low_raw = resolved["mins"] if "mins" in resolved else resolved.get("min")
        high_raw = resolved["maxs"] if "maxs" in resolved else resolved.get("max")
        if low_raw is None or high_raw is None:
            raise ValueError(
                "Min-max normalization stats must provide 'min'/'max' or 'mins'/'maxs'."
            )
        low_vec = np.asarray(low_raw, dtype=np.float64)
        high_vec = np.asarray(high_raw, dtype=np.float64)
        mode_kind = "range"
    else:
        mean_raw = resolved.get("mean", resolved.get("means"))
        std_raw = resolved.get("std", resolved.get("stds"))
        if mean_raw is None or std_raw is None:
            if "p_low" in resolved and "p_high" in resolved:
                low_vec = np.asarray(resolved["p_low"], dtype=np.float64)
                high_vec = np.asarray(resolved["p_high"], dtype=np.float64)
                mode_kind = "range"
            else:
                raise ValueError(
                    "Normalization stats must provide mean/std, p_low/p_high, "
                    "or min/max."
                )
        else:
            low_vec = np.asarray(mean_raw, dtype=np.float64)
            high_vec = np.asarray(std_raw, dtype=np.float64)
            mode_kind = "zscore"

    num_channels = int(low_vec.shape[0])
    raw_arr = np.asarray(array)

    # Track non-finite and configured nodata pixels before normalization so they
    # receive a consistent 0.0 fill afterwards instead of a band-dependent value.
    if np.issubdtype(raw_arr.dtype, np.floating):
        invalid_mask = ~np.isfinite(raw_arr)
    else:
        invalid_mask = np.zeros(raw_arr.shape, dtype=bool)

    stats_nodata = resolved.get("nodata")
    if stats_nodata is not None and not _is_nan_scalar(stats_nodata):
        invalid_mask |= raw_arr == stats_nodata

    has_invalid = bool(np.any(invalid_mask))
    # Work in float64 to preserve precision for high-dynamic-range integer bands
    # (for example uint32 values around 1e9) before downcasting to float32.
    arr = raw_arr.astype(np.float64, copy=has_invalid)
    if has_invalid:
        arr[invalid_mask] = 0.0

    if arr.ndim == 2:
        if num_channels != 1:
            raise ValueError(
                f"2D array cannot be normalized with {num_channels}-band stats."
            )
        offset = low_vec[0]
        scale = high_vec[0]
    elif arr.ndim == 3:
        if channel_first is None:
            if arr.shape[0] == num_channels and arr.shape[-1] != num_channels:
                is_chw = True
            elif arr.shape[-1] == num_channels and arr.shape[0] != num_channels:
                is_chw = False
            elif arr.shape[0] == num_channels:
                is_chw = True
            else:
                raise ValueError(
                    f"Array shape {arr.shape} does not match stats channel count "
                    f"({num_channels})."
                )
        else:
            is_chw = bool(channel_first)
            actual_c = arr.shape[0] if is_chw else arr.shape[-1]
            if actual_c != num_channels:
                raise ValueError(
                    f"Array has {actual_c} channels (channel_first={is_chw}) "
                    f"but stats have {num_channels} channels."
                )

        if is_chw:
            offset = low_vec.reshape(num_channels, 1, 1)
            scale = high_vec.reshape(num_channels, 1, 1)
        else:
            offset = low_vec.reshape(1, 1, num_channels)
            scale = high_vec.reshape(1, 1, num_channels)
    else:
        raise ValueError(
            f"apply_normalization expects a 2D or 3D array, got shape {arr.shape}."
        )

    if mode_kind == "zscore":
        denom = np.where(np.abs(scale) < eps, 1.0, scale)
        out = (arr - offset) / denom
        if isinstance(clip, (tuple, list)) and len(clip) == 2:
            out = np.clip(out, float(clip[0]), float(clip[1]))
    else:
        span = scale - offset
        denom = np.where(np.abs(span) < eps, 1.0, span)
        out = (arr - offset) / denom
        if isinstance(clip, (tuple, list)) and len(clip) == 2:
            out = np.clip(out, float(clip[0]), float(clip[1]))
        elif clip is True:
            out = np.clip(out, 0.0, 1.0)

    if has_invalid:
        out = np.where(invalid_mask, 0.0, out)

    return out.astype(np.float32, copy=False)
