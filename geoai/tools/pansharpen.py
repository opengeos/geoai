"""Lightweight pansharpening and spectral-fidelity evaluation utilities.

Provides NumPy/SciPy/Rasterio implementations of classical multispectral (MS) +
panchromatic (PAN) image fusion methods without heavy deep-learning or external
CLI dependencies:

- ``brovey``: normalized weighted Brovey transform.
- ``ihs``: linear Intensity-Hue-Saturation transform (requires exactly 3 bands).
- ``pca``: Principal Component Analysis (PC1) substitution.
- ``gram_schmidt``: Gram-Schmidt (GS1) spectral sharpening.

For GeoTIFF inputs, MS bands are resampled onto the PAN grid using exact
geotransforms via :func:`rasterio.warp.reproject` (never integer zoom factors,
since sensors such as Landsat 8/9 have half-pixel corner offsets between the
15 m PAN and 30 m MS grids). Statistics for PCA, Gram-Schmidt, and histogram
matching are accumulated across the whole scene in a first pass and applied
consistently per window in a second pass so large rasters produce no seams.

.. warning::
   The Landsat 8/9 OLI panchromatic band (Band 8, ~0.50-0.68 um) covers mainly
   green and red wavelengths, with very little blue and **no NIR**. Sharpening
   NIR with visible PAN injects visible-band texture into NIR and can bias
   spectral indices such as **NDVI** or **NDWI** computed from the output.
   Note also that Landsat Collection 2 Level-2 products omit Band 8; use
   Level-1 (L1TP) products for pansharpening.

Also provides :func:`evaluate_pansharpening` for Wald's protocol evaluation
(SAM, ERGAS, RMSE, PSNR, CC, UIQI/Q, and SSIM).
"""

from __future__ import annotations

from contextlib import contextmanager
import logging
import math
import os
import tempfile
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple, Union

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
    "PANSHARPEN_METHODS",
    "RESAMPLING_METHODS",
    "SENSOR_WEIGHTS",
    "pansharpen_image",
    "evaluate_pansharpening",
]

PANSHARPEN_METHODS = ("brovey", "ihs", "pca", "gram_schmidt")
RESAMPLING_METHODS = ("nearest", "bilinear", "cubic", "lanczos", "average")

# Band-weight presets matching spectral overlap with the PAN band.
# Landsat 8/9 OLI Band 8 (~0.50-0.68 um): mostly red & green, very little blue, no NIR.
SENSOR_WEIGHTS: Dict[str, Tuple[float, ...]] = {
    "landsat8_rgb": (0.45, 0.45, 0.10),
    "landsat9_rgb": (0.45, 0.45, 0.10),
    "landsat8_bgr": (0.10, 0.45, 0.45),
    "landsat9_bgr": (0.10, 0.45, 0.45),
    "landsat8_rgbn": (0.45, 0.45, 0.10, 0.0),
    "landsat9_rgbn": (0.45, 0.45, 0.10, 0.0),
    "landsat8_bgrn": (0.10, 0.45, 0.45, 0.0),
    "landsat9_bgrn": (0.10, 0.45, 0.45, 0.0),
}

_EPS = 1e-12
_DEFAULT_WINDOW_SIZE = 1024
_PathLike = Union[str, os.PathLike]


def _check_rasterio_available() -> None:
    """Raise an informative ImportError when rasterio is not installed."""
    if not RASTERIO_AVAILABLE:
        raise ImportError(
            "rasterio is required for file-based pansharpening operations. "
            "Install it with: pip install rasterio"
        )


def _is_path_like(value: Any) -> bool:
    """Return True if *value* is a string or os.PathLike."""
    return isinstance(value, (str, os.PathLike))


def _nodata_mask(arr: np.ndarray, nodata: float) -> np.ndarray:
    """Return boolean mask where *arr* equals *nodata* (NaN-safe)."""
    if isinstance(nodata, (float, np.floating)) and math.isnan(float(nodata)):
        return np.isnan(arr)
    return arr == nodata


def _resolve_resampling(name: str):
    """Map resampling name string to ``rasterio.enums.Resampling``."""
    from rasterio.enums import Resampling

    key = name.lower()
    mapping = {
        "nearest": Resampling.nearest,
        "bilinear": Resampling.bilinear,
        "cubic": Resampling.cubic,
        "lanczos": Resampling.lanczos,
        "average": Resampling.average,
    }
    if key not in mapping:
        raise ValueError(
            f"Unsupported resampling method '{name}'. "
            f"Choose from: {', '.join(RESAMPLING_METHODS)}."
        )
    return mapping[key]


def _normalize_weights(
    weights: Optional[Union[str, Sequence[float]]], num_bands: int
) -> np.ndarray:
    """Return non-negative weights of length *num_bands* summing to 1."""
    if weights is None:
        return np.full(num_bands, 1.0 / num_bands, dtype=np.float64)
    if isinstance(weights, str):
        key = weights.lower()
        if key == "uniform":
            return np.full(num_bands, 1.0 / num_bands, dtype=np.float64)
        if key not in SENSOR_WEIGHTS:
            available = ", ".join(["uniform", *sorted(SENSOR_WEIGHTS.keys())])
            raise ValueError(
                f"Unknown weight preset '{weights}'. Choose from: {available}, "
                "or pass a sequence of band weights."
            )
        w = np.asarray(SENSOR_WEIGHTS[key], dtype=np.float64)
        if w.shape[0] != num_bands:
            raise ValueError(
                f"Weight preset '{weights}' expects {w.shape[0]} bands, "
                f"but {num_bands} bands were selected."
            )
    else:
        w = np.asarray(weights, dtype=np.float64)
        if w.ndim != 1 or w.shape[0] != num_bands:
            raise ValueError(
                f"weights must be a 1D sequence of length {num_bands}, "
                f"got shape {w.shape}."
            )
    if not np.all(np.isfinite(w)) or np.any(w < 0.0):
        raise ValueError("weights must contain finite, non-negative numbers.")
    total = float(w.sum())
    if total <= 0.0:
        raise ValueError("weights must have a strictly positive sum.")
    return w / total


def _validate_ihs_band_count(method_key: str, num_bands: int) -> None:
    """Ensure ``ihs`` is only called with exactly three selected bands."""
    if method_key == "ihs" and num_bands != 3:
        raise ValueError(
            f"IHS pansharpening requires exactly 3 bands, got {num_bands}. "
            "Use the 'bands' argument (e.g., bands=[1, 2, 3]) to select three "
            "multispectral bands."
        )


def _iter_windows(height: int, width: int, window_size: Optional[int]) -> Iterator[Any]:
    """Yield rasterio ``Window`` tiles covering ``(height, width)``."""
    from rasterio.windows import Window

    if window_size is not None:
        if isinstance(window_size, bool) or window_size < 1:
            raise ValueError(
                f"window_size must be a positive integer, got {window_size}."
            )
    if window_size is None or (height <= window_size and width <= window_size):
        yield Window(0, 0, width, height)
        return
    step = int(window_size)
    for row in range(0, height, step):
        h = min(step, height - row)
        for col in range(0, width, step):
            w = min(step, width - col)
            yield Window(col, row, w, h)


class _SceneStatsAccumulator:
    """Numerically stable parallel accumulator for whole-scene MS/PAN statistics.

    Uses Chan's parallel formula so two-pass windowed processing yields the exact
    same means, variances, cross-covariances, PCA eigenvectors, and Gram-Schmidt
    gains as processing the full scene in memory.
    """

    def __init__(self, num_bands: int) -> None:
        self.c = num_bands
        self.n = 0
        self.ms_mean = np.zeros(num_bands, dtype=np.float64)
        self.ms_m2 = np.zeros((num_bands, num_bands), dtype=np.float64)
        self.pan_mean = 0.0
        self.pan_m2 = 0.0
        self.ms_pan_m2 = np.zeros(num_bands, dtype=np.float64)
        self.int_mean = 0.0
        self.int_m2 = 0.0
        self.ms_int_m2 = np.zeros(num_bands, dtype=np.float64)

    def update(
        self,
        ms: np.ndarray,
        pan: np.ndarray,
        valid: np.ndarray,
        weights: np.ndarray,
    ) -> None:
        """Fold jointly valid pixels from one window into whole-scene statistics."""
        fv = valid.ravel()
        m = int(np.sum(fv))
        if m == 0:
            return

        x = ms.reshape(self.c, -1)[:, fv].T  # (m, C)
        p = pan.ravel()[fv]  # (m,)
        intensity = x @ weights  # (m,)

        mean_x = np.mean(x, axis=0)
        dx = x - mean_x
        m2_x = dx.T @ dx

        mean_p = float(np.mean(p))
        dp = p - mean_p
        m2_p = float(np.dot(dp, dp))
        m2_xp = dx.T @ dp

        mean_i = float(np.mean(intensity))
        di = intensity - mean_i
        m2_i = float(np.dot(di, di))
        m2_xi = dx.T @ di

        if self.n == 0:
            self.n = m
            self.ms_mean = mean_x
            self.ms_m2 = m2_x
            self.pan_mean = mean_p
            self.pan_m2 = m2_p
            self.ms_pan_m2 = m2_xp
            self.int_mean = mean_i
            self.int_m2 = m2_i
            self.ms_int_m2 = m2_xi
            return

        total = self.n + m
        scale = (self.n * m) / float(total)

        delta_x = mean_x - self.ms_mean
        delta_p = mean_p - self.pan_mean
        delta_i = mean_i - self.int_mean

        self.ms_mean += delta_x * (m / float(total))
        self.ms_m2 += m2_x + np.outer(delta_x, delta_x) * scale

        self.pan_mean += delta_p * (m / float(total))
        self.pan_m2 += m2_p + delta_p * delta_p * scale
        self.ms_pan_m2 += m2_xp + delta_x * delta_p * scale

        self.int_mean += delta_i * (m / float(total))
        self.int_m2 += m2_i + delta_i * delta_i * scale
        self.ms_int_m2 += m2_xi + delta_x * delta_i * scale

        self.n = total

    def finalize(self, method_key: str, match_histogram: bool) -> Dict[str, Any]:
        """Compute frozen whole-scene parameters used identically for every window."""
        params: Dict[str, Any] = {
            "n": self.n,
            "pan_mean": self.pan_mean,
            "pan_std": math.sqrt(max(self.pan_m2 / self.n, 0.0)) if self.n else 0.0,
            "int_mean": self.int_mean,
            "int_std": math.sqrt(max(self.int_m2 / self.n, 0.0)) if self.n else 0.0,
            "ms_mean": self.ms_mean.copy(),
            "match_histogram": match_histogram,
        }
        if method_key == "gram_schmidt":
            int_var = (self.int_m2 / self.n) if self.n else 0.0
            if int_var > _EPS:
                params["gs_gains"] = (self.ms_int_m2 / self.n) / int_var
            else:
                params["gs_gains"] = np.zeros(self.c, dtype=np.float64)
        elif method_key == "pca":
            if self.n >= 2 and self.c >= 2:
                cov = self.ms_m2 / float(self.n - 1)
                eigvals, eigvecs = np.linalg.eigh(cov)
                order = np.argsort(eigvals)[::-1]
                eigvecs = eigvecs[:, order]
                if float(np.sum(eigvecs[:, 0])) < 0.0:
                    eigvecs[:, 0] = -eigvecs[:, 0]
                v1 = eigvecs[:, 0]
                pc1_var = max(float(v1 @ (self.ms_m2 / self.n) @ v1), 0.0)
                pc1_std = math.sqrt(pc1_var)
                cov_pan_pc1 = float(v1 @ (self.ms_pan_m2 / self.n))
                sign = -1.0 if cov_pan_pc1 < 0.0 else 1.0
                params["eigvecs"] = eigvecs
                params["pc1_std"] = pc1_std
                params["pan_pc1_sign"] = sign
            else:
                params["eigvecs"] = np.eye(self.c, dtype=np.float64)
                params["pc1_std"] = 0.0
                params["pan_pc1_sign"] = 1.0
        return params


def _apply_method_window(
    ms: np.ndarray,
    pan: np.ndarray,
    valid: np.ndarray,
    method_key: str,
    weights: np.ndarray,
    params: Dict[str, Any],
) -> np.ndarray:
    """Apply pansharpening to one window using frozen whole-scene *params*."""
    c = ms.shape[0]
    out = np.full_like(ms, np.nan, dtype=np.float64)
    if not np.any(valid):
        return out

    match_histogram = bool(params["match_histogram"])
    pan_mean = float(params["pan_mean"])
    pan_std = float(params["pan_std"])

    if method_key in ("brovey", "ihs", "gram_schmidt"):
        intensity = np.tensordot(weights, np.where(valid, ms, 0.0), axes=(0, 0))
        if match_histogram:
            int_mean = float(params["int_mean"])
            int_std = float(params["int_std"])
            if pan_std > _EPS:
                pan_adj = (pan - pan_mean) * (int_std / pan_std) + int_mean
            else:
                pan_adj = np.full_like(pan, int_mean, dtype=np.float64)
        else:
            pan_adj = pan

        if method_key == "brovey":
            has_intensity = valid & (np.abs(intensity) > _EPS)
            safe_denom = np.where(has_intensity, intensity, 1.0)
            ratio = np.where(has_intensity, pan_adj / safe_denom, 1.0)
            for b in range(c):
                # Preserve original MS pixel where simulated intensity is ~0
                # instead of silently injecting zeros into valid pixels.
                out[b] = np.where(valid, ms[b] * ratio, np.nan)
        elif method_key == "ihs":
            delta = pan_adj - intensity
            for b in range(c):
                out[b] = np.where(valid, ms[b] + delta, np.nan)
        else:  # gram_schmidt (GS1)
            delta = pan_adj - intensity
            gains = params["gs_gains"]
            for b in range(c):
                out[b] = np.where(valid, ms[b] + gains[b] * delta, np.nan)
        return out

    # PCA (PC1 substitution)
    if params["n"] < 2 and c > 1:
        # Cannot fit multi-band PCA covariance with <2 samples; preserve MS spectrum.
        for b in range(c):
            out[b] = np.where(valid, ms[b], np.nan)
        return out
    if c == 1:
        if match_histogram:
            if pan_std > _EPS:
                ms_std = float(params["int_std"])
                pan_adj = (pan - pan_mean) * (ms_std / pan_std) + float(
                    params["ms_mean"][0]
                )
            else:
                pan_adj = np.full_like(
                    pan, float(params["ms_mean"][0]), dtype=np.float64
                )
        else:
            pan_adj = pan
        out[0] = np.where(valid, pan_adj, np.nan)
        return out

    fv = valid.ravel()
    x = ms.reshape(c, -1)[:, fv].T  # (m, C)
    means = params["ms_mean"]
    eigvecs = params["eigvecs"]
    pcs = (x - means) @ eigvecs  # (m, C)

    pan_v = pan.ravel()[fv]
    sign = float(params["pan_pc1_sign"])
    if match_histogram:
        pc1_std = float(params["pc1_std"])
        if pan_std > _EPS and pc1_std > _EPS:
            pan_matched = sign * (pan_v - pan_mean) * (pc1_std / pan_std)
        else:
            pan_matched = np.zeros_like(pan_v)
    else:
        # PCs are mean-centred with arbitrary PC1 sign; centre and align raw
        # PAN so reconstruction avoids both offset and inverted contrast.
        pan_matched = sign * (pan_v - pan_mean)

    pcs[:, 0] = pan_matched
    reconstructed = pcs @ eigvecs.T + means
    for b in range(c):
        band_out = out[b].ravel()
        band_out[fv] = reconstructed[:, b]
    return out


def _read_ms_aligned_to_window(
    ms_src,
    band_ids: List[int],
    ms_nodata: Optional[float],
    win,
    pan_src_transform,
    pan_crs,
    resample_enum,
) -> Tuple[np.ndarray, np.ndarray]:
    """Read and warp MS bands strictly onto a PAN ``Window`` via geotransforms.

    Reads a padded source window around the target extent so cubic/bilinear/
    lanczos kernels do not introduce artificial border seams across windows.
    """
    from rasterio.enums import Resampling
    from rasterio.windows import Window, transform as win_transform

    dst_h = int(win.height)
    dst_w = int(win.width)
    dst_transform = win_transform(win, pan_src_transform)

    # Map all four target window corners through inverse MS transform so rotated
    # or transposed MS grids (including a=0, e=0) never divide by diagonals.
    corners = [
        dst_transform * (0, 0),
        dst_transform * (dst_w, 0),
        dst_transform * (0, dst_h),
        dst_transform * (dst_w, dst_h),
    ]
    inv_ms = ~ms_src.transform
    src_pts = [inv_ms * pt for pt in corners]
    src_cols = [pt[0] for pt in src_pts]
    src_rows = [pt[1] for pt in src_pts]

    # Read a halo of 4 MS pixels so interpolation kernels match full-scene output
    halo = 4
    col_off = max(0, int(math.floor(min(src_cols))) - halo)
    row_off = max(0, int(math.floor(min(src_rows))) - halo)
    col_end = min(ms_src.width, int(math.ceil(max(src_cols))) + halo)
    row_end = min(ms_src.height, int(math.ceil(max(src_rows))) + halo)

    num_bands = len(band_ids)
    ms_out = np.full((num_bands, dst_h, dst_w), np.nan, dtype=np.float64)
    ms_valid = np.zeros((num_bands, dst_h, dst_w), dtype=bool)
    if col_end <= col_off or row_end <= row_off:
        return ms_out, ms_valid

    src_win = Window(col_off, row_off, col_end - col_off, row_end - row_off)
    src_win_tr = win_transform(src_win, ms_src.transform)

    from rasterio.warp import reproject

    for idx, b in enumerate(band_ids):
        raw_band = ms_src.read(b, window=src_win).astype(np.float64)
        raw_valid = (ms_src.read_masks(b, window=src_win) > 0) & np.isfinite(raw_band)
        if ms_nodata is not None:
            raw_valid &= ~_nodata_mask(raw_band, ms_nodata)

        reproject(
            source=np.where(raw_valid, raw_band, np.nan),
            destination=ms_out[idx],
            src_transform=src_win_tr,
            src_crs=ms_src.crs,
            dst_transform=dst_transform,
            dst_crs=pan_crs,
            src_nodata=np.nan,
            dst_nodata=np.nan,
            resampling=resample_enum,
        )
        # Warp strict validity with nearest so NoData pixels do not bleed silently
        dst_valid_u8 = np.zeros((dst_h, dst_w), dtype=np.uint8)
        reproject(
            source=raw_valid.astype(np.uint8),
            destination=dst_valid_u8,
            src_transform=src_win_tr,
            src_crs=ms_src.crs,
            dst_transform=dst_transform,
            dst_crs=pan_crs,
            resampling=Resampling.nearest,
        )
        ms_valid[idx] = (dst_valid_u8 > 0) & np.isfinite(ms_out[idx])

    return ms_out, ms_valid


def _finalize_dtype(
    data: np.ndarray,
    valid: np.ndarray,
    target_dtype: str,
    nodata_value: Optional[float],
    clip_range: Optional[Tuple[float, float]],
) -> Tuple[np.ndarray, Optional[float]]:
    """Apply optional clipping, dtype conversion, and NoData fill."""
    out = data.copy()
    if clip_range is not None:
        lo, hi = float(clip_range[0]), float(clip_range[1])
        if lo > hi:
            raise ValueError(
                f"Invalid clip_range ({lo}, {hi}): minimum must be <= maximum."
            )
        out = np.where(np.isfinite(out), np.clip(out, lo, hi), np.nan)

    np_dtype = np.dtype(target_dtype)
    if np.issubdtype(np_dtype, np.integer):
        info = np.iinfo(np_dtype)
        nodata_is_finite_num = nodata_value is not None and math.isfinite(
            float(nodata_value)
        )
        fill = int(nodata_value) if nodata_is_finite_num else int(info.min)
        if not (info.min <= fill <= info.max):
            fill = int(info.min)
        result = np.full(out.shape, fill, dtype=np_dtype)
        good = valid & np.isfinite(out)
        if np.any(good):
            vals = np.rint(out[good])
            if np_dtype in (np.dtype(np.int64), np.dtype(np.uint64)):
                # float64(iinfo.max) rounds up to 2**63 / 2**64; saturate explicitly.
                upper_excl = (
                    float(2**63) if np_dtype == np.dtype(np.int64) else float(2**64)
                )
                lo_mask = vals <= float(info.min)
                hi_mask = vals >= upper_excl
                mid_mask = ~(lo_mask | hi_mask)
                out_good = np.empty(vals.shape, dtype=np_dtype)
                out_good[lo_mask] = info.min
                out_good[hi_mask] = info.max
                if np.any(mid_mask):
                    out_good[mid_mask] = vals[mid_mask].astype(np_dtype)
            else:
                out_good = np.clip(vals, info.min, info.max).astype(np_dtype)
            result[good] = out_good
        return result, float(fill)

    if nodata_value is None or (
        isinstance(nodata_value, (float, np.floating))
        and math.isnan(float(nodata_value))
    ):
        filled = np.where(valid & np.isfinite(out), out, np.nan)
        return filled.astype(np_dtype), float("nan")

    filled = np.where(valid & np.isfinite(out), out, float(nodata_value))
    return filled.astype(np_dtype), float(nodata_value)


def _resolve_target_dtype(inferred_dtype: str, output_dtype: Optional[str]) -> str:
    """Resolve output dtype preserving integer MS dtype by default."""
    if output_dtype is not None:
        return str(np.dtype(output_dtype))
    if np.issubdtype(np.dtype(inferred_dtype), np.integer):
        return inferred_dtype
    return "float32"


def _resample_array_ms_to_pan(
    ms: np.ndarray,
    pan_shape: Tuple[int, int],
    valid_ms: np.ndarray,
    resampling: str = "cubic",
) -> Tuple[np.ndarray, np.ndarray]:
    """Resize a 3D MS array ``(C, H_ms, W_ms)`` to ``(C, H_pan, W_pan)``."""
    from scipy.ndimage import zoom

    c, h_ms, w_ms = ms.shape
    h_pan, w_pan = pan_shape
    if (h_ms, w_ms) == (h_pan, w_pan):
        return ms.copy(), valid_ms.copy()

    order_map = {
        "nearest": 0,
        "bilinear": 1,
        "cubic": 3,
    }
    key = resampling.lower()
    if key not in order_map:
        if key in RESAMPLING_METHODS:
            raise ValueError(
                f"Resampling method '{resampling}' is only supported for GeoTIFF "
                "file inputs. For NumPy arrays, use one of: nearest, bilinear, cubic."
            )
        raise ValueError(
            f"Unsupported resampling method '{resampling}'. "
            f"Choose from: {', '.join(RESAMPLING_METHODS)}."
        )
    order = order_map[key]
    zoom_y = h_pan / float(h_ms)
    zoom_x = w_pan / float(w_ms)

    out = np.full((c, h_pan, w_pan), np.nan, dtype=np.float64)
    # Use grid_mode=True, mode="nearest" to align pixel areas (not just corner
    # centres), matching the geotransform resampling convention on file inputs.
    zoom_kw = {"grid_mode": True, "mode": "nearest"}
    out_valid = (
        zoom(valid_ms.astype(np.float64), (1.0, zoom_y, zoom_x), order=0, **zoom_kw)
        > 0.5
    )

    for i in range(c):
        band = ms[i]
        v = valid_ms[i]
        if not np.any(v):
            out_valid[i] = False
            continue
        if order == 0 or bool(np.all(v)):
            safe = np.where(v, band, 0.0)
            resized = zoom(safe, (zoom_y, zoom_x), order=order, **zoom_kw)[
                :h_pan, :w_pan
            ]
            out[i, : resized.shape[0], : resized.shape[1]] = resized
        else:
            # Exclude invalid/NoData samples via normalized weights so distant
            # valid pixels cannot contaminate neighbours across missing holes.
            vf = v.astype(np.float64)
            safe = np.where(v, band, 0.0)
            num1 = zoom(safe, (zoom_y, zoom_x), order=1, **zoom_kw)[:h_pan, :w_pan]
            den1 = zoom(vf, (zoom_y, zoom_x), order=1, **zoom_kw)[:h_pan, :w_pan]
            norm_lin = np.full(num1.shape, np.nan, dtype=np.float64)
            pos = den1 > 0.0
            norm_lin[pos] = num1[pos] / den1[pos]
            if order == 1:
                out[i, : norm_lin.shape[0], : norm_lin.shape[1]] = norm_lin
            else:
                # Fill holes with nearest valid sample before the recursive cubic
                # B-spline prefilter so zero placeholders cannot ring outward,
                # while keeping normalized bilinear fallback near holes.
                from scipy.ndimage import binary_dilation, distance_transform_edt

                nearest_idx = distance_transform_edt(
                    ~v, return_distances=False, return_indices=True
                )
                cub = zoom(
                    safe[tuple(nearest_idx)], (zoom_y, zoom_x), order=order, **zoom_kw
                )[:h_pan, :w_pan]

                near_hole = (
                    zoom(
                        binary_dilation(~v, iterations=2).astype(np.float64),
                        (zoom_y, zoom_x),
                        order=0,
                        **zoom_kw,
                    )[:h_pan, :w_pan]
                    > 0.5
                )
                merged = np.where(near_hole, norm_lin, cub)
                out[i, : merged.shape[0], : merged.shape[1]] = merged
        out_valid[i] &= np.isfinite(out[i])

    return out, out_valid


@contextmanager
def _staged_geotiff_path(output_path: _PathLike):
    """Reserve a temp GeoTIFF path beside *output_path* for atomic publish."""
    out_str = os.fspath(output_path)
    real_parent, pinned_out = pin_destination_path(out_str)
    validate_destination_path(pinned_out)
    os.makedirs(real_parent, exist_ok=True)
    stage_dir = tempfile.mkdtemp(dir=real_parent, prefix=".geoai_stage_")
    tmp_path: Optional[str] = None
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


def pansharpen_image(
    ms: Union[_PathLike, np.ndarray],
    pan: Union[_PathLike, np.ndarray],
    output_path: Optional[_PathLike] = None,
    *,
    method: str = "gram_schmidt",
    bands: Optional[Sequence[int]] = None,
    pan_band: int = 1,
    weights: Optional[Union[str, Sequence[float]]] = None,
    resampling: str = "cubic",
    match_histogram: bool = True,
    window_size: Optional[int] = _DEFAULT_WINDOW_SIZE,
    nodata: Optional[float] = None,
    output_nodata: Optional[float] = None,
    output_dtype: Optional[str] = None,
    clip_range: Optional[Tuple[float, float]] = None,
) -> Union[str, np.ndarray]:
    """Fuse a multispectral image with a higher-resolution panchromatic image.

    Supports both GeoTIFF file paths (with CRS verification, geotransform-based
    MS-to-PAN resampling, two-pass windowed processing with whole-scene
    statistics, and atomic GeoTIFF writing) and in-memory NumPy arrays.

    .. warning::
       The Landsat 8/9 OLI panchromatic band (Band 8, ~0.50-0.68 um) covers
       mainly green and red, with very little blue and **no NIR**. Use the
       Landsat presets (e.g., ``weights="landsat8_rgbn"``) or custom weights
       accordingly, and avoid computing quantitative **NDVI** or **NDWI** from
       pansharpened NIR without validating spectral bias.

    Args:
        ms: Path to a multispectral GeoTIFF, or a 3D NumPy array ``(C, H, W)``
            (2D ``(H, W)`` is accepted as a single-band image).
        pan: Path to a panchromatic GeoTIFF, or a 2D NumPy array ``(H, W)``
            (or ``(1, H, W)``).
        output_path: Destination GeoTIFF path when reading from file paths.
            When ``None`` with array inputs, returns the fused NumPy array.
        method: Fusion method. One of ``"brovey"``, ``"ihs"``, ``"pca"``, or
            ``"gram_schmidt"``. Defaults to ``"gram_schmidt"``.
        bands: Optional 1-based MS band indices to read and fuse (file inputs
            only; ignored for NumPy arrays). Required to select exactly 3 bands
            when ``method="ihs"`` and the MS raster has more than 3 bands.
        pan_band: 1-based band index of the PAN raster (file inputs only;
            ignored for NumPy arrays). Defaults to 1.
        weights: Optional band weights for ``brovey``, ``ihs``, and
            ``gram_schmidt`` simulated PAN computation. Accepts ``None`` /
            ``"uniform"``, a preset key from :data:`SENSOR_WEIGHTS` (e.g.,
            ``"landsat8_rgb"``, ``"landsat8_rgbn"``, ``"landsat9_bgrn"``), or
            a non-negative sequence matching the number of selected bands.
        resampling: Resampling method for aligning MS to PAN (``"cubic"``
            default, ``"bilinear"``, ``"nearest"``, ``"lanczos"``,
            ``"average"``). ``"lanczos"`` and ``"average"`` are supported for
            GeoTIFF file inputs only; NumPy arrays accept ``"nearest"``,
            ``"bilinear"``, and ``"cubic"``.
        match_histogram: If True (default), gain/offset-match PAN statistics to
            the whole-scene MS intensity / PC1 / simulated PAN over valid pixels.
        window_size: Tile size (in PAN pixels) for two-pass windowed GeoTIFF
            processing (file inputs only; ignored for NumPy arrays). Pass
            ``None`` to process the entire raster in one pass. Defaults to
            ``1024``. Note that two-pass processing reads and warps each window
            twice (once for whole-scene statistics, once to write output) so
            large scenes remain seamless.
        nodata: Optional fallback NoData value for NumPy array inputs or
            untagged GeoTIFF rasters (where ``src.nodata`` is ``None``). Masked
            NumPy samples are excluded even when no sentinel is supplied. Note
            that for in-memory integer arrays, invalid pixels are filled with a
            sentinel without returning a separate mask (GeoTIFF outputs use an
            internal GDAL mask when ``output_nodata`` is unset).
        output_nodata: Optional NoData value written to the output raster.
        output_dtype: Optional output dtype (e.g., ``"float32"``, ``"uint16"``).
            Preserves integer MS dtype and uses ``"float32"`` for floats.
        clip_range: Optional ``(min, max)`` tuple to clip valid output values.

    Returns:
        Output GeoTIFF path string when ``output_path`` is provided, otherwise
        a 3D NumPy array of shape ``(C, H_pan, W_pan)``.
    """
    method_key = method.lower()
    if method_key not in PANSHARPEN_METHODS:
        raise ValueError(
            f"Unsupported pansharpening method '{method}'. "
            f"Choose from: {', '.join(PANSHARPEN_METHODS)}."
        )
    if clip_range is not None:
        lo, hi = float(clip_range[0]), float(clip_range[1])
        if not (math.isfinite(lo) and math.isfinite(hi)) or lo > hi:
            raise ValueError(
                f"Invalid clip_range ({clip_range[0]}, {clip_range[1]}): "
                "values must be finite with minimum <= maximum."
            )

    ms_is_path = _is_path_like(ms)
    pan_is_path = _is_path_like(pan)
    if ms_is_path != pan_is_path:
        raise TypeError("Both 'ms' and 'pan' must be file paths or both NumPy arrays.")

    if not ms_is_path:
        if output_path is not None:
            raise ValueError(
                "output_path is only supported when 'ms' and 'pan' are raster paths."
            )
        ms_raw = np.ma.asarray(ms)
        pan_raw = np.ma.asarray(pan)
        if ms_raw.ndim == 2:
            ms_raw = ms_raw[np.newaxis, :, :]
        elif ms_raw.ndim != 3:
            raise ValueError(
                f"Expected 'ms' array with 2 or 3 dimensions, got shape {ms_raw.shape}."
            )
        if pan_raw.ndim == 3:
            if pan_raw.shape[0] != 1:
                raise ValueError(
                    f"Expected single-band 'pan' array, got shape {pan_raw.shape}."
                )
            pan_raw = pan_raw[0]
        elif pan_raw.ndim != 2:
            raise ValueError(
                f"Expected 'pan' array with 2 dimensions, got shape {pan_raw.shape}."
            )

        num_bands = ms_raw.shape[0]
        _validate_ihs_band_count(method_key, num_bands)
        w = _normalize_weights(weights, num_bands)

        ms_f = ms_raw.astype(np.float64, copy=False).filled(np.nan)
        pan_arr = pan_raw.astype(np.float64, copy=False).filled(np.nan)
        valid_ms = np.isfinite(ms_f)
        valid_pan = np.isfinite(pan_arr)
        if nodata is not None:
            valid_ms &= ~_nodata_mask(ms_f, nodata)
            valid_pan &= ~_nodata_mask(pan_arr, nodata)

        ms_up, valid_ms_up = _resample_array_ms_to_pan(
            ms_f, pan_arr.shape, valid_ms, resampling=resampling
        )
        valid = valid_pan & np.all(valid_ms_up, axis=0)

        acc = _SceneStatsAccumulator(num_bands)
        acc.update(ms_up, pan_arr, valid, w)
        params = acc.finalize(method_key, match_histogram)
        fused = _apply_method_window(ms_up, pan_arr, valid, method_key, w, params)

        target_dtype = _resolve_target_dtype(str(ms_raw.dtype), output_dtype)
        is_float_target = np.issubdtype(np.dtype(target_dtype), np.floating)
        effective_nodata = (
            float("nan")
            if (output_nodata is None and is_float_target)
            else (nodata if output_nodata is None else output_nodata)
        )
        final_arr, _ = _finalize_dtype(
            fused, valid, target_dtype, effective_nodata, clip_range
        )
        return final_arr

    # File-based two-pass windowed GeoTIFF processing with exact geotransforms
    _check_rasterio_available()
    ms_str = os.fspath(ms)
    pan_str = os.fspath(pan)
    if not os.path.exists(ms_str):
        raise FileNotFoundError(f"Multispectral raster does not exist: {ms_str}")
    if not os.path.exists(pan_str):
        raise FileNotFoundError(f"Panchromatic raster does not exist: {pan_str}")

    resample_enum = _resolve_resampling(resampling)

    with rasterio.open(pan_str) as pan_src, rasterio.open(ms_str) as ms_src:
        if pan_band < 1 or pan_band > pan_src.count:
            raise ValueError(
                f"pan_band {pan_band} out of range [1, {pan_src.count}] "
                f"for '{pan_str}'."
            )
        band_ids = list(range(1, ms_src.count + 1)) if bands is None else list(bands)
        if not band_ids:
            raise ValueError("At least one multispectral band index is required.")
        for b in band_ids:
            if b < 1 or b > ms_src.count:
                raise ValueError(
                    f"Band index {b} out of range [1, {ms_src.count}] for '{ms_str}'."
                )

        num_bands = len(band_ids)
        _validate_ihs_band_count(method_key, num_bands)
        w = _normalize_weights(weights, num_bands)

        if (ms_src.crs is None) != (pan_src.crs is None):
            raise ValueError(
                f"CRS mismatch: MS CRS is {ms_src.crs}, PAN CRS is {pan_src.crs}."
            )
        if (
            ms_src.crs is not None
            and pan_src.crs is not None
            and ms_src.crs != pan_src.crs
        ):
            raise ValueError(
                f"CRS mismatch between MS ({ms_src.crs}) and PAN ({pan_src.crs}). "
                "Reproject one raster to match the other before pansharpening."
            )

        mb, pb = ms_src.bounds, pan_src.bounds
        # South-up rasters report bottom > top (and mirrored ones left > right),
        # so compare sorted intervals rather than the named edges.
        if (
            max(mb.left, mb.right) <= min(pb.left, pb.right)
            or min(mb.left, mb.right) >= max(pb.left, pb.right)
            or max(mb.bottom, mb.top) <= min(pb.bottom, pb.top)
            or min(mb.bottom, mb.top) >= max(pb.bottom, pb.top)
        ):
            raise ValueError(f"MS extent {mb} does not overlap PAN extent {pb}.")

        pan_h, pan_w = pan_src.height, pan_src.width
        pan_nodata = pan_src.nodata if pan_src.nodata is not None else nodata
        ms_nodata = ms_src.nodata if ms_src.nodata is not None else nodata
        if (
            nodata is not None
            and pan_src.nodata is not None
            and ms_src.nodata is not None
        ):
            logger.warning(
                "Both MS and PAN rasters already define NoData tags (%s, %s); "
                "ignoring fallback nodata=%s.",
                ms_src.nodata,
                pan_src.nodata,
                nodata,
            )
        selected_dtype = str(np.result_type(*(ms_src.dtypes[b - 1] for b in band_ids)))
        target_dtype = _resolve_target_dtype(selected_dtype, output_dtype)
        is_int_target = np.issubdtype(np.dtype(target_dtype), np.integer)
        inferred_nodata = ms_nodata if output_nodata is None else output_nodata
        # Use NaN consistently for all floating-point outputs (both in-memory
        # and GeoTIFF) when output_nodata is unset so invalid pixels are always
        # identifiable and valid values equal to the source NoData are preserved.
        effective_nodata = (
            float("nan")
            if (output_nodata is None and not is_int_target)
            else inferred_nodata
        )
        windows = list(_iter_windows(pan_h, pan_w, window_size))

        def _read_window(win):
            pan_win = pan_src.read(pan_band, window=win).astype(np.float64)
            pan_valid = (pan_src.read_masks(pan_band, window=win) > 0) & np.isfinite(
                pan_win
            )
            if pan_nodata is not None:
                pan_valid &= ~_nodata_mask(pan_win, pan_nodata)

            ms_win, ms_valid = _read_ms_aligned_to_window(
                ms_src,
                band_ids,
                ms_nodata,
                win,
                pan_src.transform,
                pan_src.crs,
                resample_enum,
            )
            return pan_win, ms_win, pan_valid & np.all(ms_valid, axis=0)

        # Pass 1: accumulate exact whole-scene statistics across all windows
        acc = _SceneStatsAccumulator(num_bands)
        for win in windows:
            pan_win, ms_win, valid = _read_window(win)
            acc.update(ms_win, pan_win, valid, w)

        params = acc.finalize(method_key, match_histogram)

        # Pass 2: apply frozen whole-scene parameters per window
        if output_path is None:
            result = np.empty((num_bands, pan_h, pan_w), dtype=target_dtype)
            for win in windows:
                pan_win, ms_win, valid = _read_window(win)
                fused = _apply_method_window(
                    ms_win, pan_win, valid, method_key, w, params
                )
                final_win, _ = _finalize_dtype(
                    fused, valid, target_dtype, effective_nodata, clip_range
                )
                r0, r1 = int(win.row_off), int(win.row_off + win.height)
                c0, c1 = int(win.col_off), int(win.col_off + win.width)
                result[:, r0:r1, c0:c1] = final_win
            return result

        # For integer outputs without an explicit finite output_nodata, store
        # validity in an internal GDAL mask band so valid pixels reaching the
        # inherited sentinel value are never masked out.
        use_internal_mask = is_int_target and (
            output_nodata is None or not math.isfinite(float(output_nodata))
        )
        file_nodata_input = effective_nodata
        if use_internal_mask:
            final_nodata: Optional[float] = None
        else:
            _, final_nodata = _finalize_dtype(
                np.zeros((num_bands, 1, 1), dtype=np.float64),
                np.ones((1, 1), dtype=bool),
                target_dtype,
                file_nodata_input,
                clip_range,
            )
        out_profile = {
            "driver": "GTiff",
            "height": pan_h,
            "width": pan_w,
            "count": num_bands,
            "dtype": target_dtype,
            "crs": pan_src.crs,
            "transform": pan_src.transform,
            "compress": "lzw",
            # Large float outputs can pass the 4 GB classic TIFF limit.
            "BIGTIFF": "IF_SAFER",
            "nodata": final_nodata,
        }
        with _staged_geotiff_path(output_path) as (out_str, pinned_out, tmp_path):
            env_ctx = (
                rasterio.Env(GDAL_TIFF_INTERNAL_MASK=True)
                if use_internal_mask
                else rasterio.Env()
            )
            with env_ctx, rasterio.open(tmp_path, "w", **out_profile) as dst:
                for win in windows:
                    pan_win, ms_win, valid = _read_window(win)
                    fused = _apply_method_window(
                        ms_win, pan_win, valid, method_key, w, params
                    )
                    final_win, _ = _finalize_dtype(
                        fused, valid, target_dtype, file_nodata_input, clip_range
                    )
                    dst.write(final_win, window=win)
                    if use_internal_mask:
                        mask_win = np.where(
                            valid & np.all(np.isfinite(fused), axis=0), 255, 0
                        ).astype(np.uint8)
                        dst.write_mask(mask_win, window=win)

            with publish_locks([pinned_out]):
                validate_destination_path(pinned_out)
                preserve_existing_mode(tmp_path, pinned_out)
                os.replace(tmp_path, pinned_out)
                remove_stale_sidecars(pinned_out)
        return out_str


def _normalized_gaussian_blur(
    arr: np.ndarray, valid: np.ndarray, sigma: float
) -> np.ndarray:
    """Apply a Gaussian low-pass filter while ignoring invalid/NoData pixels."""
    from scipy.ndimage import gaussian_filter

    w = valid.astype(np.float64)
    safe = np.where(valid, arr, 0.0)
    num = gaussian_filter(safe, sigma=sigma, mode="nearest")
    den = gaussian_filter(w, sigma=sigma, mode="nearest")
    out = np.full_like(arr, np.nan, dtype=np.float64)
    good = den > _EPS
    out[good] = num[good] / den[good]
    return out


def _read_eval_raster(
    path: _PathLike, bands: Optional[Sequence[int]] = None
) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    """Read a raster path for evaluation along with per-band validity mask."""
    _check_rasterio_available()
    p = os.fspath(path)
    if not os.path.exists(p):
        raise FileNotFoundError(f"Raster file does not exist: {p}")
    with rasterio.open(p) as src:
        band_ids = list(range(1, src.count + 1)) if bands is None else list(bands)
        if not band_ids:
            raise ValueError("At least one band index must be requested.")
        for b in band_ids:
            if b < 1 or b > src.count:
                raise ValueError(
                    f"Band index {b} out of range [1, {src.count}] for '{p}'."
                )
        arr = src.read(band_ids).astype(np.float64)
        valid = np.ones(arr.shape, dtype=bool)
        for idx, b in enumerate(band_ids):
            valid[idx] = (src.read_masks(b) > 0) & np.isfinite(arr[idx])
            if src.nodata is not None:
                valid[idx] &= ~_nodata_mask(arr[idx], src.nodata)
        meta = {
            "crs": src.crs,
            "width": src.width,
            "height": src.height,
            "res": src.res,
            "transform": src.transform,
        }
    return arr, valid, meta


def _compute_uiqi(x: np.ndarray, y: np.ndarray) -> float:
    """Compute Universal Image Quality Index (Wang & Bovik, 2002)."""
    if x.size < 2:
        return float("nan")
    scale = max(float(np.max(np.abs(x))), float(np.max(np.abs(y))))
    if scale == 0.0:
        return 1.0
    xs = x / scale
    ys = y / scale
    mx = float(np.mean(xs))
    my = float(np.mean(ys))
    vx = float(np.var(xs))
    vy = float(np.var(ys))
    cxy = float(np.mean((xs - mx) * (ys - my)))
    denom = (vx + vy) * (mx * mx + my * my)
    if denom == 0.0:
        return 1.0 if np.allclose(xs, ys) else 0.0
    return float((4.0 * cxy * mx * my) / denom)


def _compute_band_ssim(
    x: np.ndarray,
    y: np.ndarray,
    valid: np.ndarray,
    data_range: float,
    sigma: float = 1.5,
) -> float:
    """Compute scale-invariant NoData-aware SSIM for a single 2D band using SciPy."""
    if not np.any(valid) or data_range <= 0.0:
        return float("nan")
    # Normalize by data_range so constants and denominators stay well-scaled at small units.
    xn = x / data_range
    yn = y / data_range
    c1 = 0.01**2
    c2 = 0.03**2

    mux = _normalized_gaussian_blur(xn, valid, sigma)
    muy = _normalized_gaussian_blur(yn, valid, sigma)
    mux2 = mux * mux
    muy2 = muy * muy
    muxy = mux * muy

    sigx2 = np.maximum(_normalized_gaussian_blur(xn * xn, valid, sigma) - mux2, 0.0)
    sigy2 = np.maximum(_normalized_gaussian_blur(yn * yn, valid, sigma) - muy2, 0.0)
    sigxy = _normalized_gaussian_blur(xn * yn, valid, sigma) - muxy

    num = (2.0 * muxy + c1) * (2.0 * sigxy + c2)
    den = (mux2 + muy2 + c1) * (sigx2 + sigy2 + c2)
    ssim_map = np.where(valid & np.isfinite(den) & (den > 0.0), num / den, np.nan)
    vals = ssim_map[np.isfinite(ssim_map)]
    return float(np.mean(vals)) if vals.size > 0 else float("nan")


def evaluate_pansharpening(
    fused: Union[_PathLike, np.ndarray],
    reference: Union[_PathLike, np.ndarray],
    *,
    resolution_ratio: float = 4.0,
    nodata: Optional[float] = None,
    data_range: Optional[float] = None,
    bands: Optional[Sequence[int]] = None,
    compute_ssim: bool = True,
) -> Dict[str, Any]:
    """Evaluate spectral and spatial fidelity of a pansharpened image.

    For Wald's protocol reduced-resolution evaluation, degrade **both** PAN and
    MS by the resolution ratio, fuse the degraded pair, and pass the fused
    result together with the original untouched MS image as ``reference``.

    Args:
        fused: Path to fused GeoTIFF or NumPy array ``(C, H, W)`` / ``(H, W)``.
        reference: Path to reference GeoTIFF or NumPy array matching *fused*.
        resolution_ratio: Ratio of MS pixel size to PAN pixel size (used in
            ERGAS). E.g. ``2.0`` for Landsat 8/9 (30 m / 15 m), ``4.0`` for
            WorldView/Pleiades (default ``4.0``).
        nodata: Optional NoData value for NumPy array inputs. Pixels masked
            in any band of either input are also excluded.
        data_range: Dynamic range used for PSNR and SSIM. When None, inferred
            from the reference valid pixel range.
        bands: Optional 1-based band indices to compare (file inputs only).
        compute_ssim: If True (default), also compute per-band and mean SSIM.

    Returns:
        Dictionary with ``sam`` (degrees), ``ergas``, ``rmse``, ``psnr`` (dB),
        ``cc`` (Pearson correlation), ``q_index`` (UIQI), ``ssim`` (or None),
        ``valid_pixels``, and ``per_band`` metrics. ``q_index`` is computed once
        over all valid pixels of each band, not as the sliding-window mean of
        Wang & Bovik, so it is not comparable with published windowed Q values.
        ``psnr`` is the mean over bands and is ``inf`` when any band matches the
        reference exactly; check ``per_band["psnr"]`` for the other bands.
    """
    if resolution_ratio <= 0.0:
        raise ValueError(f"resolution_ratio must be positive, got {resolution_ratio}.")

    fused_is_path = _is_path_like(fused)
    ref_is_path = _is_path_like(reference)
    if fused_is_path != ref_is_path:
        raise TypeError(
            "Both 'fused' and 'reference' must be file paths or both NumPy arrays."
        )

    if fused_is_path:
        f_arr, f_valid, f_meta = _read_eval_raster(fused, bands=bands)
        r_arr, r_valid, r_meta = _read_eval_raster(reference, bands=bands)
        if f_meta["crs"] != r_meta["crs"]:
            raise ValueError(
                f"CRS mismatch between fused ({f_meta['crs']}) and "
                f"reference ({r_meta['crs']})."
            )
        if f_meta["width"] != r_meta["width"] or f_meta["height"] != r_meta["height"]:
            raise ValueError(
                f"Dimension mismatch: fused is {f_meta['width']}x{f_meta['height']}, "
                f"reference is {r_meta['width']}x{r_meta['height']}."
            )
        tol = max(
            1e-6, 1e-4 * min(abs(float(r_meta["res"][0])), abs(float(r_meta["res"][1])))
        )
        if not np.allclose(
            tuple(f_meta["transform"])[:6],
            tuple(r_meta["transform"])[:6],
            rtol=0.0,
            atol=tol,
        ):
            raise ValueError("Transform mismatch between fused and reference rasters.")
        if f_arr.shape[0] != r_arr.shape[0]:
            raise ValueError(
                f"Band count mismatch: fused has {f_arr.shape[0]}, "
                f"reference has {r_arr.shape[0]}."
            )
    else:
        f_raw = np.ma.asarray(fused, dtype=np.float64).filled(np.nan)
        r_raw = np.ma.asarray(reference, dtype=np.float64).filled(np.nan)
        if f_raw.ndim == 2:
            f_raw = f_raw[np.newaxis, :, :]
        if r_raw.ndim == 2:
            r_raw = r_raw[np.newaxis, :, :]
        if f_raw.shape != r_raw.shape:
            raise ValueError(
                f"Shape mismatch: fused {f_raw.shape} != reference {r_raw.shape}."
            )
        f_arr, r_arr = f_raw, r_raw
        f_valid = np.isfinite(f_arr)
        r_valid = np.isfinite(r_arr)
        if nodata is not None:
            f_valid &= ~_nodata_mask(f_arr, nodata)
            r_valid &= ~_nodata_mask(r_arr, nodata)

    valid = np.all(f_valid, axis=0) & np.all(r_valid, axis=0)
    n_valid = int(np.sum(valid))
    if n_valid == 0:
        raise ValueError("No jointly valid pixels found between fused and reference.")

    num_bands = f_arr.shape[0]
    if data_range is None:
        r_v_all = r_arr[:, valid]
        span = float(np.max(r_v_all) - np.min(r_v_all))
        peak = float(np.max(np.abs(r_v_all)))
        dr = span if span > 0.0 else (peak if peak > 0.0 else 1.0)
    else:
        dr = float(data_range)
        if dr <= 0.0:
            raise ValueError(f"data_range must be positive, got {dr}.")

    fv = f_arr[:, valid]
    rv = r_arr[:, valid]
    # Scale each spectrum by its max magnitude so small nonzero vectors stay accurate
    f_max = np.max(np.abs(fv), axis=0)
    r_max = np.max(np.abs(rv), axis=0)
    good_angle = (f_max > 0.0) & (r_max > 0.0)
    if np.any(good_angle):
        fu = fv[:, good_angle] / f_max[good_angle]
        ru = rv[:, good_angle] / r_max[good_angle]
        fu_norm = fu / np.linalg.norm(fu, axis=0)
        ru_norm = ru / np.linalg.norm(ru, axis=0)
        cos_ang = np.clip(np.sum(fu_norm * ru_norm, axis=0), -1.0, 1.0)
        sam_deg = float(np.mean(np.degrees(np.arccos(cos_ang))))
    else:
        sam_deg = float("nan")

    rmse_list: List[float] = []
    psnr_list: List[float] = []
    cc_list: List[float] = []
    q_list: List[float] = []
    ssim_list: List[float] = []
    ergas_terms: List[float] = []

    for b in range(num_bands):
        fb = fv[b]
        rb = rv[b]
        mse = float(np.mean((fb - rb) ** 2))
        rmse_b = math.sqrt(mse)
        rmse_list.append(rmse_b)
        psnr_list.append(
            float("inf") if mse == 0.0 else float(20.0 * math.log10(dr / rmse_b))
        )

        if float(np.std(fb)) == 0.0 or float(np.std(rb)) == 0.0:
            cc_b = 1.0 if np.allclose(fb, rb) else 0.0
        else:
            cc_b = float(np.corrcoef(fb, rb)[0, 1])
        cc_list.append(cc_b)
        q_list.append(_compute_uiqi(fb, rb))

        if compute_ssim:
            ssim_list.append(
                _compute_band_ssim(f_arr[b], r_arr[b], valid, data_range=dr)
            )

        mean_r = float(np.mean(rb))
        if mean_r != 0.0:
            ergas_terms.append(rmse_b / abs(mean_r))

    global_rmse = math.sqrt(float(np.mean((fv - rv) ** 2)))
    ergas = (
        float(
            (100.0 / float(resolution_ratio))
            * (math.hypot(*ergas_terms) / math.sqrt(len(ergas_terms)))
        )
        if len(ergas_terms) == num_bands
        else float("nan")
    )
    mean_psnr = (
        float("inf")
        if any(math.isinf(p) for p in psnr_list)
        else float(np.mean(psnr_list))
    )
    if compute_ssim:
        valid_ssim = [s for s in ssim_list if math.isfinite(s)]
        mean_ssim: Optional[float] = (
            float(np.mean(valid_ssim)) if valid_ssim else float("nan")
        )
    else:
        mean_ssim = None

    return {
        "sam": sam_deg,
        "ergas": ergas,
        "rmse": global_rmse,
        "psnr": mean_psnr,
        "cc": float(np.mean(cc_list)),
        "q_index": float(np.mean(q_list)),
        "ssim": mean_ssim,
        "valid_pixels": n_valid,
        "per_band": {
            "rmse": rmse_list,
            "psnr": psnr_list,
            "cc": cc_list,
            "q_index": q_list,
            "ssim": ssim_list if compute_ssim else None,
        },
    }
