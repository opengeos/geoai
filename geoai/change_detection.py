"""Change detection module for remote sensing imagery using torchange."""

import logging
import math
import os
import threading
import warnings
from typing import Any, Dict, List, Optional, Tuple, Union

logger = logging.getLogger(__name__)

import matplotlib.pyplot as plt
import numpy as np
import rasterio
from rasterio.enums import ColorInterp, MaskFlags
from rasterio.transform import Affine
from rasterio.windows import Window, from_bounds
from skimage.transform import resize


def _validate_matching_crs(src1, src2) -> None:
    """Ensure two open rasters share the same CRS (or are both unreferenced).

    Args:
        src1: First open rasterio dataset.
        src2: Second open rasterio dataset.

    Raises:
        ValueError: If the CRSs differ or only one raster has a CRS.
    """
    if (src1.crs is None) != (src2.crs is None):
        raise ValueError(
            f"CRS mismatch between images: image1 has {src1.crs} and "
            f"image2 has {src2.crs}. Both images must share a CRS or "
            "both must be unreferenced before running change detection."
        )
    if src1.crs is not None and src2.crs is not None and src1.crs != src2.crs:
        raise ValueError(
            f"CRS mismatch between images: image1 has {src1.crs} and "
            f"image2 has {src2.crs}. Reproject both images to a common "
            "CRS before running change detection."
        )


def _read_band_validity(src, bands: List[int], window=None) -> np.ndarray:
    """Collapse per-band masks into one 2D pixel validity mask.

    uint8 imagery is not stretched, and its NoData value (usually 0 or 255) is
    also a legitimate value in a single band (dark water, saturated roofs), so a
    uint8 pixel is invalid only when every band is masked, as in GDAL's dataset
    mask. Other dtypes are stretched, where one sentinel such as -9999 would
    distort the range, so any masked band invalidates the pixel.

    Args:
        src: Open rasterio dataset.
        bands (List[int]): 1-based band indexes to combine.
        window: Optional rasterio window to read.

    Returns:
        np.ndarray: Boolean array of shape (H, W), True where valid.
    """
    masks = src.read_masks(bands, window=window) > 0
    if all(src.dtypes[b - 1] == "uint8" for b in bands):
        return np.any(masks, axis=0)
    return np.all(masks, axis=0)


def _read_rgb_raw(src, window=None) -> Tuple[np.ndarray, Affine, Optional[np.ndarray]]:
    """Read up to 3 bands from *src* (or *window*) as HWC with a 2D pixel validity mask.

    Args:
        src: Open rasterio dataset.
        window: Optional rasterio window, or a tuple of row and column slices.

    Returns:
        Tuple of (arr_hwc, transform, valid_2d), where ``valid_2d`` is ``None``
        when every pixel is valid, or an ``(H, W)`` boolean array otherwise.
    """
    bands = list(range(1, min(3, src.count) + 1))
    if window is not None:
        if isinstance(window, tuple):
            window = Window.from_slices(*window, height=src.height, width=src.width)
        eff_win = window.crop(src.height, src.width)
        arr = src.read(bands, window=eff_win)
        actual_h, actual_w = arr.shape[1], arr.shape[2]
        transform = src.window_transform(eff_win)
        if (
            actual_w > 0
            and actual_h > 0
            and (eff_win.width != actual_w or eff_win.height != actual_h)
        ):
            sx = eff_win.width / actual_w
            sy = eff_win.height / actual_h
            transform = Affine(
                transform.a * sx,
                transform.b * sy,
                transform.c,
                transform.d * sx,
                transform.e * sy,
                transform.f,
            )
    else:
        eff_win = None
        arr = src.read(bands)
        transform = src.transform

    arr_hwc = np.transpose(arr, (1, 2, 0))
    if np.issubdtype(arr_hwc.dtype, np.complexfloating):
        arr_hwc = np.abs(arr_hwc)

    has_alpha = ColorInterp.alpha in getattr(src, "colorinterp", ())
    has_per_dataset_mask = MaskFlags.per_dataset in src.mask_flag_enums[0]
    all_valid_flags = not has_alpha and all(
        src.mask_flag_enums[b - 1] == [MaskFlags.all_valid] for b in bands
    )
    valid: Optional[np.ndarray] = None
    if not all_valid_flags:
        if has_per_dataset_mask:
            raw_mask = src.dataset_mask(window=eff_win) > 0
        elif has_alpha:
            alpha_band = src.colorinterp.index(ColorInterp.alpha) + 1
            raw_mask = src.read(alpha_band, window=eff_win) > 0
            color_bands = [b for b in bands if b != alpha_band]
            if color_bands and any(
                MaskFlags.nodata in src.mask_flag_enums[b - 1] for b in color_bands
            ):
                with warnings.catch_warnings():
                    warnings.filterwarnings(
                        "ignore", category=rasterio.errors.NodataShadowWarning
                    )
                    raw_mask &= _read_band_validity(src, color_bands, eff_win)
        else:
            raw_mask = _read_band_validity(src, bands, eff_win)
        if not raw_mask.all():
            valid = raw_mask

    if np.issubdtype(arr_hwc.dtype, np.floating):
        finite = np.all(np.isfinite(arr_hwc), axis=-1)
        if valid is not None:
            valid = valid & finite
        elif not finite.all():
            valid = finite

    return arr_hwc, transform, valid


def _normalize_to_uint8(
    arr_hwc: np.ndarray, valid_2d: Optional[np.ndarray] = None
) -> np.ndarray:
    """Normalize an HWC array to uint8, excluding invalid pixels from scaling.

    Args:
        arr_hwc (np.ndarray): Array of shape (H, W, C). uint8 is not rescaled.
        valid_2d (np.ndarray, optional): Boolean (H, W) validity mask. Defaults
            to None (every pixel valid).

    Returns:
        np.ndarray: uint8 array of the same shape with invalid pixels set to 0.
    """
    if arr_hwc.dtype == np.uint8:
        if valid_2d is not None and not valid_2d.all():
            out = arr_hwc.copy()
            out[~valid_2d] = 0
            return out
        return arr_hwc

    out = np.zeros(arr_hwc.shape, dtype=np.uint8)
    if arr_hwc.size == 0 or (valid_2d is not None and not np.any(valid_2d)):
        return out

    valid_3d = None if valid_2d is None else valid_2d[:, :, np.newaxis]
    is_float = np.issubdtype(arr_hwc.dtype, np.floating)

    if is_float:
        if valid_3d is None:
            arr_min = float(arr_hwc.min())
            arr_max = float(arr_hwc.max())
        else:
            arr_min = float(arr_hwc.min(where=valid_3d, initial=np.inf))
            arr_max = float(arr_hwc.max(where=valid_3d, initial=-np.inf))
        if arr_max > arr_min:
            val_range = arr_max - arr_min
            use_half = not math.isfinite(val_range)
            eff_min = arr_min * 0.5 if use_half else arr_min
            eff_range = (arr_max * 0.5 - eff_min) if use_half else val_range
            for r0 in range(0, arr_hwc.shape[0], 256):
                r1 = r0 + 256
                v = None if valid_3d is None else valid_3d[r0:r1]
                if v is not None and not np.any(v):
                    continue
                if v is None:
                    chunk = arr_hwc[r0:r1].astype(np.float64, copy=True)
                else:
                    chunk = np.where(v, arr_hwc[r0:r1], arr_min).astype(
                        np.float64, copy=False
                    )
                if use_half:
                    chunk *= 0.5
                chunk -= eff_min
                chunk /= eff_range
                chunk *= 255.0
                np.rint(chunk, out=chunk)
                np.clip(chunk, 0.0, 255.0, out=chunk)
                out_chunk = chunk.astype(np.uint8)
                if valid_2d is not None:
                    out_chunk[~valid_2d[r0:r1]] = 0
                out[r0:r1] = out_chunk
    else:
        info = np.iinfo(arr_hwc.dtype)
        if valid_3d is None:
            int_min = int(arr_hwc.min())
            int_max = int(arr_hwc.max())
        else:
            int_min = int(arr_hwc.min(where=valid_3d, initial=info.max))
            int_max = int(arr_hwc.max(where=valid_3d, initial=info.min))
        int_range = int_max - int_min
        if int_range > 0:
            scale = 255.0 / int_range
            is_signed = np.issubdtype(arr_hwc.dtype, np.signedinteger)
            min_fill = np.asarray(int_min, dtype=arr_hwc.dtype)
            u_min = (
                np.int64(int_min).view(np.uint64) if is_signed else np.uint64(int_min)
            )
            for r0 in range(0, arr_hwc.shape[0], 256):
                r1 = r0 + 256
                v = None if valid_3d is None else valid_3d[r0:r1]
                if v is not None and not np.any(v):
                    continue
                src_chunk = (
                    arr_hwc[r0:r1]
                    if v is None
                    else np.where(v, arr_hwc[r0:r1], min_fill)
                )
                u_chunk = (
                    src_chunk.astype(np.int64, copy=False).view(np.uint64)
                    if is_signed
                    else src_chunk.astype(np.uint64, copy=False)
                )
                with np.errstate(over="ignore"):
                    chunk = (u_chunk - u_min).astype(np.float64)
                chunk *= scale
                np.rint(chunk, out=chunk)
                np.clip(chunk, 0.0, 255.0, out=chunk)
                out_chunk = chunk.astype(np.uint8)
                if valid_2d is not None:
                    out_chunk[~valid_2d[r0:r1]] = 0
                out[r0:r1] = out_chunk
    return out


def _read_rgb_uint8(src, window=None) -> Tuple[np.ndarray, Affine]:
    """Read up to 3 bands from *src* (or *window*) as uint8 HWC, ignoring NoData/NaN.

    Args:
        src: Open rasterio dataset.
        window: Optional rasterio window, or a tuple of row and column slices.

    Returns:
        Tuple of (uint8 HWC array, affine transform).
    """
    arr_hwc, transform, valid_2d = _read_rgb_raw(src, window=window)
    return _normalize_to_uint8(arr_hwc, valid_2d), transform


def _resample_axis_coverage(arr: np.ndarray, dst_len: int, axis: int) -> np.ndarray:
    """Resample validity coverage along *axis* by exact box-average or nearest-neighbor.

    Args:
        arr (np.ndarray): 2D coverage array.
        dst_len (int): Output length along *axis*.
        axis (int): Axis to resample.

    Returns:
        np.ndarray: Coverage with ``dst_len`` samples along *axis*.
    """
    src_len = arr.shape[axis]
    if src_len == dst_len:
        return arr
    if dst_len > src_len:
        idx = np.minimum(
            ((np.arange(dst_len) + 0.5) * (src_len / dst_len)).astype(np.intp),
            src_len - 1,
        )
        return np.take(arr, idx, axis=axis)
    moved = np.moveaxis(arr, axis, 0)
    csum = np.zeros((src_len + 1, *moved.shape[1:]), dtype=np.float64)
    np.cumsum(moved, axis=0, out=csum[1:])
    scale = src_len / dst_len
    edges = np.arange(dst_len + 1, dtype=np.float64) * scale
    lo = np.minimum(np.floor(edges).astype(np.intp), src_len)
    frac = edges - lo
    hi = np.minimum(lo + 1, src_len)
    bshape = (-1,) + (1,) * (moved.ndim - 1)
    vals = csum[lo] + frac.reshape(bshape) * (csum[hi] - csum[lo])
    out = (vals[1:] - vals[:-1]) / scale
    return np.moveaxis(out, 0, axis)


def _compute_footprint_coverage(
    arr: np.ndarray, target_shape: Tuple[int, int]
) -> np.ndarray:
    """Compute exact 2D footprint coverage on *target_shape*, shrinking axes first.

    Args:
        arr (np.ndarray): 2D validity mask or coverage array.
        target_shape (Tuple[int, int]): Output (height, width).

    Returns:
        np.ndarray: Valid fraction of each output pixel, in [0, 1].
    """
    cov = arr.astype(np.float64, copy=False)
    if target_shape[1] < arr.shape[1] and target_shape[0] > arr.shape[0]:
        cov = _resample_axis_coverage(cov, target_shape[1], axis=1)
        cov = _resample_axis_coverage(cov, target_shape[0], axis=0)
    else:
        cov = _resample_axis_coverage(cov, target_shape[0], axis=0)
        cov = _resample_axis_coverage(cov, target_shape[1], axis=1)
    return cov


def _project_validity_mask(
    mask: np.ndarray, target_shape: Tuple[int, int]
) -> np.ndarray:
    """Project a 2D boolean validity mask onto *target_shape* by footprint coverage.

    Args:
        mask (np.ndarray): Boolean (H, W) validity mask.
        target_shape (Tuple[int, int]): Output (height, width).

    Returns:
        np.ndarray: Boolean mask, True where at least half the pixel is valid.
    """
    if mask.shape == target_shape:
        return mask
    return _compute_footprint_coverage(mask, target_shape) >= (0.5 - 1e-12)


def _and_masks(
    a: Optional[np.ndarray], b: Optional[np.ndarray]
) -> Optional[np.ndarray]:
    """Return the elementwise AND of two optional boolean masks.

    Args:
        a (np.ndarray, optional): First mask, or None when all valid.
        b (np.ndarray, optional): Second mask, or None when all valid.

    Returns:
        np.ndarray: Combined mask, or None when both inputs are None.
    """
    if a is None:
        return b
    if b is None:
        return a
    return a & b


def _combine_validity_masks(
    shape1: Tuple[int, int],
    shape2: Tuple[int, int],
    mask1: Optional[np.ndarray],
    mask2: Optional[np.ndarray],
) -> Tuple[
    Optional[np.ndarray],
    Optional[np.ndarray],
    Optional[np.ndarray],
    Optional[np.ndarray],
]:
    """Intersect 2D validity masks onto each image's grid and a common coarse grid.

    Both arrays cover the same ground extent, so only their shapes matter:

    1. Same shape: AND the masks.
    2. Different shapes: project both masks onto the common grid, which takes the
       smaller height and the smaller width. A common pixel is valid when at
       least half its footprint is valid in both images. Project that result
       back and AND it with each native mask.
    3. When each image is finer along a different axis, multiply the two coverage
       fractions before thresholding, so half-valid rows crossed with half-valid
       columns count as a quarter valid.
    4. Drop common pixels left with no valid native pixel in either image, so
       neither image stretches over data the other one rejects.

    Args:
        shape1 (Tuple[int, int]): (height, width) of the first image.
        shape2 (Tuple[int, int]): (height, width) of the second image.
        mask1 (np.ndarray, optional): Validity of the first image, or None.
        mask2 (np.ndarray, optional): Validity of the second image, or None.

    Returns:
        Tuple of (joint1, joint2, joint_common, joint_coverage): the joint mask
        on each native grid, the joint mask on the common grid, and the joint
        coverage fraction, set only in case 3. Any of them can be None.
    """
    if mask1 is None and mask2 is None:
        return None, None, None, None
    if shape1 == shape2:
        joint = _and_masks(mask1, mask2)
        return joint, joint, joint, None

    # Combine masks on the common coarser envelope (min(h1, h2), min(w1, w2)) so
    # downsampled rejections are computed symmetrically and never erode valid pixels
    # through fine->coarse round-trips.
    common = (min(shape1[0], shape2[0]), min(shape1[1], shape2[1]))
    mixed_axes = (shape1[0] > shape2[0] and shape1[1] < shape2[1]) or (
        shape1[0] < shape2[0] and shape1[1] > shape2[1]
    )
    joint_cov_c: Optional[np.ndarray] = None
    if mixed_axes and mask1 is not None and mask2 is not None:
        cov1 = _compute_footprint_coverage(mask1, common)
        cov2 = _compute_footprint_coverage(mask2, common)
        joint_cov_c = cov1 * cov2
        joint_c: Optional[np.ndarray] = joint_cov_c >= (0.5 - 1e-12)
    else:
        m1_c = None if mask1 is None else _project_validity_mask(mask1, common)
        m2_c = None if mask2 is None else _project_validity_mask(mask2, common)
        joint_c = _and_masks(m1_c, m2_c)
    if joint_c is None:
        return mask1, mask2, None, None
    joint1 = _and_masks(mask1, _project_validity_mask(joint_c, shape1))
    joint2 = _and_masks(mask2, _project_validity_mask(joint_c, shape2))

    # Drop any coarser-envelope pixel that lost all support on either native grid
    has_s1 = joint1 is None or _compute_footprint_coverage(joint1, common) > 0.0
    has_s2 = joint2 is None or _compute_footprint_coverage(joint2, common) > 0.0
    supported_c = joint_c & has_s1 & has_s2
    if not np.array_equal(supported_c, joint_c):
        joint1 = _and_masks(joint1, _project_validity_mask(supported_c, shape1))
        joint2 = _and_masks(joint2, _project_validity_mask(supported_c, shape2))
        if joint_cov_c is not None:
            joint_cov_c = np.where(supported_c, joint_cov_c, 0.0)
    return joint1, joint2, supported_c, joint_cov_c


def _resize_rgb_uint8(
    img: np.ndarray,
    target_shape: Tuple[int, int],
    valid_2d: Optional[np.ndarray] = None,
    own_mask: Optional[np.ndarray] = None,
    anti_aliasing: Optional[bool] = None,
) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """Resize an HWC uint8 image while keeping masked pixels out of interpolation.

    Args:
        img (np.ndarray): uint8 array of shape (H, W, C).
        target_shape (Tuple[int, int]): Output (height, width).
        valid_2d (np.ndarray, optional): Pixels that may contribute to the
            interpolation. Defaults to None (all pixels).
        own_mask (np.ndarray, optional): Mask that decides which output pixels
            are kept (at least half valid). Defaults to None (no extra test).
        anti_aliasing (bool, optional): Passed to ``skimage.transform.resize``.
            Defaults to None (its default).

    Returns:
        Tuple of (resized uint8 image, validity mask or None when all valid).
    """
    if img.shape[:2] == target_shape:
        return img, valid_2d
    kwargs: Dict[str, Any] = {"preserve_range": True}
    if anti_aliasing is not None:
        kwargs["anti_aliasing"] = anti_aliasing
    if valid_2d is None:
        resized = resize(img, target_shape, **kwargs)
        np.rint(resized, out=resized)
        np.clip(resized, 0.0, 255.0, out=resized)
        return resized.astype(np.uint8), None
    weights_2d = valid_2d.astype(np.float32)
    num = resize(
        img.astype(np.float32) * weights_2d[:, :, np.newaxis], target_shape, **kwargs
    )
    den = resize(weights_2d, target_shape, **kwargs)
    out = np.zeros(num.shape, dtype=np.uint8)
    keep = (den > 1e-6) & (_compute_footprint_coverage(valid_2d, target_shape) > 0.0)
    if own_mask is not None:
        keep &= _project_validity_mask(own_mask, target_shape)
    keep_3d = keep[:, :, np.newaxis]
    np.divide(num, den[:, :, np.newaxis], out=num, where=keep_3d)
    out[keep] = np.clip(np.rint(num[keep]), 0, 255).astype(np.uint8)
    out_mask = None if keep.all() else keep
    return out, out_mask


def _apply_joint_validity(
    img1: np.ndarray,
    img2: np.ndarray,
    mask1: Optional[np.ndarray],
    mask2: Optional[np.ndarray],
    extra_mask: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Zero pixels invalid in either image so single-date NoData causes no fake change.

    Args:
        img1 (np.ndarray): First uint8 image of shape (H, W, C).
        img2 (np.ndarray): Second uint8 image with the same height and width.
        mask1 (np.ndarray, optional): Validity of the first image.
        mask2 (np.ndarray, optional): Validity of the second image.
        extra_mask (np.ndarray, optional): Additional validity mask to apply.

    Returns:
        Tuple of the two images with jointly invalid pixels set to 0.
    """
    if extra_mask is None and mask1 is mask2:
        return img1, img2
    joint_valid = _and_masks(_and_masks(mask1, mask2), extra_mask)
    if joint_valid is not None and not joint_valid.all():
        if mask1 is None or not np.array_equal(mask1, joint_valid):
            img1 = img1.copy()
            img1[~joint_valid] = 0
        if mask2 is None or not np.array_equal(mask2, joint_valid):
            img2 = img2.copy()
            img2[~joint_valid] = 0
    return img1, img2


def _compared_pixels(
    native_valid: Optional[np.ndarray],
    model_valid: Optional[np.ndarray],
    output_shape: Tuple[int, int],
) -> Optional[np.ndarray]:
    """Find the output pixels that were compared between the two dates.

    A pixel counts as compared when it is valid in both images and the model
    pixel it takes its result from was not blanked. The second test matters when
    the images are shrunk for the model: valid slivers next to missing data are
    blanked there and must not read as "no change".

    Args:
        native_valid (np.ndarray, optional): Joint validity on the output grid,
            or None when every pixel is valid.
        model_valid (np.ndarray, optional): Joint validity of the images given
            to the model, covering the same extent, or None when all valid.
        output_shape (Tuple[int, int]): (height, width) of the output grid.

    Returns:
        np.ndarray: Boolean mask of shape *output_shape*, True where compared,
        or None when every pixel was.
    """
    seen = model_valid
    if seen is not None and seen.shape != output_shape:
        seen = _resample_axis_coverage(seen, output_shape[0], axis=0)
        seen = _resample_axis_coverage(seen, output_shape[1], axis=1) > 0
    valid = _and_masks(native_valid, seen)
    return None if valid is None or valid.all() else valid


def _write_validity_mask(dst, valid: Optional[np.ndarray]) -> None:
    """Mark invalid pixels of an open GeoTIFF with an internal GDAL mask band.

    Pixel values are left unchanged. Nothing is written when every pixel is
    valid, so those outputs carry no mask band.

    Args:
        dst: Rasterio dataset open for writing.
        valid (np.ndarray, optional): Boolean (H, W) mask on the grid of *dst*,
            True where valid, or None when every pixel is valid.
    """
    if valid is None or valid.all():
        return
    with rasterio.Env(GDAL_TIFF_INTERNAL_MASK=True):
        dst.write_mask(valid.astype(np.uint8) * 255)


def _ensure_torch_jit_script() -> None:
    """Install a passthrough ``torch.jit.script`` decorator on PyTorch 2.16+.

    PyTorch 2.16 removed ``torch.jit.script``, which ``ever`` (a dependency of
    ``torchange``) uses as a bare decorator in ``ever.module.loss``. Installing
    a no-op shim when the attribute is missing lets ``torchange`` import and
    run in eager mode.
    """
    try:
        import torch
    except (ImportError, OSError):
        return

    jit = getattr(torch, "jit", None)
    if jit is not None and not hasattr(jit, "script"):

        def _noop_script(obj=None, *_args, **_kwargs):
            if obj is None:
                return lambda fn: fn
            return obj

        jit.script = _noop_script


_ensure_torch_jit_script()

try:
    from torchange.models.segment_any_change import AnyChange, show_change_masks
except ImportError:
    AnyChange = None
    show_change_masks = None

from .utils import download_file


def _normalize_change_confidence(
    change_confidence: float, threshold_degrees: float = 145.0
) -> float:
    """Normalize a torchange change confidence value to the [0, 1] range.

    torchange's AnyChange scores each mask with the negative cosine similarity
    between its two temporal mask embeddings, so raw values lie in [-1, 1]
    (-1 = identical embeddings / no change, 1 = opposite embeddings / maximal
    change). Masks are kept when the raw value exceeds
    ``cos(radians(threshold_degrees))``. This maps the raw cosine value to
    [0, 1] so that the decision threshold lands at 0.5: values below the
    threshold fall in [0, 0.5) and values above it fall in (0.5, 1].

    Args:
        change_confidence (float): Raw change confidence (negative cosine
            similarity) reported by torchange, in [-1, 1].
        threshold_degrees (float): Change confidence threshold angle in
            degrees, matching torchange's ``change_confidence_threshold``
            hyperparameter. Defaults to 145.0.

    Returns:
        float: Normalized confidence in [0, 1].
    """
    conf = float(np.clip(change_confidence, -1.0, 1.0))
    # Clamp the angle away from 0/180 degrees so both branches below have a
    # nonzero denominator.
    threshold_cos = math.cos(math.radians(min(max(threshold_degrees, 1.0), 179.0)))
    if conf > threshold_cos:
        return 0.5 + 0.5 * (conf - threshold_cos) / (1.0 - threshold_cos)
    return 0.5 * (conf + 1.0) / (threshold_cos + 1.0)


# Maps ChangeDetection.set_hyperparameters() argument names to the attribute
# names torchange's AnyChange stores them under.
_HYPERPARAMETER_ATTRS = {
    "change_confidence_threshold": "change_confidence_threshold",
    "auto_threshold": "auto_threshold",
    "use_normalized_feature": "use_normalized_feature",
    "area_thresh": "area_thresh",
    "match_hist": "match_hist",
    "object_sim_thresh": "object_sim_thresh",
    "bitemporal_match": "use_bitemporal_match",
}


class ChangeDetection:
    """A class for change detection on geospatial imagery using torchange and SAM."""

    def __init__(self, sam_model_type="vit_h", sam_checkpoint=None) -> None:
        """
        Initialize the ChangeDetection class.

        Args:
            sam_model_type (str): SAM model type ('vit_h', 'vit_l', 'vit_b')
            sam_checkpoint (str): Path to SAM checkpoint file
        """
        self.sam_model_type = sam_model_type
        self.sam_checkpoint = sam_checkpoint
        self.model = None
        self._init_model()

    def _init_model(self):
        """Initialize the AnyChange model."""
        if AnyChange is None:
            raise ImportError(
                "The 'torchange' package is required for change detection. "
                "Please install it using: pip install torchange\n"
                "Note: torchange requires Python 3.11 or higher."
            )

        if self.sam_checkpoint is None:
            self.sam_checkpoint = download_checkpoint(self.sam_model_type)

        self.model = AnyChange(self.sam_model_type, sam_checkpoint=self.sam_checkpoint)

        # Set default hyperparameters
        self.model.make_mask_generator(
            points_per_side=32,
            stability_score_thresh=0.95,
        )
        self.model.set_hyperparameters(
            change_confidence_threshold=145,
            use_normalized_feature=True,
            bitemporal_match=True,
        )

    def _get_change_confidence_threshold(self) -> float:
        """Get the model's change confidence threshold angle in degrees.

        torchange stores the threshold on the model (updating it when
        ``auto_threshold`` is enabled), so read it from there rather than
        tracking a separate copy.

        Returns:
            float: Threshold angle in degrees. Falls back to 145.0 if the
                model does not expose one.
        """
        return float(getattr(self.model, "change_confidence_threshold", 145.0))

    def set_hyperparameters(
        self,
        change_confidence_threshold: Optional[int] = None,
        auto_threshold: Optional[bool] = None,
        use_normalized_feature: Optional[bool] = None,
        area_thresh: Optional[float] = None,
        match_hist: Optional[bool] = None,
        object_sim_thresh: Optional[int] = None,
        bitemporal_match: Optional[bool] = None,
        **kwargs: Any,
    ) -> None:
        """
        Update hyperparameters for the change detection model.

        Only the parameters explicitly provided (not None) are changed; all
        other hyperparameters keep their current values on the model.

        Args:
            change_confidence_threshold (int, optional): Change confidence
                threshold angle in degrees for SAM. Defaults to None (keep
                current value; 145 after initialization).
            auto_threshold (bool, optional): Whether to use auto threshold for
                SAM. Defaults to None (keep current value).
            use_normalized_feature (bool, optional): Whether to use normalized
                feature for SAM. Defaults to None (keep current value).
            area_thresh (float, optional): Area threshold for SAM. Defaults to
                None (keep current value).
            match_hist (bool, optional): Whether to use match hist for SAM.
                Defaults to None (keep current value).
            object_sim_thresh (int, optional): Object similarity threshold for
                SAM. Defaults to None (keep current value).
            bitemporal_match (bool, optional): Whether to use bitemporal match
                for SAM. Defaults to None (keep current value).
            **kwargs: Additional keyword arguments for model hyperparameters.
        """
        # Snapshot the arguments before any other locals are created, so the
        # parameter names in _HYPERPARAMETER_ATTRS stay the single source of
        # truth for which hyperparameters exist.
        provided = locals()
        if not self.model:
            return

        updates = {
            name: provided[name]
            for name in _HYPERPARAMETER_ATTRS
            if provided[name] is not None
        }
        if not updates and not kwargs:
            return
        # torchange's AnyChange.set_hyperparameters() assigns every argument
        # unconditionally, so forward the model's current values for anything
        # not being updated to avoid resetting it to torchange defaults.
        current = {
            name: getattr(self.model, attr)
            for name, attr in _HYPERPARAMETER_ATTRS.items()
            if hasattr(self.model, attr)
        }
        self.model.set_hyperparameters(**{**current, **updates, **kwargs})

    def set_mask_generator_params(
        self,
        points_per_side: int = 32,
        points_per_batch: int = 64,
        pred_iou_thresh: float = 0.5,
        stability_score_thresh: float = 0.95,
        stability_score_offset: float = 1.0,
        box_nms_thresh: float = 0.7,
        point_grids: Optional[List] = None,
        min_mask_region_area: int = 0,
        **kwargs: Any,
    ) -> None:
        """
        Set mask generator parameters.

        Args:
            points_per_side (int): Number of points per side for SAM
            points_per_batch (int): Number of points per batch for SAM
            pred_iou_thresh (float): IoU threshold for SAM
            stability_score_thresh (float): Stability score threshold for SAM
            stability_score_offset (float): Stability score offset for SAM
            box_nms_thresh (float): NMS threshold for SAM
            point_grids (list): Point grids for SAM
            min_mask_region_area (int): Minimum mask region area for SAM
            **kwargs: Keyword arguments for mask generator
        """
        if self.model:
            self.model.make_mask_generator(
                points_per_side=points_per_side,
                points_per_batch=points_per_batch,
                pred_iou_thresh=pred_iou_thresh,
                stability_score_thresh=stability_score_thresh,
                stability_score_offset=stability_score_offset,
                box_nms_thresh=box_nms_thresh,
                point_grids=point_grids,
                min_mask_region_area=min_mask_region_area,
                **kwargs,
            )

    def _read_and_align_images(self, image1_path, image2_path, target_size=1024):
        """
        Read and align two GeoTIFF images that share a CRS, handling different extents.

        Pixels that are NoData, NaN or transparent in either image are set to 0 in
        both images before inference.

        Args:
            image1_path (str): Path to first image
            image2_path (str): Path to second image
            target_size (int): Target size for processing (default 1024 for torchange)

        Returns:
            tuple: (aligned_img1, aligned_img2, transform, crs, original_shape)

        Raises:
            ValueError: If the CRSs do not match or the images do not overlap.
        """
        return self._read_and_align_with_validity(
            image1_path, image2_path, target_size
        )[:5]

    def _read_and_align_with_validity(self, image1_path, image2_path, target_size=1024):
        """Read and align two images and report which output pixels are compared.

        Args:
            image1_path (str): Path to first image
            image2_path (str): Path to second image
            target_size (int): Target size for processing (default 1024 for torchange)

        Returns:
            tuple: The five values of :meth:`_read_and_align_images`, followed by
                a boolean mask of shape ``original_shape`` that is False where
                either image has no data, or None when every pixel is valid.

        Raises:
            ValueError: If the CRSs do not match or the images do not overlap.
        """
        with rasterio.open(image1_path) as src1, rasterio.open(image2_path) as src2:
            _validate_matching_crs(src1, src2)

            # Get the intersection of bounds
            bounds1 = src1.bounds
            bounds2 = src2.bounds

            # Calculate intersection bounds
            left = max(bounds1.left, bounds2.left)
            bottom = max(bounds1.bottom, bounds2.bottom)
            right = min(bounds1.right, bounds2.right)
            top = min(bounds1.top, bounds2.top)

            if left >= right or bottom >= top:
                raise ValueError("Images do not overlap")

            intersection_bounds = (left, bottom, right, top)

            # Read the intersecting area from both images
            window1 = from_bounds(*intersection_bounds, src1.transform)
            window2 = from_bounds(*intersection_bounds, src2.transform)

            raw1, transform, mask1 = _read_rgb_raw(src1, window1)
            raw2, _, mask2 = _read_rgb_raw(src2, window2)
            if raw1.size == 0 or raw2.size == 0:
                raise ValueError("Images do not overlap")
            crs = src1.crs

            # Intersect validity masks before scaling/resizing so asymmetric NoData
            # cannot skew one date's stretch or contribute to downsampling.
            same_grid = raw1.shape[:2] == raw2.shape[:2]
            common_shape = (
                min(raw1.shape[0], raw2.shape[0]),
                min(raw1.shape[1], raw2.shape[1]),
            )
            own_mask1 = mask1
            own_mask2 = mask2
            mask1, mask2, joint_c, joint_cov_c = _combine_validity_masks(
                raw1.shape[:2], raw2.shape[:2], mask1, mask2
            )
            img1_data = _normalize_to_uint8(raw1, mask1)
            del raw1
            img2_data = _normalize_to_uint8(raw2, mask2)
            del raw2

            # Store original size for later use
            original_shape = img1_data.shape[:2]

            # Resize each image independently to target size for torchange processing
            target_shape = (target_size, target_size)
            shrinks_common = (
                target_shape[0] < common_shape[0] or target_shape[1] < common_shape[1]
            )
            native_valid = mask1  # already on the output grid
            cov_mask1 = mask1 if (same_grid or shrinks_common) else own_mask1
            cov_mask2 = mask2 if (same_grid or shrinks_common) else own_mask2
            img1_resized, mask1 = _resize_rgb_uint8(
                img1_data, target_shape, mask1, own_mask=cov_mask1
            )
            img2_resized, mask2 = _resize_rgb_uint8(
                img2_data, target_shape, mask2, own_mask=cov_mask2
            )
            if same_grid or joint_c is None:
                extra_mask = None
            elif joint_cov_c is not None and shrinks_common:
                extra_mask = _compute_footprint_coverage(joint_cov_c, target_shape) >= (
                    0.5 - 1e-12
                )
            else:
                extra_mask = _project_validity_mask(joint_c, target_shape)
            img1_resized, img2_resized = _apply_joint_validity(
                img1_resized, img2_resized, mask1, mask2, extra_mask=extra_mask
            )
            valid_mask = _compared_pixels(
                native_valid,
                _and_masks(_and_masks(mask1, mask2), extra_mask),
                original_shape,
            )

            return (
                img1_resized,
                img2_resized,
                transform,
                crs,
                original_shape,
                valid_mask,
            )

    def detect_changes(
        self,
        image1_path: str,
        image2_path: str,
        output_path: Optional[str] = None,
        target_size: int = 1024,
        return_results: bool = True,
        export_probability: bool = False,
        probability_output_path: Optional[str] = None,
        export_instance_masks: bool = False,
        instance_masks_output_path: Optional[str] = None,
        return_detailed_results: bool = False,
    ) -> Union[Tuple[Any, np.ndarray, np.ndarray], Dict[str, Any], None]:
        """
        Detect changes between two GeoTIFF images with instance segmentation.

        Pixels with no data in either image are marked as missing in every
        exported raster with an internal GDAL mask band, so read them with
        ``read(masked=True)``. Their stored values are not changed. No mask
        band is written when all pixels are valid.

        Args:
            image1_path (str): Path to first image
            image2_path (str): Path to second image
            output_path (str): Optional path to save binary change mask as GeoTIFF
            target_size (int): Target size for processing
            return_results (bool): Whether to return results
            export_probability (bool): Whether to export probability mask
            probability_output_path (str): Path to save probability mask (required if export_probability=True)
            export_instance_masks (bool): Whether to export instance segmentation masks
            instance_masks_output_path (str): Path to save instance masks (required if export_instance_masks=True)
            return_detailed_results (bool): Whether to return detailed mask information

        Returns:
            tuple: (change_masks, img1, img2) if return_results=True
            dict: Detailed results if return_detailed_results=True
        """
        # Read and align images
        img1, img2, transform, crs, original_shape, valid_mask = (
            self._read_and_align_with_validity(image1_path, image2_path, target_size)
        )

        # Detect changes
        change_masks, _, _ = self.model.forward(img1, img2)

        # If output path specified, save binary mask as GeoTIFF
        if output_path:
            self._save_change_mask(
                change_masks,
                output_path,
                transform,
                crs,
                original_shape,
                target_size,
                valid_mask=valid_mask,
            )

        # If probability export requested, save probability mask
        if export_probability:
            if probability_output_path is None:
                raise ValueError(
                    "probability_output_path must be specified when export_probability=True"
                )
            self._save_probability_mask(
                change_masks,
                probability_output_path,
                transform,
                crs,
                original_shape,
                target_size,
                valid_mask=valid_mask,
            )

        # If instance masks export requested, save instance segmentation masks
        if export_instance_masks:
            if instance_masks_output_path is None:
                raise ValueError(
                    "instance_masks_output_path must be specified when export_instance_masks=True"
                )
            num_instances = self._save_instance_segmentation_masks(
                change_masks,
                instance_masks_output_path,
                transform,
                crs,
                original_shape,
                target_size,
                valid_mask=valid_mask,
            )

            # Also save instance scores if requested
            scores_path = instance_masks_output_path.replace(".tif", "_scores.tif")
            self._save_instance_scores_mask(
                change_masks,
                scores_path,
                transform,
                crs,
                original_shape,
                target_size,
                valid_mask=valid_mask,
            )

        # Return detailed results if requested
        if return_detailed_results:
            return self._extract_detailed_results(
                change_masks, transform, crs, original_shape, target_size
            )

        if return_results:
            return change_masks, img1, img2

    def _save_change_mask(
        self,
        change_masks,
        output_path,
        transform,
        crs,
        original_shape,
        target_size,
        valid_mask=None,
    ):
        """
        Save change masks as a GeoTIFF with proper georeference.

        Args:
            change_masks: Change detection masks (MaskData object)
            output_path (str): Output file path
            transform: Rasterio transform
            crs: Coordinate reference system
            original_shape (tuple): Original image shape
            target_size (int): Processing target size
            valid_mask (np.ndarray, optional): Boolean mask of shape
                ``original_shape``, False where pixels are missing. Defaults to
                None (every pixel valid).
        """
        # Convert MaskData to binary mask by decoding RLE masks
        combined_mask = np.zeros((target_size, target_size), dtype=bool)

        # Extract RLE masks from MaskData object
        mask_items = dict(change_masks.items())
        if "rles" in mask_items:
            rles = mask_items["rles"]
            for rle in rles:
                if isinstance(rle, dict) and "size" in rle and "counts" in rle:
                    try:
                        # Decode RLE to binary mask
                        size = rle["size"]
                        counts = rle["counts"]

                        # Create binary mask from RLE counts
                        mask = np.zeros(size[0] * size[1], dtype=np.uint8)
                        pos = 0
                        value = 0

                        for count in counts:
                            if pos + count <= len(mask):
                                if value == 1:
                                    mask[pos : pos + count] = 1
                                pos += count
                                value = 1 - value  # Toggle between 0 and 1
                            else:
                                break

                        # RLE is column-major, reshape and transpose
                        mask = mask.reshape(size).T
                        if mask.shape == (target_size, target_size):
                            combined_mask = np.logical_or(
                                combined_mask, mask.astype(bool)
                            )

                    except (ValueError, IndexError, KeyError) as e:
                        logger.warning(f"Failed to decode RLE mask: {e}")
                        continue

        # Convert to uint8 first, then resize if needed
        combined_mask_uint8 = combined_mask.astype(np.uint8) * 255

        # Resize back to original shape if needed
        if original_shape != (target_size, target_size):
            # Use precise resize
            combined_mask_resized = resize(
                combined_mask_uint8.astype(np.float32),
                original_shape,
                preserve_range=True,
                anti_aliasing=False,
                order=0,
            )
            combined_mask = (combined_mask_resized > 127).astype(np.uint8) * 255
        else:
            combined_mask = combined_mask_uint8

        # Save as GeoTIFF
        with rasterio.open(
            output_path,
            "w",
            driver="GTiff",
            height=combined_mask.shape[0],
            width=combined_mask.shape[1],
            count=1,
            dtype=combined_mask.dtype,
            crs=crs,
            transform=transform,
            compress="lzw",
        ) as dst:
            dst.write(combined_mask, 1)
            _write_validity_mask(dst, valid_mask)

    def _save_probability_mask(
        self,
        change_masks,
        output_path,
        transform,
        crs,
        original_shape,
        target_size,
        valid_mask=None,
    ):
        """
        Save probability masks as a GeoTIFF with proper georeference.

        Args:
            change_masks: Change detection masks (MaskData object)
            output_path (str): Output file path
            transform: Rasterio transform
            crs: Coordinate reference system
            original_shape (tuple): Original image shape
            target_size (int): Processing target size
            valid_mask (np.ndarray, optional): Boolean mask of shape
                ``original_shape``, False where pixels are missing. Defaults to
                None (every pixel valid).
        """
        # Extract mask components for probability calculation
        mask_items = dict(change_masks.items())
        rles = mask_items.get("rles", [])
        iou_preds = mask_items.get("iou_preds", None)
        stability_scores = mask_items.get("stability_score", None)
        change_confidence = mask_items.get("change_confidence", None)
        areas = mask_items.get("areas", None)

        # Convert tensors to numpy if needed
        if iou_preds is not None:
            iou_preds = iou_preds.detach().cpu().numpy()
        if stability_scores is not None:
            stability_scores = stability_scores.detach().cpu().numpy()
        if change_confidence is not None:
            change_confidence = change_confidence.detach().cpu().numpy()
        if areas is not None:
            areas = areas.detach().cpu().numpy()

        # Create probability mask
        probability_mask = np.zeros((target_size, target_size), dtype=np.float32)

        # Process each mask with probability weighting
        for i, rle in enumerate(rles):
            if isinstance(rle, dict) and "size" in rle and "counts" in rle:
                try:
                    # Decode RLE to binary mask
                    size = rle["size"]
                    counts = rle["counts"]

                    mask = np.zeros(size[0] * size[1], dtype=np.uint8)
                    pos = 0
                    value = 0

                    for count in counts:
                        if pos + count <= len(mask):
                            if value == 1:
                                mask[pos : pos + count] = 1
                            pos += count
                            value = 1 - value
                        else:
                            break

                    mask = mask.reshape(size).T
                    if mask.shape != (target_size, target_size):
                        continue

                    mask_bool = mask.astype(bool)

                    # Calculate probability using multiple factors
                    prob_components = []

                    # IoU prediction (0-1, higher is better)
                    if iou_preds is not None and i < len(iou_preds):
                        iou_score = float(iou_preds[i])
                        prob_components.append(("iou", iou_score))
                    else:
                        prob_components.append(("iou", 0.8))

                    # Stability score (0-1, higher is better)
                    if stability_scores is not None and i < len(stability_scores):
                        stability = float(stability_scores[i])
                        prob_components.append(("stability", stability))
                    else:
                        prob_components.append(("stability", 0.8))

                    # Change confidence (raw value is a negative cosine
                    # similarity in [-1, 1]; normalize against the threshold)
                    if change_confidence is not None and i < len(change_confidence):
                        conf = float(change_confidence[i])
                        conf_normalized = _normalize_change_confidence(
                            conf, self._get_change_confidence_threshold()
                        )
                        prob_components.append(("confidence", conf_normalized))
                    else:
                        prob_components.append(("confidence", 0.5))

                    # Area-based weight (normalize using log scale)
                    if areas is not None and i < len(areas):
                        area = float(areas[i])
                        area_normalized = 0.2 + 0.8 * min(1.0, np.log(area + 1) / 15.0)
                        prob_components.append(("area", area_normalized))
                    else:
                        prob_components.append(("area", 0.6))

                    # Calculate weighted probability
                    weights = {
                        "iou": 0.3,
                        "stability": 0.3,
                        "confidence": 0.35,
                        "area": 0.05,
                    }
                    prob_weight = sum(
                        weights[name] * value for name, value in prob_components
                    )
                    prob_weight = np.clip(prob_weight, 0.0, 1.0)

                    # Add to probability mask (take maximum where masks overlap)
                    current_prob = probability_mask[mask_bool]
                    new_prob = np.maximum(current_prob, prob_weight)
                    probability_mask[mask_bool] = new_prob

                except (ValueError, IndexError, KeyError) as e:
                    logger.warning(f"Failed to process probability mask {i}: {e}")
                    continue

        # Resize back to original shape if needed
        if original_shape != (target_size, target_size):
            prob_resized = resize(
                probability_mask,
                original_shape,
                preserve_range=True,
                anti_aliasing=True,
                order=1,
            )
            prob_final = np.clip(prob_resized, 0.0, 1.0)
        else:
            prob_final = probability_mask

        # Save as float32 GeoTIFF
        with rasterio.open(
            output_path,
            "w",
            driver="GTiff",
            height=prob_final.shape[0],
            width=prob_final.shape[1],
            count=1,
            dtype=rasterio.float32,
            crs=crs,
            transform=transform,
            compress="lzw",
        ) as dst:
            dst.write(prob_final.astype(np.float32), 1)
            _write_validity_mask(dst, valid_mask)

    def visualize_changes(
        self, image1_path: str, image2_path: str, figsize: Tuple[int, int] = (15, 5)
    ) -> plt.Figure:
        """
        Visualize change detection results.

        Args:
            image1_path (str): Path to first image
            image2_path (str): Path to second image
            figsize (tuple): Figure size

        Returns:
            matplotlib.figure.Figure: The figure object
        """
        if show_change_masks is None:
            raise ImportError(
                "The 'torchange' package is required for change detection visualization. "
                "Please install it using: pip install torchange\n"
                "Note: torchange requires Python 3.11 or higher."
            )

        change_masks, img1, img2 = self.detect_changes(
            image1_path, image2_path, return_results=True
        )

        # Use torchange's visualization function
        fig, _ = show_change_masks(img1, img2, change_masks)
        fig.set_size_inches(figsize)

        return fig

    def visualize_results(
        self,
        image1_path,
        image2_path,
        binary_path,
        prob_path,
        title1="Earlier Image",
        title2="Later Image",
    ) -> None:
        """Create enhanced visualization with probability analysis."""

        # Load data
        with rasterio.open(image1_path) as src:
            img1 = src.read([1, 2, 3])
            img1 = np.transpose(img1, (1, 2, 0))

        with rasterio.open(image2_path) as src:
            img2 = src.read([1, 2, 3])
            img2 = np.transpose(img2, (1, 2, 0))

        with rasterio.open(binary_path) as src:
            binary_mask = src.read(1, masked=True).filled(0)

        with rasterio.open(prob_path) as src:
            prob_masked = src.read(1, masked=True)
            prob_mask = prob_masked.filled(0)

        # Create comprehensive visualization
        fig, axes = plt.subplots(2, 4, figsize=(24, 12))

        # Crop for better visualization
        h, w = img1.shape[:2]
        y1, y2 = h // 4, 3 * h // 4
        x1, x2 = w // 4, 3 * w // 4

        img1_crop = img1[y1:y2, x1:x2]
        img2_crop = img2[y1:y2, x1:x2]
        binary_crop = binary_mask[y1:y2, x1:x2]
        prob_crop = prob_mask[y1:y2, x1:x2]

        # Row 1: Original and overlays
        axes[0, 0].imshow(img1_crop)
        axes[0, 0].set_title(title1, fontweight="bold")
        axes[0, 0].axis("off")

        axes[0, 1].imshow(img2_crop)
        axes[0, 1].set_title(title2, fontweight="bold")
        axes[0, 1].axis("off")

        # Binary overlay
        overlay_binary = img2_crop.copy()
        overlay_binary[binary_crop > 0] = [255, 0, 0]
        axes[0, 2].imshow(overlay_binary)
        axes[0, 2].set_title("Binary Changes\n(Red = Change)", fontweight="bold")
        axes[0, 2].axis("off")

        # Probability heatmap, with missing pixels in gray
        im1 = axes[0, 3].imshow(
            prob_masked[y1:y2, x1:x2],
            cmap=plt.get_cmap("hot").with_extremes(bad="gray"),
            vmin=0,
            vmax=1,
        )
        axes[0, 3].set_title(
            "Probability Heatmap\n(White = High Confidence)", fontweight="bold"
        )
        axes[0, 3].axis("off")
        plt.colorbar(im1, ax=axes[0, 3], shrink=0.8)

        # Row 2: Detailed probability analysis
        # Confidence levels overlay
        overlay_conf = img2_crop.copy()
        high_conf = prob_crop > 0.7
        med_conf = (prob_crop > 0.4) & (prob_crop <= 0.7)
        low_conf = (prob_crop > 0.1) & (prob_crop <= 0.4)

        overlay_conf[high_conf] = [255, 0, 0]  # Red for high
        overlay_conf[med_conf] = [255, 165, 0]  # Orange for medium
        overlay_conf[low_conf] = [255, 255, 0]  # Yellow for low

        axes[1, 0].imshow(overlay_conf)
        axes[1, 0].set_title(
            "Confidence Levels\n(Red>0.7, Orange>0.4, Yellow>0.1)", fontweight="bold"
        )
        axes[1, 0].axis("off")

        # Thresholded probability (>0.5)
        overlay_thresh = img2_crop.copy()
        high_prob = prob_crop > 0.5
        overlay_thresh[high_prob] = [255, 0, 0]
        axes[1, 1].imshow(overlay_thresh)
        axes[1, 1].set_title(
            "High Confidence Only\n(Probability > 0.5)", fontweight="bold"
        )
        axes[1, 1].axis("off")

        # Probability histogram
        prob_values = prob_crop[prob_crop > 0]
        if len(prob_values) > 0:
            axes[1, 2].hist(
                prob_values, bins=50, alpha=0.7, color="red", edgecolor="black"
            )
            axes[1, 2].axvline(
                x=0.5, color="blue", linestyle="--", label="0.5 threshold"
            )
            axes[1, 2].axvline(
                x=0.7, color="green", linestyle="--", label="0.7 threshold"
            )
            axes[1, 2].set_xlabel("Change Probability")
            axes[1, 2].set_ylabel("Pixel Count")
            axes[1, 2].set_title(
                f"Probability Distribution\n({len(prob_values):,} pixels)"
            )
            axes[1, 2].legend()
            axes[1, 2].grid(True, alpha=0.3)

        # Statistics text
        shown_values = prob_values if len(prob_values) > 0 else np.zeros(1)
        stats_text = f"""Probability Statistics:
    Min: {np.min(shown_values):.3f}
    Max: {np.max(shown_values):.3f}
    Mean: {np.mean(shown_values):.3f}
    Median: {np.median(shown_values):.3f}

    Confidence Levels:
    High (>0.7): {np.sum(prob_crop > 0.7):,}
    Med (0.4-0.7): {np.sum((prob_crop > 0.4) & (prob_crop <= 0.7)):,}
    Low (0.1-0.4): {np.sum((prob_crop > 0.1) & (prob_crop <= 0.4)):,}"""

        axes[1, 3].text(
            0.05,
            0.95,
            stats_text,
            transform=axes[1, 3].transAxes,
            fontsize=11,
            verticalalignment="top",
            fontfamily="monospace",
        )
        axes[1, 3].set_xlim(0, 1)
        axes[1, 3].set_ylim(0, 1)
        axes[1, 3].axis("off")
        axes[1, 3].set_title("Statistics Summary", fontweight="bold")

        plt.tight_layout()
        plt.suptitle(
            "Enhanced Probability-Based Change Detection",
            fontsize=16,
            fontweight="bold",
            y=0.98,
        )

        plt.savefig("enhanced_probability_results.png", dpi=150, bbox_inches="tight")
        plt.show()

        logger.info(
            "Enhanced visualization saved as 'enhanced_probability_results.png'"
        )

    def create_split_comparison(
        self,
        image1_path,
        image2_path,
        binary_path,
        prob_path,
        title1="Earlier Image",
        title2="Later Image",
        output_path="split_comparison.png",
    ) -> None:
        """Create a split comparison visualization showing before/after with change overlay."""
        import cv2  # Lazy import to avoid QGIS opencv conflicts

        # Load data
        with rasterio.open(image1_path) as src:
            img1 = src.read([1, 2, 3])
            img1 = np.transpose(img1, (1, 2, 0))
            if img1.dtype != np.uint8:
                img1 = ((img1 - img1.min()) / (img1.max() - img1.min()) * 255).astype(
                    np.uint8
                )

        with rasterio.open(image2_path) as src:
            img2 = src.read([1, 2, 3])
            img2 = np.transpose(img2, (1, 2, 0))
            if img2.dtype != np.uint8:
                img2 = ((img2 - img2.min()) / (img2.max() - img2.min()) * 255).astype(
                    np.uint8
                )

        with rasterio.open(prob_path) as src:
            prob_mask = src.read(1, masked=True).filled(0)

        # Ensure all arrays have the same shape
        h, w = img1.shape[:2]
        if prob_mask.shape != (h, w):
            prob_mask = resize(
                prob_mask, (h, w), preserve_range=True, anti_aliasing=True, order=1
            )

        # Create split comparison
        fig, ax = plt.subplots(1, 1, figsize=(15, 10))

        # Create combined image - left half is earlier, right half is later
        combined_img = np.zeros_like(img1)
        combined_img[:, : w // 2] = img1[:, : w // 2]
        combined_img[:, w // 2 :] = img2[:, w // 2 :]

        # Create overlay with changes - ensure prob_mask is 2D and matches image dimensions
        overlay = combined_img.copy()
        high_conf_changes = prob_mask > 0.5

        # Apply overlay only where changes are detected
        if len(overlay.shape) == 3:  # RGB image
            overlay[high_conf_changes] = [255, 0, 0]  # Red for high confidence changes

        # Blend overlay with original
        blended = cv2.addWeighted(combined_img, 0.7, overlay, 0.3, 0)

        ax.imshow(blended)
        ax.axvline(x=w // 2, color="white", linewidth=3, linestyle="--", alpha=0.8)
        ax.text(
            w // 4,
            50,
            title1,
            fontsize=20,
            color="white",
            ha="center",
            bbox={"boxstyle": "round,pad=0.3", "facecolor": "black", "alpha": 0.8},
        )
        ax.text(
            3 * w // 4,
            50,
            title2,
            fontsize=20,
            color="white",
            ha="center",
            bbox={"boxstyle": "round,pad=0.3", "facecolor": "black", "alpha": 0.8},
        )

        ax.set_title(
            "Split Comparison with Change Detection\n(Red = High Confidence Changes)",
            fontsize=16,
            fontweight="bold",
            pad=20,
        )
        ax.axis("off")

        plt.tight_layout()
        plt.savefig(output_path, dpi=150, bbox_inches="tight")
        plt.show()

        logger.info(f"Split comparison saved as '{output_path}'")

    def analyze_instances(
        self, instance_mask_path, scores_path, output_path="instance_analysis.png"
    ) -> List[Dict[str, Any]]:
        """Analyze and visualize instance segmentation results."""

        # Load instance mask and scores
        with rasterio.open(instance_mask_path) as src:
            instance_mask = src.read(1, masked=True).filled(0)

        with rasterio.open(scores_path) as src:
            scores_mask = src.read(1, masked=True)

        # Get unique instances (excluding background)
        unique_instances = np.unique(instance_mask)
        unique_instances = unique_instances[unique_instances > 0]

        if len(unique_instances) == 0:
            logger.warning("No instances to analyze")
            return []

        # Calculate statistics for each instance
        instance_stats = []
        for instance_id in unique_instances:
            mask = instance_mask == instance_id
            area = np.sum(mask)
            score = np.mean(scores_mask.data[mask])
            instance_stats.append({"id": instance_id, "area": area, "score": score})

        # Sort by score
        instance_stats.sort(key=lambda x: x["score"], reverse=True)

        # Create visualization
        fig, axes = plt.subplots(2, 2, figsize=(16, 12))

        # 1. Instance segmentation visualization
        colored_mask = np.zeros((*instance_mask.shape, 3), dtype=np.uint8)
        colors = plt.cm.Set3(np.linspace(0, 1, len(unique_instances)))

        for i, instance_id in enumerate(unique_instances):
            mask = instance_mask == instance_id
            colored_mask[mask] = (colors[i][:3] * 255).astype(np.uint8)

        axes[0, 0].imshow(colored_mask)
        axes[0, 0].set_title(
            f"Instance Segmentation\n({len(unique_instances)} instances)",
            fontweight="bold",
        )
        axes[0, 0].axis("off")

        # 2. Scores heatmap
        im = axes[0, 1].imshow(
            scores_mask,
            cmap=plt.get_cmap("viridis").with_extremes(bad="gray"),
            vmin=0,
            vmax=1,
        )
        axes[0, 1].set_title("Instance Confidence Scores", fontweight="bold")
        axes[0, 1].axis("off")
        plt.colorbar(im, ax=axes[0, 1], shrink=0.8)

        # 3. Score distribution
        all_scores = [stat["score"] for stat in instance_stats]
        axes[1, 0].hist(
            all_scores, bins=20, alpha=0.7, color="skyblue", edgecolor="black"
        )
        axes[1, 0].axvline(
            x=np.mean(all_scores),
            color="red",
            linestyle="--",
            label=f"Mean: {np.mean(all_scores):.3f}",
        )
        axes[1, 0].set_xlabel("Confidence Score")
        axes[1, 0].set_ylabel("Instance Count")
        axes[1, 0].set_title("Score Distribution", fontweight="bold")
        axes[1, 0].legend()
        axes[1, 0].grid(True, alpha=0.3)

        # 4. Top instances by score
        top_instances = instance_stats[:10]
        instance_ids = [stat["id"] for stat in top_instances]
        scores = [stat["score"] for stat in top_instances]
        areas = [stat["area"] for stat in top_instances]

        bars = axes[1, 1].bar(
            range(len(top_instances)), scores, color="coral", alpha=0.7
        )
        axes[1, 1].set_xlabel("Top 10 Instances")
        axes[1, 1].set_ylabel("Confidence Score")
        axes[1, 1].set_title("Top Instances by Confidence", fontweight="bold")
        axes[1, 1].set_xticks(range(len(top_instances)))
        axes[1, 1].set_xticklabels([f"#{id}" for id in instance_ids], rotation=45)

        # Add area info as text on bars
        for i, (bar, area) in enumerate(zip(bars, areas)):
            height = bar.get_height()
            axes[1, 1].text(
                bar.get_x() + bar.get_width() / 2.0,
                height,
                f"{area}px",
                ha="center",
                va="bottom",
                fontsize=8,
            )

        plt.tight_layout()
        plt.savefig(output_path, dpi=150, bbox_inches="tight")
        plt.show()

        # Print summary statistics
        logger.info(f"Instance Analysis Summary:")
        logger.info(f"   Total instances: {len(unique_instances)}")
        logger.info(f"   Average confidence: {np.mean(all_scores):.3f}")
        logger.info(
            f"   Score range: {np.min(all_scores):.3f} - {np.max(all_scores):.3f}"
        )
        logger.info(f"   Total change area: {sum(areas):,} pixels")

        logger.info(f"Instance analysis saved as '{output_path}'")

        return instance_stats

    def create_comprehensive_report(
        self, results_dict, output_path="comprehensive_report.png"
    ) -> None:
        """Create a comprehensive visualization report from detailed results."""

        if not results_dict or "masks" not in results_dict:
            logger.warning("No detailed results provided")
            return

        masks = results_dict["masks"]
        stats = results_dict["statistics"]

        # Create comprehensive visualization
        fig, axes = plt.subplots(2, 3, figsize=(18, 12))

        # 1. Score distributions
        if "iou_predictions" in stats:
            iou_scores = [
                mask["iou_pred"] for mask in masks if mask["iou_pred"] is not None
            ]
            axes[0, 0].hist(
                iou_scores, bins=20, alpha=0.7, color="lightblue", edgecolor="black"
            )
            axes[0, 0].axvline(
                x=stats["iou_predictions"]["mean"],
                color="red",
                linestyle="--",
                label=f"Mean: {stats['iou_predictions']['mean']:.3f}",
            )
            axes[0, 0].set_xlabel("IoU Score")
            axes[0, 0].set_ylabel("Count")
            axes[0, 0].set_title("IoU Predictions Distribution", fontweight="bold")
            axes[0, 0].legend()
            axes[0, 0].grid(True, alpha=0.3)

        # 2. Stability scores
        if "stability_scores" in stats:
            stability_scores = [
                mask["stability_score"]
                for mask in masks
                if mask["stability_score"] is not None
            ]
            axes[0, 1].hist(
                stability_scores,
                bins=20,
                alpha=0.7,
                color="lightgreen",
                edgecolor="black",
            )
            axes[0, 1].axvline(
                x=stats["stability_scores"]["mean"],
                color="red",
                linestyle="--",
                label=f"Mean: {stats['stability_scores']['mean']:.3f}",
            )
            axes[0, 1].set_xlabel("Stability Score")
            axes[0, 1].set_ylabel("Count")
            axes[0, 1].set_title("Stability Scores Distribution", fontweight="bold")
            axes[0, 1].legend()
            axes[0, 1].grid(True, alpha=0.3)

        # 3. Change confidence
        if "change_confidence" in stats:
            change_conf = [
                mask["change_confidence"]
                for mask in masks
                if mask["change_confidence"] is not None
            ]
            axes[0, 2].hist(
                change_conf, bins=20, alpha=0.7, color="lightyellow", edgecolor="black"
            )
            axes[0, 2].axvline(
                x=stats["change_confidence"]["mean"],
                color="red",
                linestyle="--",
                label=f"Mean: {stats['change_confidence']['mean']:.3f}",
            )
            axes[0, 2].set_xlabel("Change Confidence")
            axes[0, 2].set_ylabel("Count")
            axes[0, 2].set_title("Change Confidence Distribution", fontweight="bold")
            axes[0, 2].legend()
            axes[0, 2].grid(True, alpha=0.3)

        # 4. Area distribution
        if "areas" in stats:
            areas = [mask["area"] for mask in masks if mask["area"] is not None]
            axes[1, 0].hist(
                areas, bins=20, alpha=0.7, color="lightcoral", edgecolor="black"
            )
            axes[1, 0].axvline(
                x=stats["areas"]["mean"],
                color="red",
                linestyle="--",
                label=f"Mean: {stats['areas']['mean']:.1f}",
            )
            axes[1, 0].set_xlabel("Area (pixels)")
            axes[1, 0].set_ylabel("Count")
            axes[1, 0].set_title("Area Distribution", fontweight="bold")
            axes[1, 0].legend()
            axes[1, 0].grid(True, alpha=0.3)

        # 5. Combined confidence vs area scatter
        combined_conf = [
            mask["combined_confidence"]
            for mask in masks
            if "combined_confidence" in mask
        ]
        areas_for_scatter = [
            mask["area"]
            for mask in masks
            if "combined_confidence" in mask and mask["area"] is not None
        ]

        if combined_conf and areas_for_scatter:
            scatter = axes[1, 1].scatter(
                areas_for_scatter,
                combined_conf,
                alpha=0.6,
                c=combined_conf,
                cmap="viridis",
                s=50,
            )
            axes[1, 1].set_xlabel("Area (pixels)")
            axes[1, 1].set_ylabel("Combined Confidence")
            axes[1, 1].set_title("Confidence vs Area", fontweight="bold")
            axes[1, 1].grid(True, alpha=0.3)
            plt.colorbar(scatter, ax=axes[1, 1], shrink=0.8)

        # 6. Summary statistics text
        summary_text = f"""Detection Summary:
Total Instances: {len(masks)}
Processing Size: {results_dict['summary']['target_size']}
Original Shape: {results_dict['summary']['original_shape']}

Quality Metrics:"""

        if "iou_predictions" in stats:
            summary_text += f"""
IoU Predictions:
  Mean: {stats['iou_predictions']['mean']:.3f}
  Range: {stats['iou_predictions']['min']:.3f} - {stats['iou_predictions']['max']:.3f}"""

        if "stability_scores" in stats:
            summary_text += f"""
Stability Scores:
  Mean: {stats['stability_scores']['mean']:.3f}
  Range: {stats['stability_scores']['min']:.3f} - {stats['stability_scores']['max']:.3f}"""

        if "change_confidence" in stats:
            summary_text += f"""
Change Confidence:
  Mean: {stats['change_confidence']['mean']:.3f}
  Range: {stats['change_confidence']['min']:.3f} - {stats['change_confidence']['max']:.3f}"""

        if "areas" in stats:
            summary_text += f"""
Areas:
  Mean: {stats['areas']['mean']:.1f}
  Total: {stats['areas']['total']:,.0f} pixels"""

        axes[1, 2].text(
            0.05,
            0.95,
            summary_text,
            transform=axes[1, 2].transAxes,
            fontsize=10,
            verticalalignment="top",
            fontfamily="monospace",
        )
        axes[1, 2].set_xlim(0, 1)
        axes[1, 2].set_ylim(0, 1)
        axes[1, 2].axis("off")
        axes[1, 2].set_title("Summary Statistics", fontweight="bold")

        plt.tight_layout()
        plt.suptitle(
            "Comprehensive Change Detection Report",
            fontsize=16,
            fontweight="bold",
            y=0.98,
        )
        plt.savefig(output_path, dpi=150, bbox_inches="tight")
        plt.show()

        logger.info(f"Comprehensive report saved as '{output_path}'")

    def run_complete_analysis(
        self, image1_path, image2_path, output_dir="change_detection_results"
    ) -> Dict[str, Any]:
        """Run complete change detection analysis with all outputs and visualizations."""

        # Create output directory
        os.makedirs(output_dir, exist_ok=True)

        # Define output paths
        binary_path = os.path.join(output_dir, "binary_mask.tif")
        prob_path = os.path.join(output_dir, "probability_mask.tif")
        instance_path = os.path.join(output_dir, "instance_masks.tif")

        logger.info("Running complete change detection analysis...")

        # Run detection with all outputs
        results = self.detect_changes(
            image1_path,
            image2_path,
            output_path=binary_path,
            export_probability=True,
            probability_output_path=prob_path,
            export_instance_masks=True,
            instance_masks_output_path=instance_path,
            return_detailed_results=True,
            return_results=False,
        )

        logger.info("Creating visualizations...")

        # Create all visualizations
        self.visualize_results(image1_path, image2_path, binary_path, prob_path)

        self.create_split_comparison(
            image1_path,
            image2_path,
            binary_path,
            prob_path,
            output_path=os.path.join(output_dir, "split_comparison.png"),
        )

        scores_path = instance_path.replace(".tif", "_scores.tif")
        self.analyze_instances(
            instance_path,
            scores_path,
            os.path.join(output_dir, "instance_analysis.png"),
        )

        self.create_comprehensive_report(
            results, os.path.join(output_dir, "comprehensive_report.png")
        )

        logger.info(f"Complete analysis finished! Results saved to: {output_dir}")
        return results

    def _save_instance_segmentation_masks(
        self,
        change_masks,
        output_path,
        transform,
        crs,
        original_shape,
        target_size,
        valid_mask=None,
    ):
        """
        Save instance segmentation masks as a single GeoTIFF where each instance has a unique ID.

        Args:
            change_masks: Change detection masks (MaskData object)
            output_path (str): Output path for instance segmentation GeoTIFF
            transform: Rasterio transform
            crs: Coordinate reference system
            original_shape (tuple): Original image shape
            target_size (int): Processing target size
            valid_mask (np.ndarray, optional): Boolean mask of shape
                ``original_shape``, False where pixels are missing. Defaults to
                None (every pixel valid).
        """
        # Extract mask components
        mask_items = dict(change_masks.items())
        rles = mask_items.get("rles", [])

        # Create instance segmentation mask (each instance gets unique ID)
        instance_mask = np.zeros((target_size, target_size), dtype=np.uint16)

        # Process each mask and assign unique instance ID
        for instance_id, rle in enumerate(rles, start=1):
            if isinstance(rle, dict) and "size" in rle and "counts" in rle:
                try:
                    # Decode RLE to binary mask
                    size = rle["size"]
                    counts = rle["counts"]

                    mask = np.zeros(size[0] * size[1], dtype=np.uint8)
                    pos = 0
                    value = 0

                    for count in counts:
                        if pos + count <= len(mask):
                            if value == 1:
                                mask[pos : pos + count] = 1
                            pos += count
                            value = 1 - value
                        else:
                            break

                    # RLE is column-major, reshape and transpose
                    mask = mask.reshape(size).T
                    if mask.shape != (target_size, target_size):
                        continue

                    # Assign instance ID to this mask
                    instance_mask[mask.astype(bool)] = instance_id

                except (ValueError, IndexError, KeyError) as e:
                    logger.warning(f"Failed to process mask {instance_id}: {e}")
                    continue

        # Resize back to original shape if needed
        if original_shape != (target_size, target_size):
            instance_mask_resized = resize(
                instance_mask.astype(np.float32),
                original_shape,
                preserve_range=True,
                anti_aliasing=False,
                order=0,
            )
            instance_mask_final = np.round(instance_mask_resized).astype(np.uint16)
        else:
            instance_mask_final = instance_mask

        # Save as GeoTIFF
        with rasterio.open(
            output_path,
            "w",
            driver="GTiff",
            height=instance_mask_final.shape[0],
            width=instance_mask_final.shape[1],
            count=1,
            dtype=instance_mask_final.dtype,
            crs=crs,
            transform=transform,
            compress="lzw",
        ) as dst:
            dst.write(instance_mask_final, 1)
            _write_validity_mask(dst, valid_mask)

            # Add metadata
            dst.update_tags(
                description="Instance segmentation mask with unique IDs for each change object",
                total_instances=str(len(rles)),
                background_value="0",
                instance_range=f"1-{len(rles)}",
            )

        logger.info(
            f"Saved instance segmentation mask with {len(rles)} instances to {output_path}"
        )
        return len(rles)

    def _save_instance_scores_mask(
        self,
        change_masks,
        output_path,
        transform,
        crs,
        original_shape,
        target_size,
        valid_mask=None,
    ):
        """
        Save instance scores/probability mask as a GeoTIFF where each instance has its confidence score.

        Args:
            change_masks: Change detection masks (MaskData object)
            output_path (str): Output path for instance scores GeoTIFF
            transform: Rasterio transform
            crs: Coordinate reference system
            original_shape (tuple): Original image shape
            target_size (int): Processing target size
            valid_mask (np.ndarray, optional): Boolean mask of shape
                ``original_shape``, False where pixels are missing. Defaults to
                None (every pixel valid).
        """
        # Extract mask components
        mask_items = dict(change_masks.items())
        rles = mask_items.get("rles", [])
        iou_preds = mask_items.get("iou_preds", None)
        stability_scores = mask_items.get("stability_score", None)
        change_confidence = mask_items.get("change_confidence", None)

        # Convert tensors to numpy if needed
        if iou_preds is not None:
            iou_preds = iou_preds.detach().cpu().numpy()
        if stability_scores is not None:
            stability_scores = stability_scores.detach().cpu().numpy()
        if change_confidence is not None:
            change_confidence = change_confidence.detach().cpu().numpy()

        # Create instance scores mask
        scores_mask = np.zeros((target_size, target_size), dtype=np.float32)

        # Process each mask and assign confidence score
        for instance_id, rle in enumerate(rles):
            if isinstance(rle, dict) and "size" in rle and "counts" in rle:
                try:
                    # Decode RLE to binary mask
                    size = rle["size"]
                    counts = rle["counts"]

                    mask = np.zeros(size[0] * size[1], dtype=np.uint8)
                    pos = 0
                    value = 0

                    for count in counts:
                        if pos + count <= len(mask):
                            if value == 1:
                                mask[pos : pos + count] = 1
                            pos += count
                            value = 1 - value
                        else:
                            break

                    # RLE is column-major, reshape and transpose
                    mask = mask.reshape(size).T
                    if mask.shape != (target_size, target_size):
                        continue

                    # Calculate combined confidence score
                    confidence_score = 0.5  # Default
                    if iou_preds is not None and instance_id < len(iou_preds):
                        iou_score = float(iou_preds[instance_id])

                        if stability_scores is not None and instance_id < len(
                            stability_scores
                        ):
                            stability_score = float(stability_scores[instance_id])

                            if change_confidence is not None and instance_id < len(
                                change_confidence
                            ):
                                change_conf = float(change_confidence[instance_id])
                                change_conf_norm = _normalize_change_confidence(
                                    change_conf,
                                    self._get_change_confidence_threshold(),
                                )

                                # Weighted combination of scores
                                confidence_score = (
                                    0.35 * iou_score
                                    + 0.35 * stability_score
                                    + 0.3 * change_conf_norm
                                )
                            else:
                                confidence_score = 0.5 * (iou_score + stability_score)
                        else:
                            confidence_score = iou_score

                    # Assign confidence score to this mask
                    scores_mask[mask.astype(bool)] = confidence_score

                except (ValueError, IndexError, KeyError) as e:
                    logger.warning(
                        f"Failed to process scores for mask {instance_id}: {e}"
                    )
                    continue

        # Resize back to original shape if needed
        if original_shape != (target_size, target_size):
            scores_mask_resized = resize(
                scores_mask,
                original_shape,
                preserve_range=True,
                anti_aliasing=True,
                order=1,
            )
            scores_mask_final = np.clip(scores_mask_resized, 0.0, 1.0).astype(
                np.float32
            )
        else:
            scores_mask_final = scores_mask

        # Save as GeoTIFF
        with rasterio.open(
            output_path,
            "w",
            driver="GTiff",
            height=scores_mask_final.shape[0],
            width=scores_mask_final.shape[1],
            count=1,
            dtype=scores_mask_final.dtype,
            crs=crs,
            transform=transform,
            compress="lzw",
        ) as dst:
            dst.write(scores_mask_final, 1)
            _write_validity_mask(dst, valid_mask)

            # Add metadata
            dst.update_tags(
                description="Instance scores mask with confidence values for each change object",
                total_instances=str(len(rles)),
                background_value="0.0",
                score_range="0.0-1.0",
            )

        logger.info(
            f"Saved instance scores mask with {len(rles)} instances to {output_path}"
        )
        return len(rles)

    def _extract_detailed_results(
        self, change_masks, transform, crs, original_shape, target_size
    ):
        """
        Extract detailed results from change masks.

        Args:
            change_masks: Change detection masks (MaskData object)
            transform: Rasterio transform
            crs: Coordinate reference system
            original_shape (tuple): Original image shape
            target_size (int): Processing target size

        Returns:
            dict: Detailed results with mask information and statistics
        """
        # Extract mask components
        mask_items = dict(change_masks.items())
        rles = mask_items.get("rles", [])
        iou_preds = mask_items.get("iou_preds", None)
        stability_scores = mask_items.get("stability_score", None)
        change_confidence = mask_items.get("change_confidence", None)
        areas = mask_items.get("areas", None)
        boxes = mask_items.get("boxes", None)
        points = mask_items.get("points", None)

        # Convert tensors to numpy if needed
        if iou_preds is not None:
            iou_preds = iou_preds.detach().cpu().numpy()
        if stability_scores is not None:
            stability_scores = stability_scores.detach().cpu().numpy()
        if change_confidence is not None:
            change_confidence = change_confidence.detach().cpu().numpy()
        if areas is not None:
            areas = areas.detach().cpu().numpy()
        if boxes is not None:
            boxes = boxes.detach().cpu().numpy()
        if points is not None:
            points = points.detach().cpu().numpy()

        # Calculate statistics
        results = {
            "summary": {
                "total_masks": len(rles),
                "target_size": target_size,
                "original_shape": original_shape,
                "crs": str(crs),
                "transform": transform.to_gdal(),
            },
            "statistics": {},
            "masks": [],
        }

        # Calculate statistics for each metric
        if iou_preds is not None and len(iou_preds) > 0:
            results["statistics"]["iou_predictions"] = {
                "mean": float(np.mean(iou_preds)),
                "std": float(np.std(iou_preds)),
                "min": float(np.min(iou_preds)),
                "max": float(np.max(iou_preds)),
                "median": float(np.median(iou_preds)),
            }

        if stability_scores is not None and len(stability_scores) > 0:
            results["statistics"]["stability_scores"] = {
                "mean": float(np.mean(stability_scores)),
                "std": float(np.std(stability_scores)),
                "min": float(np.min(stability_scores)),
                "max": float(np.max(stability_scores)),
                "median": float(np.median(stability_scores)),
            }

        if change_confidence is not None and len(change_confidence) > 0:
            results["statistics"]["change_confidence"] = {
                "mean": float(np.mean(change_confidence)),
                "std": float(np.std(change_confidence)),
                "min": float(np.min(change_confidence)),
                "max": float(np.max(change_confidence)),
                "median": float(np.median(change_confidence)),
            }

        if areas is not None and len(areas) > 0:
            results["statistics"]["areas"] = {
                "mean": float(np.mean(areas)),
                "std": float(np.std(areas)),
                "min": float(np.min(areas)),
                "max": float(np.max(areas)),
                "median": float(np.median(areas)),
                "total": float(np.sum(areas)),
            }

        # Extract individual mask details
        for i in range(len(rles)):
            mask_info = {
                "mask_id": i,
                "iou_pred": (
                    float(iou_preds[i])
                    if iou_preds is not None and i < len(iou_preds)
                    else None
                ),
                "stability_score": (
                    float(stability_scores[i])
                    if stability_scores is not None and i < len(stability_scores)
                    else None
                ),
                "change_confidence": (
                    float(change_confidence[i])
                    if change_confidence is not None and i < len(change_confidence)
                    else None
                ),
                "area": int(areas[i]) if areas is not None and i < len(areas) else None,
                "bbox": (
                    boxes[i].tolist() if boxes is not None and i < len(boxes) else None
                ),
                "center_point": (
                    points[i].tolist()
                    if points is not None and i < len(points)
                    else None
                ),
            }

            # Calculate combined confidence score
            if all(
                v is not None
                for v in [
                    mask_info["iou_pred"],
                    mask_info["stability_score"],
                    mask_info["change_confidence"],
                ]
            ):
                conf_norm = _normalize_change_confidence(
                    mask_info["change_confidence"],
                    self._get_change_confidence_threshold(),
                )
                combined_score = (
                    0.3 * mask_info["iou_pred"]
                    + 0.3 * mask_info["stability_score"]
                    + 0.4 * conf_norm
                )
                mask_info["combined_confidence"] = float(combined_score)

            results["masks"].append(mask_info)

        # Sort masks by combined confidence if available
        if results["masks"] and "combined_confidence" in results["masks"][0]:
            results["masks"].sort(key=lambda x: x["combined_confidence"], reverse=True)

        return results


def download_checkpoint(
    model_type: str = "vit_h", checkpoint_dir: Optional[str] = None
) -> str:
    """Download the SAM model checkpoint.

    Args:
        model_type (str, optional): The model type. Can be one of ['vit_h', 'vit_l', 'vit_b'].
            Defaults to 'vit_h'. See https://bit.ly/3VrpxUh for more details.
        checkpoint_dir (str, optional): The checkpoint_dir directory. Defaults to None,
            which uses "~/.cache/torch/hub/checkpoints".
    """

    model_types = {
        "vit_h": {
            "name": "sam_vit_h_4b8939.pth",
            "url": "https://dl.fbaipublicfiles.com/segment_anything/sam_vit_h_4b8939.pth",
        },
        "vit_l": {
            "name": "sam_vit_l_0b3195.pth",
            "url": "https://dl.fbaipublicfiles.com/segment_anything/sam_vit_l_0b3195.pth",
        },
        "vit_b": {
            "name": "sam_vit_b_01ec64.pth",
            "url": "https://dl.fbaipublicfiles.com/segment_anything/sam_vit_b_01ec64.pth",
        },
    }

    if model_type not in model_types:
        raise ValueError(
            f"Invalid model_type: {model_type}. It must be one of {', '.join(model_types)}"
        )

    if checkpoint_dir is None:
        checkpoint_dir = os.environ.get(
            "TORCH_HOME", os.path.expanduser("~/.cache/torch/hub/checkpoints")
        )

    checkpoint = os.path.join(checkpoint_dir, model_types[model_type]["name"])
    if not os.path.exists(checkpoint):
        logger.info(f"Model checkpoint for {model_type} not found.")
        url = model_types[model_type]["url"]
        if isinstance(url, str):
            download_file(url, checkpoint)

    return checkpoint


# Available ChangeStar model variants
_import_config_lock = threading.Lock()

CHANGESTAR_MODELS = {
    "s0_s1c1_vitb": "s0_init_s1c1_changestar_vitb_1x256",
    "s0_s1c5_vitb": "s0_init_s1c5_changestar_vitb_1x256",
    "s0_s9c1_vitb": "s0_init_s9c1_changestar_vitb_1x256",
    "s0_xview2_s1c5_vitb": "s0_init_xView2_ft_s1c5_changestar_vitb_1x256",
    "s1_s1c1_vitb": "s1_init_s1c1_changestar_vitb_1x256",
    "s1_s1c1_vitl": "s1_init_s1c1_changestar_vitl_1x256",
    "s9_s9c1_vitb": "s9_init_s9c1_changestar_vitb_1x256",
}


def list_changestar_models() -> Dict[str, str]:
    """List available ChangeStar model variants.

    Returns:
        Dict[str, str]: A dictionary mapping short model names to their
            full function names in torchange.

    Example:
        >>> from geoai.change_detection import list_changestar_models
        >>> models = list_changestar_models()
        >>> for short_name, full_name in models.items():
        ...     print(f"{short_name}: {full_name}")
    """
    return dict(CHANGESTAR_MODELS)


# The ChangeStar encoder only accepts square inputs whose side is a multiple
# of this size.
CHANGESTAR_SIZE_STEP = 32


class ChangeStarDetection:
    """Change detection using ChangeStar models from the torchange package.

    ChangeStar is a building change detection model that uses Changen2
    pre-trained weights for zero-shot or fine-tuned building change detection.
    It takes two images (before/after) and outputs change maps and semantic
    segmentation maps.

    This class wraps the torchange ChangeStar models with GeoTIFF I/O
    support, tiled processing for large rasters, and vector output
    capabilities.

    Args:
        model_name (str): Short name of the ChangeStar model variant.
            Use :func:`list_changestar_models` to see available options.
            Defaults to ``"s1_s1c1_vitb"``.
        device (str or None): Device to use for inference (``"cuda"``,
            ``"cpu"``, or ``None`` for auto-detection). Defaults to ``None``.

    Raises:
        ImportError: If ``torchange`` or ``albumentations`` is not installed.
        ValueError: If an invalid ``model_name`` is provided.

    Example:
        >>> from geoai.change_detection import ChangeStarDetection
        >>> detector = ChangeStarDetection(model_name="s1_s1c1_vitb")
        >>> result = detector.predict("before.tif", "after.tif")
    """

    def __init__(
        self,
        model_name: str = "s1_s1c1_vitb",
        device: Optional[str] = None,
    ) -> None:
        self.model_name = model_name
        self.device = device
        self.model = None
        self._preprocess = None
        self._init_model()

    def _init_model(self):
        """Initialize the ChangeStar model and preprocessing pipeline."""
        _ensure_torch_jit_script()
        try:
            import torch
            from torchange.models import changen2
            import albumentations as A
            import albumentations.pytorch
        except ImportError as e:
            raise ImportError(
                "The 'torchange' and 'albumentations' packages are required "
                "for ChangeStar change detection. "
                "Please install them using: pip install torchange albumentations\n"
                f"Original error: {e}"
            ) from e

        if self.model_name not in CHANGESTAR_MODELS:
            raise ValueError(
                f"Invalid model_name: '{self.model_name}'. "
                f"Available models: {list(CHANGESTAR_MODELS.keys())}"
            )

        # Get the model constructor function
        func_name = CHANGESTAR_MODELS[self.model_name]
        model_fn = getattr(changen2, func_name)

        # Workaround for upstream bug in ever's import_config: when given an
        # absolute path without a .py extension, it splits on dots, which
        # breaks paths containing "python3.12" (split into "python3/12").
        # Fix by appending .py so import_config takes the direct-path branch.
        import ever as er

        _original_import_config = er.config.import_config

        def _patched_import_config(config_name_or_path, prefix="configs"):
            if (
                os.path.isabs(config_name_or_path)
                and not config_name_or_path.endswith((".py", ".pkl"))
                and os.path.isfile(config_name_or_path + ".py")
            ):
                config_name_or_path = config_name_or_path + ".py"
            return _original_import_config(config_name_or_path, prefix)

        with _import_config_lock:
            er.config.import_config = _patched_import_config
            try:
                self.model = model_fn()
            finally:
                er.config.import_config = _original_import_config
        self.model.eval()

        # Set device
        if self.device is None:
            try:
                import ever as er

                self._device = er.auto_device()
            except ImportError:
                self._device = torch.device(
                    "cuda" if torch.cuda.is_available() else "cpu"
                )
        else:
            self._device = torch.device(self.device)

        self.model = self.model.to(self._device)

        # Set up preprocessing
        self._preprocess = A.Compose(
            [A.Normalize(), A.pytorch.ToTensorV2()],
            additional_targets={"image2": "image"},
        )

    def _read_geotiff(
        self, path: str, window=None
    ) -> Tuple[np.ndarray, Any, Any, Tuple[int, int]]:
        """Read a GeoTIFF file and return image data with georeference info.

        Args:
            path (str): Path to the GeoTIFF file.
            window: Optional rasterio window for reading a subset.

        Returns:
            Tuple of (image_array, transform, crs, shape):
                - image_array: numpy array with shape (H, W, 3) in uint8.
                - transform: rasterio affine transform.
                - crs: coordinate reference system.
                - shape: original (height, width) of the read region.
        """
        with rasterio.open(path) as src:
            img_data, transform = _read_rgb_uint8(src, window=window)
            crs = src.crs
            shape = img_data.shape[:2]
            return img_data, transform, crs, shape

    def _read_and_align_images(
        self, image1_path: str, image2_path: str
    ) -> Tuple[np.ndarray, np.ndarray, Any, Any, Tuple[int, int]]:
        """Read and align two GeoTIFF images by their spatial overlap.

        Pixels that are NoData, NaN or transparent in either image are set to 0 in
        both images before inference.

        Args:
            image1_path (str): Path to the first (before) image.
            image2_path (str): Path to the second (after) image.

        Returns:
            Tuple of (img1, img2, transform, crs, shape):
                - img1: first image as (H, W, 3) uint8 array.
                - img2: second image as (H, W, 3) uint8 array.
                - transform: affine transform for the overlap area.
                - crs: coordinate reference system.
                - shape: (height, width) of the overlap area.

        Raises:
            ValueError: If the CRSs do not match or the images do not overlap.
        """
        return self._read_and_align_with_validity(image1_path, image2_path)[:5]

    def _read_and_align_with_validity(
        self, image1_path: str, image2_path: str
    ) -> Tuple[np.ndarray, np.ndarray, Any, Any, Tuple[int, int], Optional[np.ndarray]]:
        """Read and align two images and report which output pixels are compared.

        Args:
            image1_path (str): Path to the first (before) image.
            image2_path (str): Path to the second (after) image.

        Returns:
            Tuple of the five values of :meth:`_read_and_align_images`, followed
            by a boolean mask of the overlap area that is False where either
            image has no data, or None when every pixel is valid.

        Raises:
            ValueError: If the CRSs do not match or the images do not overlap.
        """
        with rasterio.open(image1_path) as src1, rasterio.open(image2_path) as src2:
            _validate_matching_crs(src1, src2)

            bounds1 = src1.bounds
            bounds2 = src2.bounds

            left = max(bounds1.left, bounds2.left)
            bottom = max(bounds1.bottom, bounds2.bottom)
            right = min(bounds1.right, bounds2.right)
            top = min(bounds1.top, bounds2.top)

            if left >= right or bottom >= top:
                raise ValueError("Images do not overlap")

            intersection_bounds = (left, bottom, right, top)

            window1 = from_bounds(*intersection_bounds, src1.transform)
            window2 = from_bounds(*intersection_bounds, src2.transform)

            raw1, transform, mask1 = _read_rgb_raw(src1, window1)
            raw2, _, mask2 = _read_rgb_raw(src2, window2)
            if raw1.size == 0 or raw2.size == 0:
                raise ValueError("Images do not overlap")
            crs = src1.crs

            own_mask2 = mask2
            mask1, mask2, _, _ = _combine_validity_masks(
                raw1.shape[:2], raw2.shape[:2], mask1, mask2
            )
            img1_data = _normalize_to_uint8(raw1, mask1)
            del raw1
            img2_data = _normalize_to_uint8(raw2, mask2)
            del raw2

            # Ensure same size by resizing img2 to match img1
            img2_data, mask2 = _resize_rgb_uint8(
                img2_data,
                img1_data.shape[:2],
                mask2,
                own_mask=own_mask2,
                anti_aliasing=True,
            )
            img1_data, img2_data = _apply_joint_validity(
                img1_data, img2_data, mask1, mask2
            )

            shape = img1_data.shape[:2]
            valid_mask = _compared_pixels(mask1, mask2, shape)
            return img1_data, img2_data, transform, crs, shape, valid_mask

    def _preprocess_pair(self, img1: np.ndarray, img2: np.ndarray):
        """Preprocess a pair of images for model input.

        Args:
            img1 (np.ndarray): First image as (H, W, 3) uint8 array.
            img2 (np.ndarray): Second image as (H, W, 3) uint8 array.

        Returns:
            torch.Tensor: Concatenated and normalized tensor of shape
                (1, 6, H, W).
        """
        import torch

        data = self._preprocess(image=img1, image2=img2)
        img = torch.cat([data["image"], data["image2"]], dim=0)  # (6, H, W)
        return img.unsqueeze(0)  # (1, 6, H, W)

    def _predict_tile(self, img1: np.ndarray, img2: np.ndarray) -> Dict[str, Any]:
        """Run model inference on a single tile pair.

        Args:
            img1 (np.ndarray): First image tile as (H, W, 3) uint8 array.
            img2 (np.ndarray): Second image tile as (H, W, 3) uint8 array.

        Returns:
            Dict[str, Any]: Dictionary with keys:
                - ``"change_map"``: binary change map as (H, W) uint8 array.
                - ``"change_prob"``: change probability as (H, W) float32 array.
                - ``"t1_semantic"``: semantic segmentation for t1 as
                  (H, W) uint8 array.
                - ``"t2_semantic"``: semantic segmentation for t2 as
                  (H, W) uint8 array.
                - ``"t1_semantic_prob"``: semantic probability for t1 as
                  (H, W) float32 array.
                - ``"t2_semantic_prob"``: semantic probability for t2 as
                  (H, W) float32 array.
        """
        import torch

        input_tensor = self._preprocess_pair(img1, img2)
        input_tensor = input_tensor.to(self._device)

        with torch.no_grad():
            prediction = self.model(input_tensor)

        # Move all tensors to CPU
        prediction = {
            k: v.detach().cpu() if isinstance(v, torch.Tensor) else v
            for k, v in prediction.items()
        }

        # The model already applies logit_to_prob_() during inference,
        # so outputs are probabilities — do NOT apply sigmoid/softmax again.

        # Extract change prediction (always single-channel)
        change_prob = prediction["change_prediction"].squeeze(0)  # (1, H, W)
        change_prob = change_prob.squeeze(0).numpy()  # (H, W)
        change_map = (change_prob > 0.5).astype(np.uint8)

        # Extract semantic predictions (may be single or multi-class)
        t1_probs = prediction["t1_semantic_prediction"].squeeze(0)  # (C, H, W)
        t2_probs = prediction["t2_semantic_prediction"].squeeze(0)  # (C, H, W)

        num_classes = t1_probs.shape[0]

        if num_classes == 1:
            # Binary: squeeze class dim → (H, W)
            t1_sem_prob = t1_probs.squeeze(0).numpy()
            t2_sem_prob = t2_probs.squeeze(0).numpy()
            t1_semantic = (t1_sem_prob > 0.5).astype(np.uint8)
            t2_semantic = (t2_sem_prob > 0.5).astype(np.uint8)
        else:
            # Multi-class: argmax for labels
            t1_sem_prob = t1_probs.numpy()  # (C, H, W)
            t2_sem_prob = t2_probs.numpy()  # (C, H, W)
            t1_semantic = np.argmax(t1_sem_prob, axis=0).astype(np.uint8)  # (H, W)
            t2_semantic = np.argmax(t2_sem_prob, axis=0).astype(np.uint8)  # (H, W)

        return {
            "change_map": change_map,
            "change_prob": change_prob.astype(np.float32),
            "t1_semantic": t1_semantic,
            "t2_semantic": t2_semantic,
            "t1_semantic_prob": t1_sem_prob.astype(np.float32),
            "t2_semantic_prob": t2_sem_prob.astype(np.float32),
            "num_semantic_classes": num_classes,
        }

    def predict(
        self,
        image1_path: str,
        image2_path: str,
        output_change: Optional[str] = None,
        output_t1_semantic: Optional[str] = None,
        output_t2_semantic: Optional[str] = None,
        output_vector: Optional[str] = None,
        tile_size: int = 1024,
        overlap: int = 64,
        threshold: float = 0.5,
        **kwargs: Any,
    ) -> Dict[str, np.ndarray]:
        """Run change detection on two GeoTIFF images.

        Supports tiled processing for large rasters. When the image is
        larger than ``tile_size``, it is split into overlapping tiles,
        each tile is processed independently, and results are stitched
        back together.

        Pixels with no data in either image are marked as missing in the
        saved rasters with an internal mask band and left out of the change
        polygons. The stored values and the returned arrays are not masked.

        Args:
            image1_path (str): Path to the first (before) GeoTIFF image.
            image2_path (str): Path to the second (after) GeoTIFF image.
            output_change (str or None): Path to save the binary change
                mask as a GeoTIFF. Defaults to ``None``.
            output_t1_semantic (str or None): Path to save the t1 semantic
                segmentation as a GeoTIFF. Defaults to ``None``.
            output_t2_semantic (str or None): Path to save the t2 semantic
                segmentation as a GeoTIFF. Defaults to ``None``.
            output_vector (str or None): Path to save change polygons as
                a vector file (e.g., GeoJSON, GPKG). Defaults to ``None``.
            tile_size (int): Size of tiles for processing large images. Must
                be a multiple of 32. Defaults to ``1024``.
            overlap (int): Overlap between tiles in pixels. Defaults to
                ``64``.
            threshold (float): Probability threshold for binary change map.
                Defaults to ``0.5``.
            **kwargs: Additional keyword arguments (currently unused).

        Returns:
            Dict[str, np.ndarray]: Dictionary with keys:
                - ``"change_map"``: binary change map as (H, W) uint8 array.
                - ``"change_prob"``: change probability as (H, W)
                  float32 array.
                - ``"t1_semantic"``: semantic segmentation for t1 as
                  (H, W) uint8 array.
                - ``"t2_semantic"``: semantic segmentation for t2 as
                  (H, W) uint8 array.
                - ``"t1_semantic_prob"``: semantic probability for t1 as
                  (H, W) float32 array.
                - ``"t2_semantic_prob"``: semantic probability for t2 as
                  (H, W) float32 array.

        Example:
            >>> detector = ChangeStarDetection(model_name="s1_s1c1_vitb")
            >>> result = detector.predict(
            ...     "before.tif",
            ...     "after.tif",
            ...     output_change="change_map.tif",
            ...     output_vector="changes.gpkg",
            ... )
        """
        # Read and align images
        img1, img2, transform, crs, shape, valid_mask = (
            self._read_and_align_with_validity(image1_path, image2_path)
        )
        h, w = shape

        # Decide whether to use tiled processing
        if h <= tile_size and w <= tile_size:
            result = self._predict_single_tile(img1, img2)
        else:
            result = self._predict_tiled(
                img1, img2, tile_size=tile_size, overlap=overlap
            )

        # Apply threshold for change map (always binary)
        result["change_map"] = (result["change_prob"] > threshold).astype(np.uint8)

        # Semantic maps: multi-class uses argmax (already computed), binary uses threshold
        num_classes = result.get("num_semantic_classes", 1)
        if num_classes == 1:
            result["t1_semantic"] = (result["t1_semantic_prob"] > threshold).astype(
                np.uint8
            )
            result["t2_semantic"] = (result["t2_semantic_prob"] > threshold).astype(
                np.uint8
            )

        # Save outputs
        if output_change:
            self._save_raster(
                result["change_map"],
                output_change,
                transform,
                crs,
                dtype=np.uint8,
                valid_mask=valid_mask,
            )

        if output_t1_semantic:
            self._save_raster(
                result["t1_semantic"],
                output_t1_semantic,
                transform,
                crs,
                dtype=np.uint8,
                valid_mask=valid_mask,
            )

        if output_t2_semantic:
            self._save_raster(
                result["t2_semantic"],
                output_t2_semantic,
                transform,
                crs,
                dtype=np.uint8,
                valid_mask=valid_mask,
            )

        if output_vector:
            self._save_vector(
                result["change_map"],
                output_vector,
                transform,
                crs,
                valid_mask=valid_mask,
            )

        return result

    def _predict_single_tile(
        self, img1: np.ndarray, img2: np.ndarray
    ) -> Dict[str, Any]:
        """Run an image that fits in one tile, padding it to a valid input.

        The encoder only accepts square inputs whose side is a multiple of
        ``CHANGESTAR_SIZE_STEP``, so the image is padded to the smallest such
        square and the outputs are cropped back to the image size.

        Args:
            img1 (np.ndarray): First image as (H, W, 3) uint8 array.
            img2 (np.ndarray): Second image as (H, W, 3) uint8 array.

        Returns:
            Dict[str, Any]: The same keys as :meth:`_predict_tile`, with
            arrays of the image size.
        """
        h, w = img1.shape[:2]
        side = -(-max(h, w) // CHANGESTAR_SIZE_STEP) * CHANGESTAR_SIZE_STEP
        if h == w == side:
            return self._predict_tile(img1, img2)

        padding = ((0, side - h), (0, side - w), (0, 0))
        result = self._predict_tile(
            np.pad(img1, padding, mode="reflect"),
            np.pad(img2, padding, mode="reflect"),
        )
        return {
            key: value[..., :h, :w] if isinstance(value, np.ndarray) else value
            for key, value in result.items()
        }

    def _predict_tiled(
        self,
        img1: np.ndarray,
        img2: np.ndarray,
        tile_size: int = 1024,
        overlap: int = 64,
    ) -> Dict[str, np.ndarray]:
        """Process large images in overlapping tiles and merge results.

        Args:
            img1 (np.ndarray): First image as (H, W, 3) uint8 array.
            img2 (np.ndarray): Second image as (H, W, 3) uint8 array.
            tile_size (int): Size of each tile. Must be a multiple of 32.
                Defaults to ``1024``.
            overlap (int): Number of pixels to overlap between tiles.
                Defaults to ``64``.

        Returns:
            Dict[str, np.ndarray]: Merged prediction results.
        """
        if tile_size <= 0 or overlap < 0 or overlap >= tile_size:
            raise ValueError(
                f"Invalid tiling parameters: requires tile_size > 0 and "
                f"0 <= overlap < tile_size, got tile_size={tile_size}, "
                f"overlap={overlap}."
            )
        if tile_size % CHANGESTAR_SIZE_STEP != 0:
            raise ValueError(
                f"tile_size must be a multiple of {CHANGESTAR_SIZE_STEP} for "
                f"ChangeStar, got {tile_size}."
            )

        h, w = img1.shape[:2]
        stride = tile_size - overlap

        # Precompute deduplicated tile ranges so boundary tiles are not run redundantly
        y_ranges = list(
            dict.fromkeys(
                (max(0, min(y + tile_size, h) - tile_size), min(y + tile_size, h))
                for y in range(0, h, stride)
            )
        )
        x_ranges = list(
            dict.fromkeys(
                (max(0, min(x + tile_size, w) - tile_size), min(x + tile_size, w))
                for x in range(0, w, stride)
            )
        )

        # Initialize output arrays (semantic arrays may be multi-class)
        change_prob = np.zeros((h, w), dtype=np.float32)
        count = np.zeros((h, w), dtype=np.float32)
        t1_sem_prob = None  # initialized on first tile
        t2_sem_prob = None
        num_classes = 1

        # Process tiles
        for y_start, y_end in y_ranges:
            for x_start, x_end in x_ranges:

                tile1 = img1[y_start:y_end, x_start:x_end]
                tile2 = img2[y_start:y_end, x_start:x_end]

                # Skip empty tiles
                if tile1.max() == 0 and tile2.max() == 0:
                    continue

                # Pad if needed
                th, tw = tile1.shape[:2]
                if th < tile_size or tw < tile_size:
                    pad_h = tile_size - th
                    pad_w = tile_size - tw
                    tile1 = np.pad(
                        tile1,
                        ((0, pad_h), (0, pad_w), (0, 0)),
                        mode="reflect",
                    )
                    tile2 = np.pad(
                        tile2,
                        ((0, pad_h), (0, pad_w), (0, 0)),
                        mode="reflect",
                    )

                tile_result = self._predict_tile(tile1, tile2)
                num_classes = tile_result.get("num_semantic_classes", 1)

                # Lazy-init semantic accumulators on first tile
                if t1_sem_prob is None:
                    if num_classes > 1:
                        t1_sem_prob = np.zeros((num_classes, h, w), dtype=np.float32)
                        t2_sem_prob = np.zeros((num_classes, h, w), dtype=np.float32)
                    else:
                        t1_sem_prob = np.zeros((h, w), dtype=np.float32)
                        t2_sem_prob = np.zeros((h, w), dtype=np.float32)

                # Crop padding if applied
                tile_change = tile_result["change_prob"][:th, :tw]

                # Accumulate change
                change_prob[y_start:y_end, x_start:x_end] += tile_change
                count[y_start:y_end, x_start:x_end] += 1

                # Accumulate semantic probabilities
                if num_classes > 1:
                    tile_t1 = tile_result["t1_semantic_prob"][:, :th, :tw]
                    tile_t2 = tile_result["t2_semantic_prob"][:, :th, :tw]
                    t1_sem_prob[:, y_start:y_end, x_start:x_end] += tile_t1
                    t2_sem_prob[:, y_start:y_end, x_start:x_end] += tile_t2
                else:
                    tile_t1 = tile_result["t1_semantic_prob"][:th, :tw]
                    tile_t2 = tile_result["t2_semantic_prob"][:th, :tw]
                    t1_sem_prob[y_start:y_end, x_start:x_end] += tile_t1
                    t2_sem_prob[y_start:y_end, x_start:x_end] += tile_t2

        # Handle case where no tiles were processed
        if t1_sem_prob is None:
            t1_sem_prob = np.zeros((h, w), dtype=np.float32)
            t2_sem_prob = np.zeros((h, w), dtype=np.float32)

        # Average overlapping regions
        mask = count > 0
        change_prob[mask] /= count[mask]
        if num_classes > 1:
            for c in range(num_classes):
                t1_sem_prob[c][mask] /= count[mask]
                t2_sem_prob[c][mask] /= count[mask]
            t1_semantic = np.argmax(t1_sem_prob, axis=0).astype(np.uint8)
            t2_semantic = np.argmax(t2_sem_prob, axis=0).astype(np.uint8)
        else:
            t1_sem_prob[mask] /= count[mask]
            t2_sem_prob[mask] /= count[mask]
            t1_semantic = (t1_sem_prob > 0.5).astype(np.uint8)
            t2_semantic = (t2_sem_prob > 0.5).astype(np.uint8)

        return {
            "change_map": (change_prob > 0.5).astype(np.uint8),
            "change_prob": change_prob,
            "t1_semantic": t1_semantic,
            "t2_semantic": t2_semantic,
            "t1_semantic_prob": t1_sem_prob,
            "t2_semantic_prob": t2_sem_prob,
            "num_semantic_classes": num_classes,
        }

    def _save_raster(
        self,
        data: np.ndarray,
        output_path: str,
        transform: Any,
        crs: Any,
        dtype=np.uint8,
        valid_mask: Optional[np.ndarray] = None,
    ) -> None:
        """Save a 2D array as a GeoTIFF.

        Args:
            data (np.ndarray): 2D array to save.
            output_path (str): Path for the output GeoTIFF.
            transform: Rasterio affine transform.
            crs: Coordinate reference system.
            dtype: Output data type. Defaults to ``np.uint8``.
            valid_mask (np.ndarray, optional): Boolean (H, W) mask, False where
                pixels are missing. Defaults to None (every pixel valid).
        """
        os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)

        with rasterio.open(
            output_path,
            "w",
            driver="GTiff",
            height=data.shape[0],
            width=data.shape[1],
            count=1,
            dtype=dtype,
            crs=crs,
            transform=transform,
            compress="lzw",
        ) as dst:
            dst.write(data.astype(dtype), 1)
            _write_validity_mask(dst, valid_mask)

    def _save_vector(
        self,
        change_map: np.ndarray,
        output_path: str,
        transform: Any,
        crs: Any,
        valid_mask: Optional[np.ndarray] = None,
    ) -> None:
        """Convert a binary change map to vector polygons and save.

        Args:
            change_map (np.ndarray): Binary change map as (H, W) uint8.
            output_path (str): Path for the output vector file
                (GeoJSON, GPKG, etc.).
            transform: Rasterio affine transform.
            crs: Coordinate reference system.
            valid_mask (np.ndarray, optional): Boolean (H, W) mask, False where
                pixels are missing and must not be part of a polygon. Defaults
                to None (every pixel valid).
        """
        try:
            import geopandas as gpd
            from rasterio.features import shapes
            from shapely.geometry import shape as shapely_shape
        except ImportError as e:
            logger.warning(
                f"Cannot save vector output. "
                f"Missing dependency: {e}. "
                f"Install geopandas and shapely."
            )
            return

        os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)

        # Extract polygons from the binary mask
        mask = change_map.astype(np.uint8)
        geometries = []
        values = []

        for geom, val in shapes(mask, mask=valid_mask, transform=transform):
            if val == 1:  # Only keep change regions
                geometries.append(shapely_shape(geom))
                values.append(int(val))

        if not geometries:
            logger.info("No change polygons found.")
            return

        gdf = gpd.GeoDataFrame(
            {"change": values},
            geometry=geometries,
            crs=crs,
        )

        # Determine driver from extension
        ext = os.path.splitext(output_path)[1].lower()
        driver_map = {
            ".geojson": "GeoJSON",
            ".json": "GeoJSON",
            ".gpkg": "GPKG",
            ".shp": "ESRI Shapefile",
        }
        driver = driver_map.get(ext, "GPKG")

        gdf.to_file(output_path, driver=driver)

    def visualize(
        self,
        image1_path: str,
        image2_path: str,
        result: Optional[Dict[str, np.ndarray]] = None,
        figsize: Tuple[int, int] = (20, 5),
        title1: str = "Before (T1)",
        title2: str = "After (T2)",
        **kwargs: Any,
    ) -> plt.Figure:
        """Visualize change detection results.

        Shows the before image, after image, change map, and optionally
        the semantic segmentation maps side by side.

        Args:
            image1_path (str): Path to the first (before) image.
            image2_path (str): Path to the second (after) image.
            result (Dict or None): Pre-computed prediction result from
                :meth:`predict`. If ``None``, prediction is run first.
                Defaults to ``None``.
            figsize (Tuple[int, int]): Figure size. Defaults to
                ``(20, 5)``.
            title1 (str): Title for the before image. Defaults to
                ``"Before (T1)"``.
            title2 (str): Title for the after image. Defaults to
                ``"After (T2)"``.
            **kwargs: Additional keyword arguments passed to
                :meth:`predict`.

        Returns:
            matplotlib.figure.Figure: The figure object.

        Example:
            >>> detector = ChangeStarDetection()
            >>> fig = detector.visualize("before.tif", "after.tif")
        """
        if result is None:
            result = self.predict(image1_path, image2_path, **kwargs)

        img1, img2, _, _, _ = self._read_and_align_images(image1_path, image2_path)

        num_classes = result.get("num_semantic_classes", 1)
        sem_cmap = "gray" if num_classes == 1 else "tab10"
        sem_label = "Buildings" if num_classes == 1 else "Semantic"

        fig, axes = plt.subplots(2, 3, figsize=figsize)

        # Row 1: T1 image, T2 image
        axes[0, 0].imshow(img1)
        axes[0, 0].set_title(title1)
        axes[0, 0].axis("off")

        axes[0, 1].imshow(img2)
        axes[0, 1].set_title(title2)
        axes[0, 1].axis("off")

        fig.delaxes(axes[0, 2])

        # Row 2: T1 semantic, T2 semantic, Change Map
        axes[1, 0].imshow(result["t1_semantic"], cmap=sem_cmap)
        axes[1, 0].set_title(f"T1 {sem_label}")
        axes[1, 0].axis("off")

        axes[1, 1].imshow(result["t2_semantic"], cmap=sem_cmap)
        axes[1, 1].set_title(f"T2 {sem_label}")
        axes[1, 1].axis("off")

        axes[1, 2].imshow(result["change_map"], cmap="gray")
        axes[1, 2].set_title("Change Map")
        axes[1, 2].axis("off")

        plt.tight_layout()
        return fig

    def visualize_overlay(
        self,
        image1_path: str,
        image2_path: str,
        result: Optional[Dict[str, np.ndarray]] = None,
        figsize: Tuple[int, int] = (15, 5),
        alpha: float = 0.4,
        title1: str = "Before (T1)",
        title2: str = "After (T2)",
        **kwargs: Any,
    ) -> plt.Figure:
        """Visualize results with change map overlaid on the images.

        Args:
            image1_path (str): Path to the first (before) image.
            image2_path (str): Path to the second (after) image.
            result (Dict or None): Pre-computed prediction result from
                :meth:`predict`. If ``None``, prediction is run first.
                Defaults to ``None``.
            figsize (Tuple[int, int]): Figure size. Defaults to
                ``(15, 5)``.
            alpha (float): Transparency for the overlay. Defaults to
                ``0.4``.
            title1 (str): Title for the before image. Defaults to
                ``"Before (T1)"``.
            title2 (str): Title for the after image. Defaults to
                ``"After (T2)"``.
            **kwargs: Additional keyword arguments passed to
                :meth:`predict`.

        Returns:
            matplotlib.figure.Figure: The figure object.

        Example:
            >>> detector = ChangeStarDetection()
            >>> fig = detector.visualize_overlay("before.tif", "after.tif")
        """
        if result is None:
            result = self.predict(image1_path, image2_path, **kwargs)

        img1, img2, _, _, _ = self._read_and_align_images(image1_path, image2_path)

        fig, axes = plt.subplots(1, 3, figsize=figsize)

        # Before image with T1 semantic overlay
        num_classes = result.get("num_semantic_classes", 1)
        axes[0].imshow(img1)
        change_overlay_t1 = np.zeros((*result["t1_semantic"].shape, 4))
        change_overlay_t1[result["t1_semantic"] > 0] = [0, 0, 1, alpha]
        axes[0].imshow(change_overlay_t1)
        sem_label = "Buildings" if num_classes == 1 else "Semantic"
        axes[0].set_title(f"{title1}\n(Blue = {sem_label})")
        axes[0].axis("off")

        # After image with T2 semantic overlay
        axes[1].imshow(img2)
        change_overlay_t2 = np.zeros((*result["t2_semantic"].shape, 4))
        change_overlay_t2[result["t2_semantic"] > 0] = [0, 0, 1, alpha]
        axes[1].imshow(change_overlay_t2)
        axes[1].set_title(f"{title2}\n(Blue = {sem_label})")
        axes[1].axis("off")

        # After image with change overlay
        axes[2].imshow(img2)
        change_overlay = np.zeros((*result["change_map"].shape, 4))
        change_overlay[result["change_map"] == 1] = [1, 0, 0, alpha]
        axes[2].imshow(change_overlay)
        axes[2].set_title("Change Detection\n(Red = Change)")
        axes[2].axis("off")

        plt.tight_layout()
        return fig


def changestar_detect(
    image1_path: str,
    image2_path: str,
    model_name: str = "s1_s1c1_vitb",
    output_change: Optional[str] = None,
    output_t1_semantic: Optional[str] = None,
    output_t2_semantic: Optional[str] = None,
    output_vector: Optional[str] = None,
    tile_size: int = 1024,
    overlap: int = 64,
    threshold: float = 0.5,
    device: Optional[str] = None,
    **kwargs: Any,
) -> Dict[str, np.ndarray]:
    """Convenience function for ChangeStar building change detection.

    Creates a :class:`ChangeStarDetection` instance and runs prediction
    in one step. For repeated use, instantiate :class:`ChangeStarDetection`
    directly to avoid reloading the model.

    Args:
        image1_path (str): Path to the first (before) GeoTIFF image.
        image2_path (str): Path to the second (after) GeoTIFF image.
        model_name (str): Short name of the ChangeStar model variant.
            Use :func:`list_changestar_models` to see options.
            Defaults to ``"s1_s1c1_vitb"``.
        output_change (str or None): Path to save the binary change mask
            as a GeoTIFF. Defaults to ``None``.
        output_t1_semantic (str or None): Path to save the t1 semantic
            segmentation as a GeoTIFF. Defaults to ``None``.
        output_t2_semantic (str or None): Path to save the t2 semantic
            segmentation as a GeoTIFF. Defaults to ``None``.
        output_vector (str or None): Path to save change polygons as a
            vector file. Defaults to ``None``.
        tile_size (int): Size of tiles for processing large images. Must be
            a multiple of 32. Defaults to ``1024``.
        overlap (int): Overlap between tiles in pixels. Defaults to
            ``64``.
        threshold (float): Probability threshold for binary change map.
            Defaults to ``0.5``.
        device (str or None): Device for inference. Defaults to ``None``
            (auto-detect).
        **kwargs: Additional keyword arguments passed to
            :meth:`ChangeStarDetection.predict`.

    Returns:
        Dict[str, np.ndarray]: Dictionary with prediction results.

    Example:
        >>> from geoai import changestar_detect
        >>> result = changestar_detect(
        ...     "before.tif",
        ...     "after.tif",
        ...     output_change="change_map.tif",
        ...     output_vector="changes.gpkg",
        ... )
    """
    detector = ChangeStarDetection(model_name=model_name, device=device)
    return detector.predict(
        image1_path,
        image2_path,
        output_change=output_change,
        output_t1_semantic=output_t1_semantic,
        output_t2_semantic=output_t2_semantic,
        output_vector=output_vector,
        tile_size=tile_size,
        overlap=overlap,
        threshold=threshold,
        **kwargs,
    )


def _compute_embedding_change_threshold(
    valid_values: np.ndarray,
    threshold: Optional[float],
    threshold_method: str,
    percentile: float = 95.0,
    std_factor: float = 2.0,
) -> float:
    """Resolve explicit or automatic change threshold from valid change values."""
    if threshold is not None:
        return float(threshold)

    method = threshold_method.lower()
    if method not in ("otsu", "percentile", "mean_std"):
        raise ValueError(
            f"Unknown threshold_method '{threshold_method}'. "
            "Expected one of: 'otsu', 'percentile', 'mean_std'."
        )

    if valid_values.size == 0:
        return 0.0

    val_min = float(np.min(valid_values))
    val_max = float(np.max(valid_values))
    if val_min == val_max:
        return float(np.nextafter(np.float32(val_min), np.float32(np.inf)))

    if method == "otsu":
        from skimage.filters import threshold_otsu

        return float(threshold_otsu(valid_values))
    if method == "percentile":
        return float(np.percentile(valid_values, percentile))
    return float(np.mean(valid_values) + std_factor * np.std(valid_values))


def embedding_change_detection(
    embedding_t1: Union[str, os.PathLike, np.ndarray],
    embedding_t2: Union[str, os.PathLike, np.ndarray],
    output_path: Optional[str] = None,
    metric: str = "cosine",
    threshold: Optional[float] = None,
    threshold_method: str = "otsu",
    mask_output_path: Optional[str] = None,
    vector_output_path: Optional[str] = None,
    min_area: float = 0.0,
    nodata: Optional[float] = None,
    percentile: float = 95.0,
    std_factor: float = 2.0,
) -> Dict[str, Any]:
    """Detect changes between two multi-temporal geospatial embedding rasters or arrays.

    Supports multi-band GeoTIFF file paths (automatically aligning ``embedding_t2``
    onto ``embedding_t1``'s grid and CRS via ``rasterio.warp.reproject`` when
    transforms, shapes, or CRSs differ) as well as in-memory ``(D, H, W)``
    NumPy arrays.

    Args:
        embedding_t1: Path to T1 embedding GeoTIFF or ``(D, H, W)`` NumPy array.
        embedding_t2: Path to T2 embedding GeoTIFF or ``(D, H, W)`` NumPy array.
        output_path: Optional GeoTIFF path for the continuous change magnitude map.
        metric: Distance metric between T1 and T2 embeddings. One of:
            - ``"cosine"``: ``1 - cos_sim`` in ``[0, 2]`` (default)
            - ``"l2"``: Euclidean distance
            - ``"l1"``: Manhattan distance
            - ``"angular"``: ``arccos(cos_sim) / pi`` in ``[0, 1]``
        threshold: Explicit numeric threshold for binary change mask. When
            ``None``, computed automatically via ``threshold_method``.
        threshold_method: Automatic thresholding method when ``threshold`` is
            None: ``"otsu"`` (default), ``"percentile"``, or ``"mean_std"``.
        mask_output_path: Optional GeoTIFF path for the binary uint8 change mask.
            Invalid pixels are stored as 0 and marked as missing with an
            internal mask band.
        vector_output_path: Optional vector file path (GeoJSON, GeoPackage,
            Shapefile, or GeoParquet) for polygonized change regions.
        min_area: Minimum polygon area (in CRS units) kept during vectorization.
        nodata: Optional nodata value masked out across both T1 and T2.
        percentile: Percentile used when ``threshold_method="percentile"``.
        std_factor: Standard deviation multiplier used when
            ``threshold_method="mean_std"``.

    Returns:
        Dictionary containing:
            - ``"change_map"``: 2D float32 array of continuous change magnitude
              (NaN at invalid/nodata pixels)
            - ``"binary_mask"``: 2D uint8 array (1 = changed, 0 = unchanged/invalid)
            - ``"threshold"``: numeric threshold applied
            - ``"metric"``: normalized metric name
            - ``"stats"``: dict with ``mean``, ``std``, ``min``, ``max``,
              ``changed_fraction``, ``valid_pixels``, and ``changed_pixels``
            - ``"output_path"``: continuous GeoTIFF path (or None)
            - ``"mask_output_path"``: binary mask GeoTIFF path (or None)
            - ``"vector_output_path"``: vector output path (or None)
            - ``"gdf"``: GeoDataFrame of change polygons (when vectorized, else None)
    """
    metric_key = metric.lower()
    if metric_key not in ("cosine", "l2", "l1", "angular"):
        raise ValueError(
            f"Unknown metric '{metric}'. Expected one of: 'cosine', 'l2', 'l1', 'angular'."
        )

    is_path_1 = isinstance(embedding_t1, (str, os.PathLike))
    is_path_2 = isinstance(embedding_t2, (str, os.PathLike))
    if is_path_1 != is_path_2:
        raise TypeError(
            "embedding_t1 and embedding_t2 must both be file paths or both be NumPy arrays."
        )

    crs = None
    transform = None
    nodata1 = nodata
    nodata2 = nodata

    if is_path_1:
        from rasterio.warp import Resampling, reproject

        with rasterio.open(embedding_t1) as src1:
            arr1 = src1.read().astype(np.float32)
            crs = src1.crs
            transform = src1.transform
            if nodata1 is None:
                nodata1 = src1.nodata
            t1_count, t1_height, t1_width = src1.count, src1.height, src1.width

        with rasterio.open(embedding_t2) as src2:
            if src2.count != t1_count:
                raise ValueError(
                    f"Embedding band count mismatch: T1 has {t1_count} bands, "
                    f"T2 has {src2.count} bands."
                )
            if nodata2 is None:
                nodata2 = src2.nodata

            needs_align = (
                src2.crs != crs
                or src2.transform != transform
                or src2.height != t1_height
                or src2.width != t1_width
            )
            if needs_align:
                if crs is None or src2.crs is None:
                    raise ValueError(
                        "Cannot align T2 raster to T1 grid because one or both "
                        "rasters lack a CRS."
                    )
                src2_data = src2.read().astype(np.float32)
                invalid_src2 = ~np.all(np.isfinite(src2_data), axis=0)
                if nodata2 is not None and not np.isnan(nodata2):
                    invalid_src2 |= np.any(src2_data == nodata2, axis=0)
                src2_data[:, invalid_src2] = np.nan
                arr2 = np.full(
                    (t1_count, t1_height, t1_width), np.nan, dtype=np.float32
                )
                reproject(
                    source=src2_data,
                    destination=arr2,
                    src_transform=src2.transform,
                    src_crs=src2.crs,
                    src_nodata=np.nan,
                    dst_transform=transform,
                    dst_crs=crs,
                    dst_nodata=np.nan,
                    resampling=Resampling.bilinear,
                )
                nodata2 = np.nan
            else:
                arr2 = src2.read().astype(np.float32)
    else:
        arr1 = np.asarray(embedding_t1, dtype=np.float32)
        arr2 = np.asarray(embedding_t2, dtype=np.float32)
        if arr1.ndim == 2:
            arr1 = arr1[np.newaxis, :, :]
        if arr2.ndim == 2:
            arr2 = arr2[np.newaxis, :, :]
        if arr1.ndim != 3 or arr2.ndim != 3:
            raise ValueError(
                f"Expected 3D (D, H, W) arrays, got shapes {arr1.shape} and {arr2.shape}."
            )
        if arr1.shape != arr2.shape:
            raise ValueError(
                f"Embedding array shape mismatch: {arr1.shape} vs {arr2.shape}."
            )

    _, height, width = arr1.shape

    valid_mask = np.all(np.isfinite(arr1), axis=0) & np.all(np.isfinite(arr2), axis=0)
    if nodata1 is not None and not np.isnan(nodata1):
        valid_mask &= ~np.any(arr1 == nodata1, axis=0)
    if nodata2 is not None and not np.isnan(nodata2):
        valid_mask &= ~np.any(arr2 == nodata2, axis=0)

    safe_a1 = np.where(valid_mask[np.newaxis, :, :], arr1, 0.0)
    safe_a2 = np.where(valid_mask[np.newaxis, :, :], arr2, 0.0)

    if metric_key in ("cosine", "angular"):
        a1_64 = safe_a1.astype(np.float64)
        a2_64 = safe_a2.astype(np.float64)
        norm1 = np.linalg.norm(a1_64, axis=0)
        norm2 = np.linalg.norm(a2_64, axis=0)

        nz1 = valid_mask & (norm1 > 0.0)
        nz2 = valid_mask & (norm2 > 0.0)
        both_nz = nz1 & nz2

        u1 = np.zeros_like(a1_64)
        u2 = np.zeros_like(a2_64)
        np.divide(a1_64, norm1[np.newaxis, :, :], out=u1, where=nz1[np.newaxis, :, :])
        np.divide(a2_64, norm2[np.newaxis, :, :], out=u2, where=nz2[np.newaxis, :, :])

        cos_sim = np.zeros((height, width), dtype=np.float64)
        cos_sim[both_nz] = np.clip(
            np.sum(u1[:, both_nz] * u2[:, both_nz], axis=0), -1.0, 1.0
        )

        both_zero = valid_mask & (norm1 == 0.0) & (norm2 == 0.0)
        cos_sim[both_zero] = 1.0

        if metric_key == "cosine":
            change_map = (1.0 - cos_sim).astype(np.float32)
        else:
            change_map = (np.arccos(np.clip(cos_sim, -1.0, 1.0)) / np.pi).astype(
                np.float32
            )
    elif metric_key == "l2":
        change_map = np.linalg.norm(safe_a1 - safe_a2, axis=0).astype(np.float32)
    else:
        change_map = np.sum(np.abs(safe_a1 - safe_a2), axis=0).astype(np.float32)

    change_map[~valid_mask] = np.nan

    valid_vals = change_map[valid_mask]
    used_threshold = _compute_embedding_change_threshold(
        valid_vals,
        threshold=threshold,
        threshold_method=threshold_method,
        percentile=percentile,
        std_factor=std_factor,
    )

    binary_mask = np.zeros((height, width), dtype=np.uint8)
    binary_mask[valid_mask] = (change_map[valid_mask] >= used_threshold).astype(
        np.uint8
    )

    if valid_vals.size > 0:
        changed_pixels = int(np.sum(binary_mask[valid_mask] > 0))
        stats: Dict[str, Any] = {
            "mean": float(np.mean(valid_vals)),
            "std": float(np.std(valid_vals)),
            "min": float(np.min(valid_vals)),
            "max": float(np.max(valid_vals)),
            "changed_fraction": float(changed_pixels / valid_vals.size),
            "valid_pixels": int(valid_vals.size),
            "changed_pixels": changed_pixels,
        }
    else:
        stats = {
            "mean": 0.0,
            "std": 0.0,
            "min": 0.0,
            "max": 0.0,
            "changed_fraction": 0.0,
            "valid_pixels": 0,
            "changed_pixels": 0,
        }

    out_transform = (
        transform if transform is not None else rasterio.transform.Affine.identity()
    )

    if output_path is not None:
        os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
        with rasterio.open(
            output_path,
            "w",
            driver="GTiff",
            height=height,
            width=width,
            count=1,
            dtype="float32",
            crs=crs,
            transform=out_transform,
            nodata=np.nan,
            compress="lzw",
        ) as dst:
            dst.write(change_map, 1)

    if mask_output_path is not None:
        os.makedirs(os.path.dirname(os.path.abspath(mask_output_path)), exist_ok=True)
        with rasterio.open(
            mask_output_path,
            "w",
            driver="GTiff",
            height=height,
            width=width,
            count=1,
            dtype="uint8",
            crs=crs,
            transform=out_transform,
            compress="lzw",
        ) as dst:
            dst.write(binary_mask, 1)
            _write_validity_mask(dst, valid_mask)

    gdf = None
    if vector_output_path is not None:
        import geopandas as gpd
        from rasterio.features import shapes
        from scipy import ndimage
        from shapely.geometry import shape

        records: List[Dict[str, Any]] = []
        geoms: List[Any] = []
        labeled, num_features = ndimage.label(binary_mask == 1)
        if num_features > 0:
            flat_labels = labeled.ravel()
            flat_valid = valid_mask.ravel() & (flat_labels > 0)
            valid_labels = flat_labels[flat_valid]
            valid_changes = change_map.ravel()[flat_valid].astype(np.float64)
            label_counts = np.bincount(valid_labels, minlength=num_features + 1)
            label_sums = np.bincount(
                valid_labels, weights=valid_changes, minlength=num_features + 1
            )
            label_means = np.zeros(num_features + 1, dtype=np.float64)
            has_pixels = label_counts > 0
            label_means[has_pixels] = label_sums[has_pixels] / label_counts[has_pixels]

            labeled_i32 = labeled.astype(np.int32)
            for geom_dict, val in shapes(
                labeled_i32,
                mask=(labeled_i32 > 0),
                connectivity=4,
                transform=out_transform,
            ):
                label_id = int(val)
                if label_id <= 0 or label_id > num_features:
                    continue
                poly = shape(geom_dict)
                area = float(poly.area)
                if min_area > 0.0 and area < min_area:
                    continue
                geoms.append(poly)
                records.append(
                    {"area": area, "mean_change": float(label_means[label_id])}
                )

        if geoms:
            gdf = gpd.GeoDataFrame(records, geometry=geoms, crs=crs)
        else:
            gdf = gpd.GeoDataFrame(
                columns=["area", "mean_change", "geometry"],
                geometry="geometry",
                crs=crs,
            )

        os.makedirs(os.path.dirname(os.path.abspath(vector_output_path)), exist_ok=True)
        ext = os.path.splitext(vector_output_path)[1].lower()
        if ext in (".parquet", ".pq", ".geoparquet"):
            gdf.to_parquet(vector_output_path, index=False)
        else:
            drivers = {
                ".geojson": "GeoJSON",
                ".shp": "ESRI Shapefile",
                ".gpkg": "GPKG",
            }
            if ext in drivers:
                gdf.to_file(vector_output_path, driver=drivers[ext])
            else:
                gdf.to_file(vector_output_path)

    return {
        "change_map": change_map,
        "binary_mask": binary_mask,
        "threshold": used_threshold,
        "metric": metric_key,
        "stats": stats,
        "output_path": output_path,
        "mask_output_path": mask_output_path,
        "vector_output_path": vector_output_path,
        "gdf": gdf,
    }
