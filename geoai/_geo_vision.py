"""Shared geospatial vision helpers for tiling, NMS, and image normalization."""

from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

__all__ = [
    "compute_tile_grid",
    "box_iou_xyxy",
    "nms_boxes",
    "normalize_percentile_uint8",
]


def compute_tile_grid(
    width: int,
    height: int,
    tile_size: int,
    overlap: int = 0,
) -> List[Tuple[int, int, int, int]]:
    """Generate sliding-window tile coordinates covering an image.

    Handles images smaller than ``tile_size`` and clamps the trailing edge tile
    so every pixel in ``[0, width) x [0, height)`` is covered without exceeding
    image boundaries.

    Args:
        width: Image width in pixels.
        height: Image height in pixels.
        tile_size: Target tile width and height in pixels.
        overlap: Overlap between adjacent tiles in pixels. Must satisfy
            ``0 <= overlap < tile_size``.

    Returns:
        List of ``(x_start, y_start, x_end, y_end)`` integer tuples in
        row-major order.

    Raises:
        ValueError: If ``tile_size <= 0`` or ``overlap`` is outside
            ``[0, tile_size)``.
    """
    if tile_size <= 0:
        raise ValueError(f"tile_size must be positive, got {tile_size}")
    if overlap < 0 or overlap >= tile_size:
        raise ValueError(
            f"overlap must satisfy 0 <= overlap < tile_size, "
            f"got overlap={overlap}, tile_size={tile_size}"
        )
    if width <= 0 or height <= 0:
        return []

    stride = tile_size - overlap

    def _axis_windows(length: int) -> List[Tuple[int, int]]:
        if length <= tile_size:
            return [(0, length)]
        coords: List[Tuple[int, int]] = []
        pos = 0
        while pos + tile_size < length:
            coords.append((pos, pos + tile_size))
            pos += stride
        final_start = max(0, length - tile_size)
        final = (final_start, length)
        if not coords or coords[-1] != final:
            coords.append(final)
        return coords

    x_ranges = _axis_windows(width)
    y_ranges = _axis_windows(height)

    return [
        (x_start, y_start, x_end, y_end)
        for y_start, y_end in y_ranges
        for x_start, x_end in x_ranges
    ]


def box_iou_xyxy(
    box_a: Sequence[float],
    box_b: Sequence[float],
) -> float:
    """Compute Intersection over Union (IoU) between two ``[x1, y1, x2, y2]`` boxes.

    Args:
        box_a: First bounding box as ``(x1, y1, x2, y2)``.
        box_b: Second bounding box as ``(x1, y1, x2, y2)``.

    Returns:
        IoU value in ``[0.0, 1.0]``. Returns ``0.0`` for degenerate boxes with
        non-positive union area.
    """
    ax1, ay1, ax2, ay2 = (float(v) for v in box_a)
    bx1, by1, bx2, by2 = (float(v) for v in box_b)

    inter_w = max(0.0, min(ax2, bx2) - max(ax1, bx1))
    inter_h = max(0.0, min(ay2, by2) - max(ay1, by1))
    inter_area = inter_w * inter_h

    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter_area
    if union <= 0.0:
        return 0.0
    return inter_area / union


def _extract_box_xyxy(
    detection: Dict[str, Any],
    box_key: Optional[str],
) -> Tuple[float, float, float, float]:
    """Extract an ``(x1, y1, x2, y2)`` tuple from a detection dictionary."""
    if box_key is not None and box_key in detection:
        x1, y1, x2, y2 = detection[box_key]
        return float(x1), float(y1), float(x2), float(y2)
    return (
        float(detection["x_min"]),
        float(detection["y_min"]),
        float(detection["x_max"]),
        float(detection["y_max"]),
    )


def nms_boxes(
    detections: Sequence[Dict[str, Any]],
    iou_threshold: float = 0.5,
    score_key: str = "score",
    box_key: Optional[str] = "bbox",
) -> List[Dict[str, Any]]:
    """Apply score-sorted Non-Maximum Suppression (NMS) to box detections.

    Detections are sorted in descending order of ``score_key`` (defaulting to
    ``1.0`` when absent). Each kept detection suppresses subsequent detections
    whose IoU exceeds ``iou_threshold``.

    Args:
        detections: Sequence of detection dicts. Each dict should contain a
            4-element sequence under ``box_key`` (default ``"bbox"``) or the
            flat keys ``"x_min"``, ``"y_min"``, ``"x_max"``, ``"y_max"`` when
            ``box_key`` is ``None`` or absent.
        iou_threshold: Suppress boxes with ``IoU > iou_threshold``. Defaults
            to ``0.5``.
        score_key: Key holding the detection confidence score. Defaults to
            ``"score"``.
        box_key: Key holding the ``[x1, y1, x2, y2]`` box coordinates, or
            ``None`` to read flat ``x_min``/``y_min``/``x_max``/``y_max`` keys.
            Defaults to ``"bbox"``.

    Returns:
        Filtered list of kept detection dictionaries, ordered by descending
        score.

    Raises:
        ValueError: If ``iou_threshold`` is not finite or outside ``[0, 1]``.
    """
    if not np.isfinite(iou_threshold) or not 0.0 <= iou_threshold <= 1.0:
        raise ValueError("iou_threshold must be finite and between 0 and 1.")

    if not detections:
        return []

    sorted_dets = sorted(
        detections,
        key=lambda d: float(d.get(score_key, 1.0)),
        reverse=True,
    )

    boxes = np.array(
        [_extract_box_xyxy(d, box_key) for d in sorted_dets],
        dtype=np.float64,
    )
    x1 = boxes[:, 0]
    y1 = boxes[:, 1]
    x2 = boxes[:, 2]
    y2 = boxes[:, 3]
    areas = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)

    order = np.arange(len(sorted_dets))
    keep: List[int] = []

    while order.size > 0:
        i = int(order[0])
        keep.append(i)
        if order.size == 1:
            break

        rest = order[1:]
        xx1 = np.maximum(x1[i], x1[rest])
        yy1 = np.maximum(y1[i], y1[rest])
        xx2 = np.minimum(x2[i], x2[rest])
        yy2 = np.minimum(y2[i], y2[rest])

        inter_w = np.maximum(0.0, xx2 - xx1)
        inter_h = np.maximum(0.0, yy2 - yy1)
        intersection = inter_w * inter_h

        union = areas[i] + areas[rest] - intersection
        iou = np.where(
            union > 0.0, intersection / np.where(union > 0.0, union, 1.0), 0.0
        )

        order = rest[iou <= iou_threshold]

    return [sorted_dets[i] for i in keep]


def _stretch_band_to_uint8(
    band: np.ndarray,
    low: float,
    high: float,
) -> np.ndarray:
    """Percentile-stretch a single 2D float32 band into ``[0, 255]`` float32."""
    band_f = np.asarray(band, dtype=np.float32)
    finite = band_f[np.isfinite(band_f)]
    if finite.size == 0:
        return np.zeros_like(band_f, dtype=np.float32)

    p_low, p_high = np.percentile(finite, [low, high])
    clean = np.nan_to_num(
        band_f, nan=float(p_low), posinf=float(p_high), neginf=float(p_low)
    )
    if p_high > p_low:
        return np.clip((clean - p_low) / (p_high - p_low) * 255.0, 0.0, 255.0)
    return np.clip(clean, 0.0, 255.0)


def normalize_percentile_uint8(
    array: np.ndarray,
    low: float = 2.0,
    high: float = 98.0,
    channel_first: Optional[bool] = None,
    per_channel: bool = True,
) -> np.ndarray:
    """Non-mutating percentile stretch from numeric imagery to ``uint8``.

    Computes float32 percentile normalization into ``[0, 255]`` without
    mutating the input array. If the input is already ``uint8``, a copy is
    returned. When ``per_channel=True`` on 3D arrays, stretching is applied
    independently per channel; when ``per_channel=False``, percentiles are
    computed globally across all elements.

    Args:
        array: Input 2D or 3D numeric numpy array.
        low: Lower percentile in ``[0, 100]``. Defaults to ``2.0``.
        high: Upper percentile in ``[0, 100]``. Defaults to ``98.0``.
        channel_first: Optional explicit layout hint for 3D arrays when
            ``per_channel=True``. Pass ``True`` for CHW or ``False`` for HWC
            when working with small or ambiguous 3D shapes (for example
            ``(3, 3, 3)`` or tiny tiles with height/width <= 4). When ``None``,
            3D arrays are inferred as CHW if ``shape[0] <= 4`` and either
            ``shape[-1] > 4`` or ``shape[0] < shape[-1]``, and HWC otherwise.
        per_channel: If True, stretch each channel independently for 3D arrays.
            If False, apply a single global percentile stretch across the whole
            array. Defaults to ``True``.

    Returns:
        Normalized ``np.uint8`` array with the same shape as ``array``.
    """
    arr = np.asarray(array)
    if arr.dtype == np.uint8:
        return arr.copy()

    if arr.size == 0:
        return np.zeros(arr.shape, dtype=np.uint8)

    if arr.ndim == 3 and per_channel:
        if channel_first is None:
            is_chw = arr.shape[0] <= 4 and (
                arr.shape[-1] > 4 or arr.shape[0] < arr.shape[-1]
            )
        else:
            is_chw = channel_first

        normalized = np.empty(arr.shape, dtype=np.float32)
        if is_chw:
            for i in range(arr.shape[0]):
                normalized[i] = _stretch_band_to_uint8(arr[i], low, high)
        else:
            for i in range(arr.shape[-1]):
                normalized[..., i] = _stretch_band_to_uint8(arr[..., i], low, high)
        return normalized.astype(np.uint8)

    return _stretch_band_to_uint8(arr, low, high).astype(np.uint8)
