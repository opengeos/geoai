"""Segmentation, confusion-matrix, boundary, calibration, and vector evaluation utilities."""

import itertools
import math
import numbers
import os
import warnings
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import rasterio
import torch

__all__ = [
    "MAX_CONFUSION_MATRIX_CLASSES",
    "calc_iou",
    "calc_f1_score",
    "calc_segmentation_metrics",
    "calc_regression_metrics",
    "compute_confusion_matrix_report",
    "evaluate_vector_predictions",
]

MAX_CONFUSION_MATRIX_CLASSES = 4096


def _load_mask_array(
    mask: Union[str, os.PathLike, np.ndarray, torch.Tensor],
    band: int = 1,
    *,
    masked: bool = False,
) -> np.ndarray:
    """Load a mask from a raster path, NumPy array (preserving MaskedArray), or PyTorch tensor."""
    if isinstance(mask, (str, os.PathLike)):
        with rasterio.open(mask) as src:
            return src.read(band, masked=masked)
    if isinstance(mask, torch.Tensor):
        return mask.detach().cpu().numpy()
    return np.asanyarray(mask)


def _transforms_aligned(gt_transform, pred_transform, tol: float = 1e-6) -> bool:
    """Return whether two raster affine transforms align within ``tol`` pixel units."""
    gt_vals = np.asarray(tuple(gt_transform)[:6], dtype=np.float64)
    pred_vals = np.asarray(tuple(pred_transform)[:6], dtype=np.float64)
    if not (np.all(np.isfinite(gt_vals)) and np.all(np.isfinite(pred_vals))):
        return False

    gt_linear = gt_vals[[0, 1, 3, 4]].reshape(2, 2)
    pred_linear = pred_vals[[0, 1, 3, 4]].reshape(2, 2)
    origin_delta = np.array([pred_vals[2] - gt_vals[2], pred_vals[5] - gt_vals[5]])

    det = float(np.linalg.det(gt_linear))
    if not np.isfinite(det) or det == 0.0:
        return bool(np.allclose(gt_vals, pred_vals, rtol=0.0, atol=tol))

    try:
        rel_linear = np.linalg.solve(gt_linear, pred_linear)
        pixel_shift = np.linalg.solve(gt_linear, origin_delta)
    except np.linalg.LinAlgError:
        return bool(np.allclose(gt_vals, pred_vals, rtol=0.0, atol=tol))

    return bool(
        np.all(np.isfinite(rel_linear))
        and np.all(np.isfinite(pixel_shift))
        and np.allclose(rel_linear, np.eye(2), rtol=0.0, atol=tol)
        and np.allclose(pixel_shift, 0.0, rtol=0.0, atol=tol)
    )


def _validate_raster_alignment(
    gt_src: rasterio.DatasetReader,
    pred_src: rasterio.DatasetReader,
    *,
    require_crs: bool = True,
) -> None:
    """Validate alignment for open raster datasets, optionally allowing a missing CRS.

    When ``require_crs`` is false and either raster has no CRS, both the CRS and
    transform checks are skipped so un-georeferenced masks retain legacy scoring.
    """
    if not require_crs and (gt_src.crs is None or pred_src.crs is None):
        return
    if gt_src.crs != pred_src.crs:
        raise ValueError(
            f"Raster CRS mismatch: ground_truth {gt_src.crs!r} vs prediction {pred_src.crs!r}."
        )
    if not _transforms_aligned(gt_src.transform, pred_src.transform):
        raise ValueError(
            f"Raster transform mismatch: ground_truth {gt_src.transform} vs prediction {pred_src.transform}."
        )


def _load_mask_pair(
    ground_truth: Union[str, os.PathLike, np.ndarray, torch.Tensor],
    prediction: Union[str, os.PathLike, np.ndarray, torch.Tensor],
    *,
    band: int = 1,
    require_crs: bool = True,
    masked: bool = False,
) -> Tuple[np.ndarray, np.ndarray]:
    """Load a mask pair, validating alignment on the same open datasets for raster paths."""
    if isinstance(ground_truth, (str, os.PathLike)) and isinstance(
        prediction, (str, os.PathLike)
    ):
        with (
            rasterio.open(ground_truth) as gt_src,
            rasterio.open(prediction) as pred_src,
        ):
            _validate_raster_alignment(gt_src, pred_src, require_crs=require_crs)
            return gt_src.read(band, masked=masked), pred_src.read(band, masked=masked)
    return (
        _load_mask_array(ground_truth, band=band, masked=masked),
        _load_mask_array(prediction, band=band, masked=masked),
    )


def _extract_unmasked_pair(
    ground_truth: np.ndarray,
    prediction: np.ndarray,
    ignore_index: Optional[int],
) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray]]:
    """Return raw data arrays and combined valid-pixel mask (handling MaskedArrays)."""
    gt_masked = np.ma.isMaskedArray(ground_truth)
    pred_masked = np.ma.isMaskedArray(prediction)
    gt_data = np.ma.getdata(ground_truth)
    pred_data = np.ma.getdata(prediction)

    valid_mask: Optional[np.ndarray] = None
    if ignore_index is not None:
        valid_mask = gt_data != ignore_index
    if gt_masked:
        m_gt = ~np.ma.getmaskarray(ground_truth)
        valid_mask = m_gt if valid_mask is None else (valid_mask & m_gt)
    if pred_masked:
        m_pred = ~np.ma.getmaskarray(prediction)
        valid_mask = m_pred if valid_mask is None else (valid_mask & m_pred)
    return gt_data, pred_data, valid_mask


def calc_iou(
    ground_truth: Union[str, os.PathLike, np.ndarray, torch.Tensor],
    prediction: Union[str, os.PathLike, np.ndarray, torch.Tensor],
    num_classes: Optional[int] = None,
    ignore_index: Optional[int] = None,
    smooth: float = 1e-6,
    band: int = 1,
) -> Union[float, np.ndarray]:
    """
    Calculate Intersection over Union (IoU) between ground truth and prediction masks.

    This function computes the IoU metric for segmentation tasks. It supports both
    binary and multi-class segmentation, and can handle numpy arrays, PyTorch tensors,
    or file paths to raster files.

    Args:
        ground_truth (Union[str, os.PathLike, np.ndarray, torch.Tensor]): Ground truth
            segmentation mask. Can be a file path (str or os.PathLike) to a raster
            file, numpy array, or PyTorch tensor.
            For binary segmentation: shape (H, W) with values {0, 1}.
            For multi-class segmentation: shape (H, W) with class indices.
        prediction (Union[str, os.PathLike, np.ndarray, torch.Tensor]): Predicted
            segmentation mask. Can be a file path (str or os.PathLike) to a raster
            file, numpy array, or PyTorch tensor.
            Should have the same shape and format as ground_truth.
        num_classes (Optional[int], optional): Number of classes for multi-class segmentation.
            If None, assumes binary segmentation. Defaults to None.
        ignore_index (Optional[int], optional): Class index to ignore in computation.
            Useful for ignoring background or unlabeled pixels. Defaults to None.
        smooth (float, optional): Smoothing factor to avoid division by zero.
            Defaults to 1e-6.
        band (int, optional): Band index to read from raster file (1-based indexing).
            Only used when input is a file path. Defaults to 1.

    Returns:
        Union[float, np.ndarray]: For binary segmentation, returns a single float IoU score.
            For multi-class segmentation, returns an array of IoU scores for each class.

    Raises:
        ValueError: If both raster paths are georeferenced and have mismatched CRS or
            transforms (alignment checks are skipped if either raster lacks a CRS).

    Examples:
        >>> # Binary segmentation with arrays
        >>> gt = np.array([[0, 0, 1, 1], [0, 1, 1, 1]])
        >>> pred = np.array([[0, 0, 1, 1], [0, 0, 1, 1]])
        >>> iou = calc_iou(gt, pred)
        >>> print(f"IoU: {iou:.4f}")
        IoU: 0.8333

        >>> # Multi-class segmentation
        >>> gt = np.array([[0, 0, 1, 1], [0, 2, 2, 1]])
        >>> pred = np.array([[0, 0, 1, 1], [0, 0, 2, 2]])
        >>> iou = calc_iou(gt, pred, num_classes=3)
        >>> print(f"IoU per class: {iou}")
        IoU per class: [0.8333 0.5000 0.5000]

        >>> # Using PyTorch tensors
        >>> gt_tensor = torch.tensor([[0, 0, 1, 1], [0, 1, 1, 1]])
        >>> pred_tensor = torch.tensor([[0, 0, 1, 1], [0, 0, 1, 1]])
        >>> iou = calc_iou(gt_tensor, pred_tensor)
        >>> print(f"IoU: {iou:.4f}")
        IoU: 0.8333

        >>> # Using raster file paths
        >>> iou = calc_iou("ground_truth.tif", "prediction.tif", num_classes=3)
        >>> print(f"Mean IoU: {np.nanmean(iou):.4f}")
        Mean IoU: 0.7500
    """
    # Load inputs, checking spatial alignment for georeferenced raster path pairs
    ground_truth, prediction = _load_mask_pair(
        ground_truth, prediction, band=band, require_crs=False
    )

    # Ensure inputs have the same shape
    if ground_truth.shape != prediction.shape:
        raise ValueError(
            f"Shape mismatch: ground_truth {ground_truth.shape} vs prediction {prediction.shape}"
        )

    ground_truth, prediction, valid_mask = _extract_unmasked_pair(
        ground_truth, prediction, ignore_index
    )

    # Binary segmentation
    if num_classes is None:
        if valid_mask is not None:
            gt_valid = ground_truth[valid_mask].astype(bool)
            pred_valid = prediction[valid_mask].astype(bool)
        else:
            gt_valid = ground_truth.astype(bool)
            pred_valid = prediction.astype(bool)

        intersection = np.logical_and(gt_valid, pred_valid).sum()
        union = np.logical_or(gt_valid, pred_valid).sum()

        if union == 0:
            return 1.0 if intersection == 0 else 0.0

        iou = (intersection + smooth) / (union + smooth)
        return float(iou)

    # Multi-class segmentation
    else:
        iou_per_class = []

        for class_idx in range(num_classes):
            # Handle ignored class by appending np.nan
            if ignore_index is not None and class_idx == ignore_index:
                iou_per_class.append(np.nan)
                continue

            # Create binary masks for current class (excluding ignored pixels)
            gt_class = ground_truth == class_idx
            pred_class = prediction == class_idx
            if valid_mask is not None:
                gt_class = np.logical_and(gt_class, valid_mask)
                pred_class = np.logical_and(pred_class, valid_mask)

            intersection = np.logical_and(gt_class, pred_class).sum()
            union = np.logical_or(gt_class, pred_class).sum()

            if union == 0:
                # If class is not present in both gt and pred
                iou_per_class.append(np.nan)
            else:
                iou_per_class.append((intersection + smooth) / (union + smooth))

        return np.array(iou_per_class)


def calc_f1_score(
    ground_truth: Union[str, os.PathLike, np.ndarray, torch.Tensor],
    prediction: Union[str, os.PathLike, np.ndarray, torch.Tensor],
    num_classes: Optional[int] = None,
    ignore_index: Optional[int] = None,
    smooth: float = 1e-6,
    band: int = 1,
) -> Union[float, np.ndarray]:
    """
    Calculate F1 score between ground truth and prediction masks.

    The F1 score is the harmonic mean of precision and recall, computed as:
    F1 = 2 * (precision * recall) / (precision + recall)
    where precision = TP / (TP + FP) and recall = TP / (TP + FN).

    This function supports both binary and multi-class segmentation, and can handle
    numpy arrays, PyTorch tensors, or file paths to raster files.

    Args:
        ground_truth (Union[str, os.PathLike, np.ndarray, torch.Tensor]): Ground truth
            segmentation mask. Can be a file path (str or os.PathLike) to a raster
            file, numpy array, or PyTorch tensor.
            For binary segmentation: shape (H, W) with values {0, 1}.
            For multi-class segmentation: shape (H, W) with class indices.
        prediction (Union[str, os.PathLike, np.ndarray, torch.Tensor]): Predicted
            segmentation mask. Can be a file path (str or os.PathLike) to a raster
            file, numpy array, or PyTorch tensor.
            Should have the same shape and format as ground_truth.
        num_classes (Optional[int], optional): Number of classes for multi-class segmentation.
            If None, assumes binary segmentation. Defaults to None.
        ignore_index (Optional[int], optional): Class index to ignore in computation.
            Useful for ignoring background or unlabeled pixels. Defaults to None.
        smooth (float, optional): Smoothing factor to avoid division by zero.
            Defaults to 1e-6.
        band (int, optional): Band index to read from raster file (1-based indexing).
            Only used when input is a file path. Defaults to 1.

    Returns:
        Union[float, np.ndarray]: For binary segmentation, returns a single float F1 score.
            For multi-class segmentation, returns an array of F1 scores for each class.

    Raises:
        ValueError: If both raster paths are georeferenced and have mismatched CRS or
            transforms (alignment checks are skipped if either raster lacks a CRS).

    Examples:
        >>> # Binary segmentation with arrays
        >>> gt = np.array([[0, 0, 1, 1], [0, 1, 1, 1]])
        >>> pred = np.array([[0, 0, 1, 1], [0, 0, 1, 1]])
        >>> f1 = calc_f1_score(gt, pred)
        >>> print(f"F1 Score: {f1:.4f}")
        F1 Score: 0.8571

        >>> # Multi-class segmentation
        >>> gt = np.array([[0, 0, 1, 1], [0, 2, 2, 1]])
        >>> pred = np.array([[0, 0, 1, 1], [0, 0, 2, 2]])
        >>> f1 = calc_f1_score(gt, pred, num_classes=3)
        >>> print(f"F1 Score per class: {f1}")
        F1 Score per class: [0.8571 0.6667 0.6667]

        >>> # Using PyTorch tensors
        >>> gt_tensor = torch.tensor([[0, 0, 1, 1], [0, 1, 1, 1]])
        >>> pred_tensor = torch.tensor([[0, 0, 1, 1], [0, 0, 1, 1]])
        >>> f1 = calc_f1_score(gt_tensor, pred_tensor)
        >>> print(f"F1 Score: {f1:.4f}")
        F1 Score: 0.8571

        >>> # Using raster file paths
        >>> f1 = calc_f1_score("ground_truth.tif", "prediction.tif", num_classes=3)
        >>> print(f"Mean F1: {np.nanmean(f1):.4f}")
        Mean F1: 0.7302
    """
    # Load inputs, checking spatial alignment for georeferenced raster path pairs
    ground_truth, prediction = _load_mask_pair(
        ground_truth, prediction, band=band, require_crs=False
    )

    # Ensure inputs have the same shape
    if ground_truth.shape != prediction.shape:
        raise ValueError(
            f"Shape mismatch: ground_truth {ground_truth.shape} vs prediction {prediction.shape}"
        )

    ground_truth, prediction, valid_mask = _extract_unmasked_pair(
        ground_truth, prediction, ignore_index
    )

    # Binary segmentation
    if num_classes is None:
        if valid_mask is not None:
            gt_valid = ground_truth[valid_mask].astype(bool)
            pred_valid = prediction[valid_mask].astype(bool)
        else:
            gt_valid = ground_truth.astype(bool)
            pred_valid = prediction.astype(bool)

        # Calculate True Positives, False Positives, False Negatives
        tp = np.logical_and(gt_valid, pred_valid).sum()
        fp = np.logical_and(~gt_valid, pred_valid).sum()
        fn = np.logical_and(gt_valid, ~pred_valid).sum()

        f1 = (2 * tp + smooth) / (2 * tp + fp + fn + smooth)
        return float(f1)

    # Multi-class segmentation
    else:
        f1_per_class = []

        for class_idx in range(num_classes):
            # Mark ignored class with np.nan
            if ignore_index is not None and class_idx == ignore_index:
                f1_per_class.append(np.nan)
                continue

            # Create binary masks for current class (excluding ignored pixels)
            gt_class = ground_truth == class_idx
            pred_class = prediction == class_idx
            if valid_mask is not None:
                gt_class = np.logical_and(gt_class, valid_mask)
                pred_class = np.logical_and(pred_class, valid_mask)

            # Calculate True Positives, False Positives, False Negatives
            tp = np.logical_and(gt_class, pred_class).sum()
            fp = np.logical_and(~gt_class, pred_class).sum()
            fn = np.logical_and(gt_class, ~pred_class).sum()

            if tp + fp + fn == 0:
                # If class is not present in both gt and pred
                f1_per_class.append(np.nan)
            else:
                f1 = (2 * tp + smooth) / (2 * tp + fp + fn + smooth)
                f1_per_class.append(f1)

        return np.array(f1_per_class)


def calc_segmentation_metrics(
    ground_truth: Union[str, os.PathLike, np.ndarray, torch.Tensor],
    prediction: Union[str, os.PathLike, np.ndarray, torch.Tensor],
    num_classes: Optional[int] = None,
    ignore_index: Optional[int] = None,
    smooth: float = 1e-6,
    metrics: List[str] = ["iou", "f1"],
    band: int = 1,
) -> Dict[str, Union[float, np.ndarray]]:
    """
    Calculate multiple segmentation metrics between ground truth and prediction masks.

    This is a convenient wrapper function that computes multiple metrics at once,
    including IoU (Intersection over Union) and F1 score. It supports both binary
    and multi-class segmentation, and can handle numpy arrays, PyTorch tensors,
    or file paths to raster files.

    Args:
        ground_truth (Union[str, os.PathLike, np.ndarray, torch.Tensor]): Ground truth
            segmentation mask. Can be a file path (str or os.PathLike) to a raster
            file, numpy array, or PyTorch tensor.
            For binary segmentation: shape (H, W) with values {0, 1}.
            For multi-class segmentation: shape (H, W) with class indices.
        prediction (Union[str, os.PathLike, np.ndarray, torch.Tensor]): Predicted
            segmentation mask. Can be a file path (str or os.PathLike) to a raster
            file, numpy array, or PyTorch tensor.
            Should have the same shape and format as ground_truth.
        num_classes (Optional[int], optional): Number of classes for multi-class segmentation.
            If None, assumes binary segmentation. Defaults to None.
        ignore_index (Optional[int], optional): Class index to ignore in computation.
            Useful for ignoring background or unlabeled pixels. Defaults to None.
        smooth (float, optional): Smoothing factor to avoid division by zero.
            Defaults to 1e-6.
        metrics (List[str], optional): List of metrics to calculate.
            Options: "iou", "f1". Defaults to ["iou", "f1"].
        band (int, optional): Band index to read from raster file (1-based indexing).
            Only used when input is a file path. Defaults to 1.

    Returns:
        Dict[str, Union[float, np.ndarray]]: Dictionary containing the computed metrics.
            Keys are metric names ("iou", "f1"), values are the metric scores.
            For binary segmentation, values are floats.
            For multi-class segmentation, values are numpy arrays with per-class scores.
            Also includes "mean_iou" and "mean_f1" for multi-class segmentation
            (mean computed over valid classes, ignoring NaN values).

    Raises:
        ValueError: If both raster paths are georeferenced and have mismatched CRS or
            transforms (alignment checks are skipped if either raster lacks a CRS).

    Examples:
        >>> # Binary segmentation with arrays
        >>> gt = np.array([[0, 0, 1, 1], [0, 1, 1, 1]])
        >>> pred = np.array([[0, 0, 1, 1], [0, 0, 1, 1]])
        >>> metrics = calc_segmentation_metrics(gt, pred)
        >>> print(f"IoU: {metrics['iou']:.4f}, F1: {metrics['f1']:.4f}")
        IoU: 0.8333, F1: 0.8571

        >>> # Multi-class segmentation
        >>> gt = np.array([[0, 0, 1, 1], [0, 2, 2, 1]])
        >>> pred = np.array([[0, 0, 1, 1], [0, 0, 2, 2]])
        >>> metrics = calc_segmentation_metrics(gt, pred, num_classes=3)
        >>> print(f"Mean IoU: {metrics['mean_iou']:.4f}")
        >>> print(f"Mean F1: {metrics['mean_f1']:.4f}")
        >>> print(f"Per-class IoU: {metrics['iou']}")
        Mean IoU: 0.6111
        Mean F1: 0.7302
        Per-class IoU: [0.8333 0.5000 0.5000]

        >>> # Calculate only IoU
        >>> metrics = calc_segmentation_metrics(gt, pred, num_classes=3, metrics=["iou"])
        >>> print(f"Mean IoU: {metrics['mean_iou']:.4f}")
        Mean IoU: 0.6111

        >>> # Using PyTorch tensors
        >>> gt_tensor = torch.tensor([[0, 0, 1, 1], [0, 1, 1, 1]])
        >>> pred_tensor = torch.tensor([[0, 0, 1, 1], [0, 0, 1, 1]])
        >>> metrics = calc_segmentation_metrics(gt_tensor, pred_tensor)
        >>> print(f"IoU: {metrics['iou']:.4f}, F1: {metrics['f1']:.4f}")
        IoU: 0.8333, F1: 0.8571

        >>> # Using raster file paths
        >>> metrics = calc_segmentation_metrics("ground_truth.tif", "prediction.tif", num_classes=3)
        >>> print(f"Mean IoU: {metrics['mean_iou']:.4f}")
        >>> print(f"Mean F1: {metrics['mean_f1']:.4f}")
        Mean IoU: 0.6111
        Mean F1: 0.7302
    """
    if "iou" in metrics or "f1" in metrics:
        # Validate alignment once for georeferenced raster pairs before delegating
        ground_truth, prediction = _load_mask_pair(
            ground_truth, prediction, band=band, require_crs=False
        )

    results = {}

    # Calculate IoU if requested
    if "iou" in metrics:
        iou = calc_iou(
            ground_truth,
            prediction,
            num_classes=num_classes,
            ignore_index=ignore_index,
            smooth=smooth,
            band=band,
        )
        results["iou"] = iou

        # Add mean IoU for multi-class
        if num_classes is not None and isinstance(iou, np.ndarray):
            # Calculate mean ignoring NaN values
            valid_ious = iou[~np.isnan(iou)]
            results["mean_iou"] = (
                float(np.mean(valid_ious)) if len(valid_ious) > 0 else 0.0
            )

    # Calculate F1 score if requested
    if "f1" in metrics:
        f1 = calc_f1_score(
            ground_truth,
            prediction,
            num_classes=num_classes,
            ignore_index=ignore_index,
            smooth=smooth,
            band=band,
        )
        results["f1"] = f1

        # Add mean F1 for multi-class
        if num_classes is not None and isinstance(f1, np.ndarray):
            # Calculate mean ignoring NaN values
            valid_f1s = f1[~np.isnan(f1)]
            results["mean_f1"] = (
                float(np.mean(valid_f1s)) if len(valid_f1s) > 0 else 0.0
            )

    return results


def _compute_boundary_metrics(
    gt_mask: np.ndarray,
    pred_mask: np.ndarray,
    valid_mask: Optional[np.ndarray],
    boundary_tolerance: int,
) -> Tuple[float, float]:
    """Compute boundary F1 (BF-score) and Boundary IoU for one binary class mask."""
    from scipy.ndimage import binary_erosion, distance_transform_edt

    if gt_mask.ndim != 2 or pred_mask.ndim != 2:
        raise ValueError(
            "Boundary metrics require 2D spatial masks (H, W), "
            f"got {gt_mask.shape} and {pred_mask.shape}."
        )

    struct = np.ones((3, 3), dtype=bool)
    gt_in = (gt_mask & valid_mask) if valid_mask is not None else gt_mask
    pred_in = (pred_mask & valid_mask) if valid_mask is not None else pred_mask
    gt_b = gt_in & ~binary_erosion(gt_in, structure=struct, border_value=0)
    pred_b = pred_in & ~binary_erosion(pred_in, structure=struct, border_value=0)
    if valid_mask is not None:
        gt_b = gt_b & valid_mask
        pred_b = pred_b & valid_mask

    has_gt = bool(gt_b.any())
    has_pred = bool(pred_b.any())
    if not has_gt and not has_pred:
        return float("nan"), float("nan")
    if not has_gt or not has_pred:
        return 0.0, 0.0

    dist_to_gt = distance_transform_edt(~gt_b)
    dist_to_pred = distance_transform_edt(~pred_b)

    prec = float(np.mean(dist_to_gt[pred_b] <= boundary_tolerance))
    rec = float(np.mean(dist_to_pred[gt_b] <= boundary_tolerance))
    bf1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0.0 else 0.0

    gt_band = gt_mask & (dist_to_gt <= boundary_tolerance)
    pred_band = pred_mask & (dist_to_pred <= boundary_tolerance)
    if valid_mask is not None:
        gt_band = gt_band & valid_mask
        pred_band = pred_band & valid_mask

    inter = int(np.logical_and(gt_band, pred_band).sum())
    union = int(np.logical_or(gt_band, pred_band).sum())
    biou = float(inter / union) if union > 0 else 0.0
    return bf1, biou


def _compute_ece(
    gt: np.ndarray,
    probs: np.ndarray,
    valid_mask: np.ndarray,
    n_bins: int,
    num_classes: int,
    pred: Optional[np.ndarray] = None,
    channel_axis: Optional[int] = None,
) -> float:
    """Compute Expected Calibration Error (ECE) over valid pixels."""
    if n_bins < 1:
        raise ValueError(f"n_bins must be >= 1, got {n_bins}")

    if gt.ndim != 2:
        raise ValueError(
            f"ECE computation requires 2D spatial masks (H, W), got shape {gt.shape}."
        )

    if channel_axis is not None and channel_axis not in (0, 2, -1):
        raise ValueError(
            f"prob_channel_axis must be 0, 2, -1, or None, got {channel_axis!r}."
        )

    has_valid = bool(np.any(valid_mask))

    if probs.ndim == 2 and probs.shape == gt.shape:
        if num_classes != 2:
            raise ValueError(
                f"2D probability maps are only supported for binary (num_classes=2) reports, "
                f"got num_classes={num_classes}."
            )
        if not has_valid:
            return 0.0
        p = probs[valid_mask].astype(np.float64)
        if not np.all(np.isfinite(p)) or np.any((p < 0.0) | (p > 1.0)):
            raise ValueError(
                "probabilities must be finite and in [0, 1] on valid pixels."
            )
        confidences = np.where(p > 0.5, p, 1.0 - p)
        pred_cls = (p > 0.5).astype(np.int64)
    elif probs.ndim == 3:
        is_chw = probs.shape[1:] == gt.shape and probs.shape[0] == num_classes
        is_hwc = probs.shape[:2] == gt.shape and probs.shape[2] == num_classes

        if channel_axis == 0:
            if not is_chw:
                raise ValueError(
                    f"probabilities shape {probs.shape} is incompatible with CHW layout "
                    f"({num_classes}, {gt.shape[0]}, {gt.shape[1]})."
                )
            if not has_valid:
                return 0.0
            use_chw = True
        elif channel_axis in (2, -1):
            if not is_hwc:
                raise ValueError(
                    f"probabilities shape {probs.shape} is incompatible with HWC layout "
                    f"({gt.shape[0]}, {gt.shape[1]}, {num_classes})."
                )
            if not has_valid:
                return 0.0
            use_chw = False
        elif is_chw and is_hwc:
            if not has_valid:
                return 0.0
            # Validate both candidate layouts before comparing prediction agreement
            p_chw_valid = np.moveaxis(probs, 0, -1)[valid_mask].astype(np.float64)
            p_hwc_valid = probs[valid_mask].astype(np.float64)

            def _valid_probs(arr: np.ndarray) -> bool:
                return (
                    bool(np.all(np.isfinite(arr)))
                    and not bool(np.any((arr < 0.0) | (arr > 1.0)))
                    and bool(np.allclose(arr.sum(axis=-1), 1.0, atol=1e-3))
                )

            chw_ok = _valid_probs(p_chw_valid)
            hwc_ok = _valid_probs(p_hwc_valid)
            if chw_ok and not hwc_ok:
                use_chw = True
            elif hwc_ok and not chw_ok:
                use_chw = False
            elif not chw_ok and not hwc_ok:
                raise ValueError(
                    "probabilities must be finite, in [0, 1], and sum to 1.0 per valid pixel."
                )
            else:
                err_chw = float(np.max(np.abs(p_chw_valid.sum(axis=-1) - 1.0)))
                err_hwc = float(np.max(np.abs(p_hwc_valid.sum(axis=-1) - 1.0)))
                if abs(err_hwc - err_chw) > 1e-3:
                    use_chw = err_chw <= err_hwc
                elif pred is not None:
                    agree_chw = float(
                        np.mean(np.argmax(p_chw_valid, axis=-1) == pred[valid_mask])
                    )
                    agree_hwc = float(
                        np.mean(np.argmax(p_hwc_valid, axis=-1) == pred[valid_mask])
                    )
                    if abs(agree_chw - agree_hwc) > 1e-12:
                        use_chw = agree_chw > agree_hwc
                    else:
                        raise ValueError(
                            "Ambiguous 3D probabilities shape (C == H == W); pass prob_channel_axis=0 or 2."
                        )
                else:
                    raise ValueError(
                        "Ambiguous 3D probabilities shape (C == H == W); pass prob_channel_axis=0 or 2."
                    )
        elif is_chw:
            if not has_valid:
                return 0.0
            use_chw = True
        elif is_hwc:
            if not has_valid:
                return 0.0
            use_chw = False
        else:
            raise ValueError(
                f"probabilities shape {probs.shape} is incompatible with mask shape {gt.shape} "
                f"and num_classes={num_classes}."
            )

        p = (
            np.moveaxis(probs, 0, -1)[valid_mask].astype(np.float64)
            if use_chw
            else probs[valid_mask].astype(np.float64)
        )
        if not np.all(np.isfinite(p)) or np.any((p < 0.0) | (p > 1.0)):
            raise ValueError(
                "probabilities must be finite and in [0, 1] on valid pixels."
            )
        if not np.allclose(p.sum(axis=-1), 1.0, atol=1e-3):
            raise ValueError(
                "Multi-class probabilities must sum to 1.0 per valid pixel (within 1e-3)."
            )
        confidences = np.max(p, axis=-1)
        pred_cls = np.argmax(p, axis=-1)
    else:
        raise ValueError(
            f"probabilities must have 2 or 3 dimensions matching {gt.shape}, got shape {probs.shape}."
        )

    if confidences.size == 0:
        return 0.0

    gt_valid = gt[valid_mask].astype(np.int64)
    accuracies = (pred_cls == gt_valid).astype(np.float64)
    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n_total = float(confidences.size)
    for b in range(n_bins):
        lo, hi = bin_edges[b], bin_edges[b + 1]
        if b == 0:
            in_bin = (confidences >= lo) & (confidences <= hi)
        else:
            in_bin = (confidences > lo) & (confidences <= hi)
        count = int(in_bin.sum())
        if count > 0:
            avg_acc = float(accuracies[in_bin].mean())
            avg_conf = float(confidences[in_bin].mean())
            ece += (count / n_total) * abs(avg_acc - avg_conf)
    return float(ece)


def compute_confusion_matrix_report(
    ground_truth: Union[str, os.PathLike, np.ndarray, torch.Tensor],
    prediction: Union[str, os.PathLike, np.ndarray, torch.Tensor],
    num_classes: Optional[int] = None,
    class_names: Optional[List[str]] = None,
    ignore_index: Optional[int] = None,
    probabilities: Optional[Union[np.ndarray, torch.Tensor]] = None,
    n_bins: int = 10,
    boundary_tolerance: Optional[int] = 2,
    band: int = 1,
    prob_channel_axis: Optional[int] = None,
) -> Dict[str, Any]:
    """Compute a comprehensive multi-class segmentation evaluation report.

    Computes the pixel confusion matrix along with Overall Accuracy, Cohen's
    Kappa, per-class Producer's Accuracy (recall), User's Accuracy (precision),
    IoU, F1, Boundary F1 / Boundary IoU (within ``boundary_tolerance`` pixels),
    and optional Expected Calibration Error (ECE) when ``probabilities`` are
    provided.

    Args:
        ground_truth: Ground truth mask (raster path, NumPy array, or Tensor).
            Array and tensor inputs are assumed to be spatially aligned.
        prediction: Predicted class mask with the same spatial shape and grid.
        num_classes: Number of classes. If ``None``, inferred from non-ignored
            values in ``ground_truth`` and ``prediction`` (minimum 2). Pass the
            model's full class count when ``probabilities`` has channels for
            classes absent from both masks.
        class_names: Optional list of unique names of length ``num_classes``.
        ignore_index: Optional class label to exclude from all metrics.
        probabilities: Optional probability map of shape ``(C, H, W)``,
            ``(H, W, C)``, or ``(H, W)`` (binary) used to compute ECE.
        n_bins: Number of confidence bins for ECE. Defaults to 10.
        boundary_tolerance: Pixel tolerance for Boundary F1 and Boundary IoU.
            Defaults to 2. Set to ``None`` to skip boundary computation.
        band: 1-based band index when reading raster files. Defaults to 1.
        prob_channel_axis: Optional explicit channel axis (``0`` for CHW or
            ``2``/``-1`` for HWC) for 3D ``probabilities`` (required if
            ``C == H == W`` and layout inference ties).

    Returns:
        Dictionary containing ``confusion_matrix``, ``class_names``,
        ``overall_accuracy``, ``cohen_kappa``, ``producers_accuracy``,
        ``users_accuracy``, ``iou``, ``f1``, ``support``, ``mean_iou``,
        ``mean_f1``, ``mean_producers_accuracy``, ``mean_users_accuracy``,
        ``boundary_f1``, ``boundary_iou``, ``mean_boundary_f1``,
        ``mean_boundary_iou``, ``ece``, and ``per_class``.
    """
    # Enforce strict CRS and transform alignment when both inputs are raster paths
    gt, pred = _load_mask_pair(
        ground_truth, prediction, band=band, require_crs=True, masked=True
    )

    if gt.shape != pred.shape:
        raise ValueError(
            f"Shape mismatch: ground_truth {gt.shape} vs prediction {pred.shape}"
        )

    if boundary_tolerance is not None and boundary_tolerance < 0:
        raise ValueError(f"boundary_tolerance must be >= 0, got {boundary_tolerance}")

    gt, pred, pre_valid = _extract_unmasked_pair(gt, pred, ignore_index)
    valid_mask = pre_valid if pre_valid is not None else np.ones(gt.shape, dtype=bool)

    gt_raw_valid = gt[valid_mask]
    pred_raw_valid = pred[valid_mask]

    if not np.issubdtype(gt.dtype, np.integer):
        if gt_raw_valid.size > 0 and (
            not np.all(np.isfinite(gt_raw_valid))
            or not np.all(gt_raw_valid == np.floor(gt_raw_valid))
        ):
            raise ValueError("ground_truth must contain integer class indices.")
    if not np.issubdtype(pred.dtype, np.integer):
        if pred_raw_valid.size > 0 and (
            not np.all(np.isfinite(pred_raw_valid))
            or not np.all(pred_raw_valid == np.floor(pred_raw_valid))
        ):
            raise ValueError("prediction must contain integer class indices.")

    gt_valid = gt_raw_valid.astype(np.int64)
    pred_valid = pred_raw_valid.astype(np.int64)

    if gt_valid.size > 0 and (gt_valid.min() < 0 or pred_valid.min() < 0):
        raise ValueError("Class indices on valid pixels must be non-negative.")

    if num_classes is None:
        max_val = 0
        if gt_valid.size > 0:
            max_val = max(int(gt_valid.max()), int(pred_valid.max()))
        num_classes = max(2, max_val + 1)
    elif (
        isinstance(num_classes, bool)
        or not isinstance(num_classes, (int, np.integer))
        or num_classes < 2
    ):
        raise ValueError(f"num_classes must be an integer >= 2, got {num_classes!r}")
    num_classes = int(num_classes)

    if num_classes > MAX_CONFUSION_MATRIX_CLASSES:
        raise ValueError(
            f"num_classes ({num_classes}) exceeds MAX_CONFUSION_MATRIX_CLASSES "
            f"({MAX_CONFUSION_MATRIX_CLASSES}) for dense confusion-matrix allocation; "
            "remap sparse class IDs to contiguous indices [0, C-1] before calling "
            "compute_confusion_matrix_report."
        )

    if class_names is not None:
        if len(class_names) != num_classes:
            raise ValueError(
                f"class_names length ({len(class_names)}) must match num_classes ({num_classes})."
            )
        if len(set(class_names)) != len(class_names):
            raise ValueError("class_names must not contain duplicates.")
    names = (
        list(class_names)
        if class_names is not None
        else [f"class_{i}" for i in range(num_classes)]
    )

    if gt_valid.size > 0:
        in_range = (
            (gt_valid >= 0)
            & (gt_valid < num_classes)
            & (pred_valid >= 0)
            & (pred_valid < num_classes)
        )
        if not np.all(in_range):
            raise ValueError(
                f"Class indices must lie in [0, {num_classes - 1}] on valid pixels."
            )
        cm = np.bincount(
            gt_valid * num_classes + pred_valid,
            minlength=num_classes * num_classes,
        ).reshape(num_classes, num_classes)
    else:
        cm = np.zeros((num_classes, num_classes), dtype=np.int64)

    # Build safe integer arrays for boundary and ECE helpers (ignored pixels set to -1)
    gt_int = np.full(gt.shape, -1, dtype=np.int64)
    pred_int = np.full(pred.shape, -1, dtype=np.int64)
    gt_int[valid_mask] = gt_valid
    pred_int[valid_mask] = pred_valid

    from .._cm_utils import confusion_matrix_summary

    cm_stats = confusion_matrix_summary(cm, ignore_index=ignore_index)
    overall_accuracy = cm_stats["overall_accuracy"]
    cohen_kappa = cm_stats["cohen_kappa"]
    row_sum = cm_stats["support"]

    def _to_nan_array(vals: List[Optional[float]]) -> np.ndarray:
        return np.array(
            [np.nan if v is None else float(v) for v in vals], dtype=np.float64
        )

    producers_acc = _to_nan_array(cm_stats["producers_accuracy"])
    users_acc = _to_nan_array(cm_stats["users_accuracy"])
    iou = _to_nan_array(cm_stats["iou"])
    f1 = _to_nan_array(cm_stats["f1"])
    boundary_f1 = np.full(num_classes, np.nan, dtype=np.float64)
    boundary_iou = np.full(num_classes, np.nan, dtype=np.float64)

    can_compute_boundary = gt.ndim == 2 and boundary_tolerance is not None
    if can_compute_boundary:
        for c in range(num_classes):
            if ignore_index is not None and c == ignore_index:
                continue
            if cm[c].sum() + cm[:, c].sum() == 0:
                continue
            bf1_c, biou_c = _compute_boundary_metrics(
                gt_int == c,
                pred_int == c,
                valid_mask if pre_valid is not None else None,
                boundary_tolerance,
            )
            boundary_f1[c] = bf1_c
            boundary_iou[c] = biou_c

    def _safe_nanmean(arr: np.ndarray) -> float:
        valid = arr[~np.isnan(arr)]
        return float(np.mean(valid)) if valid.size > 0 else 0.0

    ece: Optional[float] = None
    if probabilities is not None:
        prob_arr = _load_mask_array(probabilities)
        ece = _compute_ece(
            gt_int,
            prob_arr,
            valid_mask,
            n_bins=n_bins,
            num_classes=num_classes,
            pred=pred_int,
            channel_axis=prob_channel_axis,
        )

    per_class: Dict[str, Dict[str, Any]] = {}
    for c, name in enumerate(names):
        per_class[name] = {
            "iou": None if np.isnan(iou[c]) else float(iou[c]),
            "f1": None if np.isnan(f1[c]) else float(f1[c]),
            "producers_accuracy": (
                None if np.isnan(producers_acc[c]) else float(producers_acc[c])
            ),
            "users_accuracy": (None if np.isnan(users_acc[c]) else float(users_acc[c])),
            "boundary_f1": (
                None if np.isnan(boundary_f1[c]) else float(boundary_f1[c])
            ),
            "boundary_iou": (
                None if np.isnan(boundary_iou[c]) else float(boundary_iou[c])
            ),
            "support": int(row_sum[c]) if c != ignore_index else 0,
        }

    return {
        "confusion_matrix": cm,
        "class_names": names,
        "overall_accuracy": overall_accuracy,
        "cohen_kappa": cohen_kappa,
        "producers_accuracy": producers_acc,
        "users_accuracy": users_acc,
        "iou": iou,
        "f1": f1,
        "support": row_sum.astype(np.int64),
        "mean_iou": _safe_nanmean(iou),
        "mean_f1": _safe_nanmean(f1),
        "mean_producers_accuracy": _safe_nanmean(producers_acc),
        "mean_users_accuracy": _safe_nanmean(users_acc),
        "boundary_f1": boundary_f1,
        "boundary_iou": boundary_iou,
        "mean_boundary_f1": (
            _safe_nanmean(boundary_f1) if can_compute_boundary else None
        ),
        "mean_boundary_iou": (
            _safe_nanmean(boundary_iou) if can_compute_boundary else None
        ),
        "ece": ece,
        "per_class": per_class,
    }


def _extract_polygonal_geometry(geom: Any) -> Any:
    """Return only polygonal components (Polygon/MultiPolygon) with positive area, or None."""
    from shapely.geometry import MultiPolygon, Polygon

    if geom is None or geom.is_empty:
        return None
    gtype = geom.geom_type
    if gtype in ("Polygon", "MultiPolygon"):
        return geom if geom.area > 0 else None
    if gtype == "GeometryCollection":
        polys = []
        for part in geom.geoms:
            sub = _extract_polygonal_geometry(part)
            if sub is not None:
                if sub.geom_type == "Polygon":
                    polys.append(sub)
                else:
                    polys.extend(sub.geoms)
        if not polys:
            return None
        if len(polys) == 1:
            merged = polys[0]
        else:
            # Dissolve overlapping parts: a raw MultiPolygon of them is invalid.
            from shapely.ops import unary_union

            merged = unary_union(polys)
            if merged.geom_type not in ("Polygon", "MultiPolygon"):
                return None
        return merged if merged.area > 0 else None
    return None


def _evaluate_vector_subset(
    pred_geoms: List[Any],
    gt_geoms: List[Any],
    iou_threshold: float,
    compute_hausdorff: bool,
    pred_positions: Optional[List[int]] = None,
    gt_positions: Optional[List[int]] = None,
) -> Dict[str, Any]:
    """Match and score one class (or class-agnostic) subset of polygon geometries."""
    from shapely import STRtree

    n_pred = len(pred_geoms)
    n_gt = len(gt_geoms)
    p_pos = pred_positions if pred_positions is not None else list(range(n_pred))
    g_pos = gt_positions if gt_positions is not None else list(range(n_gt))

    if n_pred == 0 or n_gt == 0:
        return {
            "tp": 0,
            "fp": n_pred,
            "fn": n_gt,
            "precision": 0.0,
            "recall": 0.0,
            "f1": 0.0,
            "mean_matched_iou": 0.0,
            "over_segmentation_error": None,
            "under_segmentation_error": None,
            "split_count": 0,
            "merge_count": 0,
            "mean_hausdorff_distance": None,
            "median_hausdorff_distance": None,
            "max_hausdorff_distance": None,
            "matches": [],
        }

    tree = STRtree(gt_geoms)
    pred_areas = np.array([g.area for g in pred_geoms], dtype=np.float64)
    gt_areas = np.array([g.area for g in gt_geoms], dtype=np.float64)

    candidate_pairs: List[Tuple[float, int, int, float]] = []
    gt_overlap_preds: Dict[int, List[int]] = {}
    pred_overlap_gts: Dict[int, List[int]] = {}

    for p_idx, p_geom in enumerate(pred_geoms):
        p_area = pred_areas[p_idx]
        if p_area <= 0:
            continue
        for g_idx in tree.query(p_geom, predicate="intersects"):
            g_idx_int = int(g_idx)
            g_geom = gt_geoms[g_idx_int]
            g_area = gt_areas[g_idx_int]
            if g_area <= 0:
                continue
            inter_area = p_geom.intersection(g_geom).area
            if inter_area <= 0:
                continue
            union_area = p_area + g_area - inter_area
            iou = float(inter_area / union_area) if union_area > 0 else 0.0

            # Ignore tiny boundary-touching numerical slivers when counting splits/merges
            if (inter_area / p_area >= 0.1) or (inter_area / g_area >= 0.1):
                gt_overlap_preds.setdefault(g_idx_int, []).append(p_idx)
                pred_overlap_gts.setdefault(p_idx, []).append(g_idx_int)

            if iou >= iou_threshold:
                candidate_pairs.append((iou, p_idx, g_idx_int, float(inter_area)))

    # Greedy 1-to-1 matching ordered by descending IoU (ties broken deterministically by input order)
    candidate_pairs.sort(key=lambda item: (-item[0], p_pos[item[1]], g_pos[item[2]]))
    used_pred: set = set()
    used_gt: set = set()
    matches: List[Dict[str, Any]] = []
    over_seg_errors: List[float] = []
    under_seg_errors: List[float] = []
    hausdorff_dists: List[float] = []

    for iou, p_idx, g_idx, inter_area in candidate_pairs:
        if p_idx in used_pred or g_idx in used_gt:
            continue
        used_pred.add(p_idx)
        used_gt.add(g_idx)
        over_seg_errors.append(float(1.0 - inter_area / gt_areas[g_idx]))
        under_seg_errors.append(float(1.0 - inter_area / pred_areas[p_idx]))
        match_entry: Dict[str, Any] = {
            "pred_index": p_pos[p_idx],
            "gt_index": g_pos[g_idx],
            "iou": iou,
        }
        if compute_hausdorff:
            h_dist = float(pred_geoms[p_idx].hausdorff_distance(gt_geoms[g_idx]))
            hausdorff_dists.append(h_dist)
            match_entry["hausdorff_distance"] = h_dist
        matches.append(match_entry)

    tp = len(matches)
    fp = n_pred - tp
    fn = n_gt - tp
    precision = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0
    recall = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
    f1 = (
        float(2.0 * precision * recall / (precision + recall))
        if (precision + recall) > 0
        else 0.0
    )
    mean_matched_iou = float(np.mean([m["iou"] for m in matches])) if tp > 0 else 0.0

    split_count = sum(1 for preds in gt_overlap_preds.values() if len(preds) >= 2)
    merge_count = sum(1 for gts in pred_overlap_gts.values() if len(gts) >= 2)

    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "mean_matched_iou": mean_matched_iou,
        "over_segmentation_error": (
            float(np.mean(over_seg_errors)) if over_seg_errors else None
        ),
        "under_segmentation_error": (
            float(np.mean(under_seg_errors)) if under_seg_errors else None
        ),
        "split_count": split_count,
        "merge_count": merge_count,
        "mean_hausdorff_distance": (
            float(np.mean(hausdorff_dists)) if hausdorff_dists else None
        ),
        "median_hausdorff_distance": (
            float(np.median(hausdorff_dists)) if hausdorff_dists else None
        ),
        "max_hausdorff_distance": (
            float(np.max(hausdorff_dists)) if hausdorff_dists else None
        ),
        "matches": matches,
    }


def evaluate_vector_predictions(
    pred_gdf: Union[str, os.PathLike, Any],
    gt_gdf: Union[str, os.PathLike, Any],
    iou_threshold: float = 0.5,
    class_col: Optional[str] = None,
    pred_class_col: Optional[str] = None,
    gt_class_col: Optional[str] = None,
    compute_hausdorff: bool = True,
    return_matches: bool = False,
) -> Dict[str, Any]:
    """Evaluate predicted polygons against ground-truth vector polygons.

    Performs greedy 1-to-1 IoU matching ordered by descending IoU (with spatial
    indexing and automatic CRS alignment) and reports object-level
    Precision/Recall/F1, mean matched IoU, over/under-segmentation error
    (Clinton et al. area-based OS/US metrics plus split and merge counts), and
    Hausdorff boundary distance. A split is a ground-truth polygon overlapped
    by two or more predictions, and a merge is a prediction overlapping two or
    more ground-truth polygons, where an overlap counts when the intersection
    covers at least 10% of either polygon's area.

    Args:
        pred_gdf: Predicted polygons as a ``geopandas.GeoDataFrame`` or vector
            file path.
        gt_gdf: Ground-truth polygons as a ``geopandas.GeoDataFrame`` or vector
            file path.
        iou_threshold: Minimum polygon IoU required for a true-positive match,
            in ``(0, 1]``. Defaults to 0.5.
        class_col: Optional shared class column name in both datasets for
            class-aware matching and per-class breakdowns.
        pred_class_col: Optional class column name in ``pred_gdf`` (overrides
            ``class_col``).
        gt_class_col: Optional class column name in ``gt_gdf`` (overrides
            ``class_col``).
        compute_hausdorff: Whether to compute Hausdorff boundary distances over
            matched pairs, in CRS units. When the two inputs differ in
            CRS, the projected one is used. Defaults to True.
        return_matches: Whether to include per-match records in the returned
            dictionary under ``"matches"``. ``pred_index`` and ``gt_index``
            are 0-based positional row indices into the input ``pred_gdf`` and
            ``gt_gdf``. Defaults to False.

    Returns:
        Dictionary with ``tp``, ``fp``, ``fn``, ``precision``, ``recall``,
        ``f1``, ``mean_matched_iou``, ``over_segmentation_error``,
        ``under_segmentation_error``, ``split_count``, ``merge_count``,
        ``mean_hausdorff_distance``, ``median_hausdorff_distance``,
        ``max_hausdorff_distance``, ``iou_threshold``, and optionally
        ``per_class`` (when class columns are provided) and ``matches``.
    """
    import geopandas as gpd

    if not np.isfinite(iou_threshold) or not (0.0 < iou_threshold <= 1.0):
        raise ValueError(f"iou_threshold must be in (0, 1], got {iou_threshold!r}.")

    if isinstance(pred_gdf, (str, os.PathLike)):
        pred = gpd.read_file(pred_gdf)
    else:
        pred = pred_gdf.copy()

    if isinstance(gt_gdf, (str, os.PathLike)):
        gt = gpd.read_file(gt_gdf)
    else:
        gt = gt_gdf.copy()

    if (pred.crs is None) != (gt.crs is None):
        raise ValueError(
            "Both pred_gdf and gt_gdf must declare a CRS when either does "
            f"(got pred.crs={pred.crs!r}, gt.crs={gt.crs!r})."
        )
    if pred.crs is not None and gt.crs is not None and pred.crs != gt.crs:
        # Prefer a projected CRS so Hausdorff distances are in linear units
        # rather than degrees.
        if gt.crs.is_geographic and not pred.crs.is_geographic:
            gt = gt.to_crs(pred.crs)
        else:
            pred = pred.to_crs(gt.crs)
    if compute_hausdorff and gt.crs is not None and gt.crs.is_geographic:
        warnings.warn(
            "pred_gdf and gt_gdf use a geographic CRS, so Hausdorff distances "
            "are reported in degrees. Reproject both to a projected CRS for "
            "distances in linear units such as meters.",
            UserWarning,
            stacklevel=2,
        )

    p_col = pred_class_col if pred_class_col is not None else class_col
    g_col = gt_class_col if gt_class_col is not None else class_col
    if (p_col is None) != (g_col is None):
        raise ValueError(
            "Both prediction and ground-truth class columns must be specified together."
        )

    def _clean_frame(
        df: "gpd.GeoDataFrame", col: Optional[str]
    ) -> Tuple[List[Any], List[int], Optional[List[Any]]]:
        if col is not None and col not in df.columns:
            raise ValueError(f"Class column {col!r} not found in GeoDataFrame.")
        import pandas as pd
        from shapely import make_valid

        geoms_out: List[Any] = []
        positions_out: List[int] = []
        classes_out: Optional[List[Any]] = [] if col is not None else None
        for idx in range(len(df)):
            geom = df.geometry.iloc[idx]
            if geom is None or geom.is_empty:
                continue
            if not geom.is_valid:
                geom = make_valid(geom)
            geom = _extract_polygonal_geometry(geom)
            if geom is None:
                continue
            if classes_out is not None:
                cls_val = df[col].iloc[idx]
                if pd.isna(cls_val):
                    raise ValueError(
                        f"Missing class value in column {col!r} at row {idx}."
                    )
                if isinstance(cls_val, np.generic):
                    cls_val = cls_val.item()
                classes_out.append(cls_val)
            geoms_out.append(geom)
            positions_out.append(idx)
        return geoms_out, positions_out, classes_out

    pred_geoms, pred_positions, pred_classes = _clean_frame(pred, p_col)
    gt_geoms, gt_positions, gt_classes = _clean_frame(gt, g_col)

    if p_col is None:
        result = _evaluate_vector_subset(
            pred_geoms,
            gt_geoms,
            iou_threshold,
            compute_hausdorff,
            pred_positions=pred_positions,
            gt_positions=gt_positions,
        )
        result["iou_threshold"] = float(iou_threshold)
        if not return_matches:
            result.pop("matches", None)
        return result

    all_classes = sorted(set(pred_classes) | set(gt_classes), key=lambda x: str(x))
    per_class: Dict[Any, Dict[str, Any]] = {}
    total_tp = total_fp = total_fn = 0
    total_splits = total_merges = 0
    all_ious: List[float] = []
    all_os: List[float] = []
    all_us: List[float] = []
    all_hausdorff: List[float] = []
    all_matches: List[Dict[str, Any]] = []

    pred_by_class: Dict[Any, List[int]] = {}
    for i, c in enumerate(pred_classes):
        pred_by_class.setdefault(c, []).append(i)
    gt_by_class: Dict[Any, List[int]] = {}
    for i, c in enumerate(gt_classes):
        gt_by_class.setdefault(c, []).append(i)

    for cls_val in all_classes:
        p_idx_list = pred_by_class.get(cls_val, [])
        g_idx_list = gt_by_class.get(cls_val, [])
        p_sub = [pred_geoms[i] for i in p_idx_list]
        p_pos_sub = [pred_positions[i] for i in p_idx_list]
        g_sub = [gt_geoms[i] for i in g_idx_list]
        g_pos_sub = [gt_positions[i] for i in g_idx_list]
        sub_res = _evaluate_vector_subset(
            p_sub,
            g_sub,
            iou_threshold,
            compute_hausdorff,
            pred_positions=p_pos_sub,
            gt_positions=g_pos_sub,
        )
        total_tp += sub_res["tp"]
        total_fp += sub_res["fp"]
        total_fn += sub_res["fn"]
        total_splits += sub_res["split_count"]
        total_merges += sub_res["merge_count"]
        for m in sub_res["matches"]:
            all_ious.append(m["iou"])
            if "hausdorff_distance" in m:
                all_hausdorff.append(m["hausdorff_distance"])
            if return_matches:
                all_matches.append({**m, "class": cls_val})
        if sub_res["over_segmentation_error"] is not None:
            # Weight by matched TP count in this class
            all_os.extend([sub_res["over_segmentation_error"]] * sub_res["tp"])
            all_us.extend([sub_res["under_segmentation_error"]] * sub_res["tp"])
        if not return_matches:
            sub_res.pop("matches", None)
        per_class[cls_val] = sub_res

    precision = (
        float(total_tp / (total_tp + total_fp)) if (total_tp + total_fp) > 0 else 0.0
    )
    recall = (
        float(total_tp / (total_tp + total_fn)) if (total_tp + total_fn) > 0 else 0.0
    )
    f1 = (
        float(2.0 * precision * recall / (precision + recall))
        if (precision + recall) > 0
        else 0.0
    )

    out: Dict[str, Any] = {
        "tp": total_tp,
        "fp": total_fp,
        "fn": total_fn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "mean_matched_iou": float(np.mean(all_ious)) if all_ious else 0.0,
        "over_segmentation_error": float(np.mean(all_os)) if all_os else None,
        "under_segmentation_error": float(np.mean(all_us)) if all_us else None,
        "split_count": total_splits,
        "merge_count": total_merges,
        "mean_hausdorff_distance": (
            float(np.mean(all_hausdorff)) if all_hausdorff else None
        ),
        "median_hausdorff_distance": (
            float(np.median(all_hausdorff)) if all_hausdorff else None
        ),
        "max_hausdorff_distance": (
            float(np.max(all_hausdorff)) if all_hausdorff else None
        ),
        "iou_threshold": float(iou_threshold),
        "per_class": per_class,
    }
    if return_matches:
        out["matches"] = all_matches
    return out


_NRMSE_NORMALIZERS = ("range", "std", "mean", "iqr")
_MAX_EXACT_FLOAT64_INT = 1 << 53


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


def _validate_exact_float64_integers(raw_valid: np.ndarray, name: str) -> None:
    """Reject valid 64-bit integers outside the exact float64 range ``[-2**53, 2**53]``."""
    if (
        raw_valid.size == 0
        or not np.issubdtype(raw_valid.dtype, np.integer)
        or raw_valid.dtype.itemsize < 8
    ):
        return
    if np.issubdtype(raw_valid.dtype, np.unsignedinteger):
        out_of_range = bool(np.any(raw_valid > np.uint64(_MAX_EXACT_FLOAT64_INT)))
    else:
        out_of_range = bool(
            np.any(
                (raw_valid > _MAX_EXACT_FLOAT64_INT)
                | (raw_valid < -_MAX_EXACT_FLOAT64_INT)
            )
        )
    if out_of_range:
        raise ValueError(
            f"{name} contains valid integer values outside the exact float64 "
            "range [-2**53, 2**53]; rescale inputs to avoid precision loss."
        )


def _ldexp_or_inf(val: float, shift: int) -> float:
    """Return ``val * 2**shift``, mapping overflow to signed infinity."""
    if val == 0.0 or not math.isfinite(val):
        return val
    try:
        return float(math.ldexp(val, shift))
    except OverflowError:
        return math.copysign(float("inf"), val)


def _scaled_mean(arr: np.ndarray, extra_exp: int = 0) -> float:
    """Return ``mean(arr) * 2**extra_exp`` preserving cancellation without overflow."""
    if arr.size == 0:
        return float("nan")
    flat = np.ravel(arr)
    max_abs = float(np.max(np.abs(flat)))
    if max_abs == 0.0:
        return 0.0
    if not math.isfinite(max_abs):
        return float(np.mean(flat))
    _, shift = math.frexp(max_abs)
    if shift <= -500:
        mean_s = math.fsum(np.ldexp(flat, -shift)) / flat.size
        return _ldexp_or_inf(mean_s, shift + extra_exp)
    try:
        total = math.fsum(flat)
    except OverflowError:
        k = math.frexp(flat.size)[1] + 2
        mean_s = math.fsum(np.ldexp(flat, -k)) / flat.size
        return _ldexp_or_inf(mean_s, k + extra_exp)
    return _ldexp_or_inf(total / flat.size, extra_exp)


def _exact_scaled_sum(arr: np.ndarray, extra_exp: int = 0) -> Tuple[float, int]:
    """Return normalized ``(mantissa, exp)`` for ``sum(arr) * 2**extra_exp``."""
    if arr.size == 0:
        return 0.0, 0
    flat = np.ravel(arr)
    max_abs = float(np.max(np.abs(flat)))
    if max_abs == 0.0:
        return 0.0, 0
    if not math.isfinite(max_abs):
        return float(np.sum(flat)), 0
    _, shift = math.frexp(max_abs)
    if shift <= -500:
        total_s = math.fsum(np.ldexp(flat, -shift))
        if total_s == 0.0:
            return 0.0, 0
        m, e = math.frexp(total_s)
        return m, e + shift + extra_exp
    try:
        total = math.fsum(flat)
    except OverflowError:
        k = math.frexp(flat.size)[1] + 2
        total_s = math.fsum(np.ldexp(flat, -k))
        if total_s == 0.0:
            return 0.0, 0
        m, e = math.frexp(total_s)
        return m, e + k + extra_exp
    if total == 0.0:
        return 0.0, 0
    m, e = math.frexp(total)
    return m, e + extra_exp


def _exact_residual_sum(
    y_pred: np.ndarray, y_true: np.ndarray
) -> Tuple[float, int, Optional[float]]:
    """Return ``(mantissa, exp, exact_total)`` for ``sum(y_pred - y_true)``.

    Feeds ``y_pred`` and ``-y_true`` into a single ``math.fsum`` call so
    cross-element cancellation is exact across finite and overflowing pairs.
    """
    try:
        total = math.fsum(itertools.chain(y_pred, -y_true))
    except OverflowError:
        k = math.frexp(2 * y_pred.size)[1] + 2
        total_s = math.fsum(
            itertools.chain(np.ldexp(y_pred, -k), np.ldexp(-y_true, -k))
        )
        if total_s == 0.0:
            return 0.0, 0, 0.0
        m, e = math.frexp(total_s)
        return m, e + k, None
    if total == 0.0:
        return 0.0, 0, 0.0
    m, e = math.frexp(total)
    return m, e, total


def _centered_deviations(arr: np.ndarray) -> np.ndarray:
    """Return two-pass centered deviations preserving small spreads around large means."""
    mean0 = _scaled_mean(arr)
    shifted = arr - mean0
    return shifted - _scaled_mean(shifted)


def _choose_work_exp(arr: np.ndarray) -> int:
    """Choose a power-of-two scaling exponent keeping *arr* away from over/underflow."""
    max_abs = float(np.max(np.abs(arr)))
    if max_abs == 0.0 or not math.isfinite(max_abs):
        return 0
    _, raw_exp = math.frexp(max_abs)
    if raw_exp >= 1021:
        return 3
    if raw_exp <= -500:
        return raw_exp
    return 0


def _scaled_ratio(num: float, num_exp: int, den: float, den_exp: int) -> float:
    """Return ``(num * 2**num_exp) / (den * 2**den_exp)`` without premature overflow."""
    if num == 0.0:
        return 0.0
    if not math.isfinite(num) or not math.isfinite(den):
        return float(num / den)
    n_m, n_e = math.frexp(num)
    d_m, d_e = math.frexp(den)
    return _ldexp_or_inf(n_m / d_m, (num_exp + n_e) - (den_exp + d_e))


def _scaled_diff_scalars(
    a_val: float, a_exp: int, b_val: float, b_exp: int
) -> Tuple[float, int]:
    """Return normalized ``(mantissa, exp)`` for ``a_val * 2**a_exp - b_val * 2**b_exp``."""
    if a_val == 0.0 and b_val == 0.0:
        return 0.0, 0
    if a_val == 0.0:
        bm, be = math.frexp(-b_val)
        return bm, b_exp + be
    if b_val == 0.0:
        am, ae = math.frexp(a_val)
        return am, a_exp + ae
    am, ae = math.frexp(a_val)
    bm, be = math.frexp(-b_val)
    ta = a_exp + ae
    tb = b_exp + be
    if ta - tb > 60:
        return am, ta
    if tb - ta > 60:
        return bm, tb
    hi = max(ta, tb)
    s = math.ldexp(am, ta - hi) + math.ldexp(bm, tb - hi)
    if s == 0.0:
        return 0.0, 0
    sm, se = math.frexp(s)
    return sm, hi + se


def _scaled_rms_and_mse(
    arr: np.ndarray, extra_exp: int = 0
) -> Tuple[float, float, float, int]:
    """Return ``(rms, mse, rms_unit, total_exp)`` using power-of-two scaling."""
    if arr.size == 0:
        nan = float("nan")
        return nan, nan, nan, 0
    max_abs = float(np.max(np.abs(arr)))
    if max_abs == 0.0:
        return 0.0, 0.0, 0.0, 0
    if not math.isfinite(max_abs):
        inf = float("inf")
        return inf, inf, inf, 0
    _, shift = math.frexp(max_abs)
    u = np.ldexp(arr, -shift)
    mean_u2 = float(np.mean(u * u))
    rms_u = math.sqrt(mean_u2)
    total_exp = shift + extra_exp
    return (
        _ldexp_or_inf(rms_u, total_exp),
        _ldexp_or_inf(mean_u2, 2 * total_exp),
        rms_u,
        total_exp,
    )


def calc_regression_metrics(
    ground_truth: Union[str, os.PathLike, np.ndarray, torch.Tensor],
    prediction: Union[str, os.PathLike, np.ndarray, torch.Tensor],
    nodata: Optional[float] = None,
    band: int = 1,
    nrmse_norm: str = "range",
    ddof: int = 0,
) -> Dict[str, Any]:
    """Calculate continuous regression metrics for raster, array, or tensor pairs.

    Supports GeoTIFF file paths (with CRS/transform alignment validation and
    built-in NoData masking via rasterio), NumPy arrays (including
    :class:`numpy.ma.MaskedArray`), and PyTorch tensors.

    Error sign convention: ``bias = mean(prediction - ground_truth)`` so
    positive values indicate over-prediction and ``rmse**2 == bias**2 + ubrmse**2``.

    Args:
        ground_truth: Reference continuous target values (path, array, or tensor).
        prediction: Predicted continuous values with the same shape as
            ``ground_truth``.
        nodata: Optional explicit sentinel value to exclude from both inputs
            (matched in each input's original dtype and NaN-safe). GeoTIFF
            internal NoData masks and non-finite values (``NaN``, ``Inf``) are
            always excluded.
        band: 1-based band index when reading from raster file paths.
        nrmse_norm: Normalization denominator for ``nrmse``. One of
            ``"range"`` (max - min), ``"std"`` (standard deviation using
            ``ddof``), ``"mean"`` (``abs(mean(y_true))``), or ``"iqr"``
            (Q75 - Q25). Defaults to ``"range"``.
        ddof: Delta degrees of freedom for reference standard deviation used in
            ``rpd`` and ``nrmse_norm="std"``. Must be ``0`` or ``1``.

    Returns:
        Dict with keys ``count``, ``rmse``, ``mae``, ``mse``, ``bias``,
        ``ubrmse``, ``r2``, ``pearson_r``, ``ccc`` (Lin's Concordance
        Correlation Coefficient), ``rpd``, ``rpiq``, and ``nrmse``.

    Raises:
        ValueError: If parameters are invalid, shapes differ, valid 64-bit
            integer values fall outside ``[-2**53, 2**53]``, or both raster
            paths are georeferenced with mismatched CRS or transforms.
    """
    if isinstance(band, bool) or not isinstance(band, (int, np.integer)) or band < 1:
        raise ValueError(f"band must be a positive integer >= 1, got {band!r}.")
    band_int = int(band)

    if nrmse_norm not in _NRMSE_NORMALIZERS:
        raise ValueError(
            f"Unsupported nrmse_norm {nrmse_norm!r}. "
            f"Choose from: {', '.join(_NRMSE_NORMALIZERS)}."
        )

    if (
        isinstance(ddof, bool)
        or not isinstance(ddof, (int, np.integer))
        or int(ddof) not in (0, 1)
    ):
        raise ValueError(f"ddof must be 0 or 1, got {ddof!r}.")
    ddof_int = int(ddof)

    if nodata is not None and (
        isinstance(nodata, bool) or not isinstance(nodata, numbers.Real)
    ):
        raise ValueError(f"nodata must be a real number or None, got {nodata!r}.")

    gt_raw, pred_raw = _load_mask_pair(
        ground_truth, prediction, band=band_int, require_crs=False, masked=True
    )
    if gt_raw.shape != pred_raw.shape:
        raise ValueError(
            f"Shape mismatch: ground_truth {gt_raw.shape} vs prediction {pred_raw.shape}"
        )

    gt_raw_data = np.ma.getdata(gt_raw)
    pred_raw_data = np.ma.getdata(pred_raw)

    # Match explicit NoData in each input's original dtype before float64 upcast.
    gt_nd_mask = (
        _nodata_equals_native(gt_raw_data, nodata) if nodata is not None else None
    )
    pred_nd_mask = (
        _nodata_equals_native(pred_raw_data, nodata) if nodata is not None else None
    )

    gt_data = np.asarray(gt_raw_data, dtype=np.float64)
    pred_data = np.asarray(pred_raw_data, dtype=np.float64)

    valid_mask = np.isfinite(gt_data) & np.isfinite(pred_data)
    if np.ma.isMaskedArray(gt_raw):
        valid_mask &= ~np.ma.getmaskarray(gt_raw)
    if np.ma.isMaskedArray(pred_raw):
        valid_mask &= ~np.ma.getmaskarray(pred_raw)
    if gt_nd_mask is not None and pred_nd_mask is not None:
        valid_mask &= (~gt_nd_mask) & (~pred_nd_mask)

    _validate_exact_float64_integers(gt_raw_data[valid_mask], "ground_truth")
    _validate_exact_float64_integers(pred_raw_data[valid_mask], "prediction")

    y_true = gt_data[valid_mask]
    y_pred = pred_data[valid_mask]
    count = int(y_true.size)

    nan = float("nan")
    if count == 0:
        return {
            "count": 0,
            "rmse": nan,
            "mae": nan,
            "mse": nan,
            "bias": nan,
            "ubrmse": nan,
            "r2": nan,
            "pearson_r": nan,
            "ccc": nan,
            "rpd": nan,
            "rpiq": nan,
            "nrmse": nan,
        }

    exact_match = bool(np.array_equal(y_true, y_pred))

    # Compute the exact signed residual sum in one math.fsum pass across all
    # elements so cancellation holds across finite and overflowing pairs, while
    # keeping original-scale residuals wherever subtraction is finite.
    if exact_match:
        bias = 0.0
        mae = 0.0
        rmse = 0.0
        mse = 0.0
        ubrmse = 0.0
        rmse_u = 0.0
        rmse_exp = 0
        bias_sum_m = 0.0
        bias_sum_e = 0
    else:
        bias_sum_m, bias_sum_e, bias_exact_total = _exact_residual_sum(y_pred, y_true)
        bias = (
            bias_exact_total / count
            if bias_exact_total is not None
            else _ldexp_or_inf(bias_sum_m / count, bias_sum_e)
        )
        with np.errstate(over="ignore"):
            raw_diff = y_pred - y_true
        overflow_mask = ~np.isfinite(raw_diff)
        if not np.any(overflow_mask):
            mae = _scaled_mean(np.abs(raw_diff))
            rmse, mse, rmse_u, rmse_exp = _scaled_rms_and_mse(raw_diff)
            diff_const = bool(np.all(raw_diff == raw_diff[0]))
            if diff_const:
                ubrmse = 0.0
            else:
                # Scale before two-pass centering so subnormal bias and small
                # spreads around large offsets are both preserved.
                max_abs_diff = float(np.max(np.abs(raw_diff)))
                _, diff_shift = math.frexp(max_abs_diff)
                diff_u = np.ldexp(raw_diff, -diff_shift)
                ubrmse = _scaled_rms_and_mse(_centered_deviations(diff_u), diff_shift)[
                    0
                ]
        else:
            over_d = np.ldexp(y_pred[overflow_mask], -3) - np.ldexp(
                y_true[overflow_mask], -3
            )
            fin_d = raw_diff[~overflow_mask]

            abs_over_m, abs_over_e = _exact_scaled_sum(np.abs(over_d), 3)
            abs_fin_m, abs_fin_e = _exact_scaled_sum(np.abs(fin_d), 0)
            abs_sum_m, abs_sum_e = _scaled_diff_scalars(
                abs_over_m, abs_over_e, -abs_fin_m, abs_fin_e
            )
            mae = _ldexp_or_inf(abs_sum_m / count, abs_sum_e)

            diff_3 = np.ldexp(raw_diff, -3)
            diff_3[overflow_mask] = over_d
            rmse, mse, rmse_u, rmse_exp = _scaled_rms_and_mse(diff_3, 3)
            diff_const = bool(np.all(overflow_mask) and np.all(over_d == over_d[0]))
            ubrmse = (
                0.0
                if diff_const
                else _scaled_rms_and_mse(_centered_deviations(diff_3), 3)[0]
            )

    # Scale each operand independently for means, deviations, IQR, range, and CCC.
    t_exp = _choose_work_exp(y_true)
    p_exp = _choose_work_exp(y_pred)
    yt_own = y_true if t_exp == 0 else np.ldexp(y_true, -t_exp)
    yp_own = y_pred if p_exp == 0 else np.ldexp(y_pred, -p_exp)

    # Detect exact constancy directly to avoid mean-reduction rounding residuals.
    y_const = bool(np.all(y_true == y_true[0]))
    p_const = bool(np.all(y_pred == y_pred[0]))
    y_mean_w = float(yt_own[0]) if y_const else _scaled_mean(yt_own)
    dt_own = np.zeros_like(yt_own) if y_const else _centered_deviations(yt_own)
    dp_own = np.zeros_like(yp_own) if p_const else _centered_deviations(yp_own)

    _, _, sd_t_u, sd_t_exp = (
        (0.0, 0.0, 0.0, 0) if y_const else _scaled_rms_and_mse(dt_own, t_exp)
    )

    if y_const:
        r2 = 1.0 if exact_match else nan
    elif exact_match:
        r2 = 1.0
    elif sd_t_u > 0.0:
        ratio = _scaled_ratio(rmse_u, rmse_exp, sd_t_u, sd_t_exp)
        with np.errstate(over="ignore"):
            r2 = float(1.0 - ratio * ratio)
    else:
        r2 = nan

    dt_u: Optional[np.ndarray] = None
    dp_u: Optional[np.ndarray] = None
    et = t_exp
    ep = p_exp
    if not y_const:
        max_dt = float(np.max(np.abs(dt_own)))
        if max_dt > 0.0:
            _, t_dev_exp = math.frexp(max_dt)
            dt_u = np.ldexp(dt_own, -t_dev_exp)
            et = t_exp + t_dev_exp
    if not p_const:
        max_dp = float(np.max(np.abs(dp_own)))
        if max_dp > 0.0:
            _, p_dev_exp = math.frexp(max_dp)
            dp_u = np.ldexp(dp_own, -p_dev_exp)
            ep = p_exp + p_dev_exp

    if dt_u is None or dp_u is None:
        pearson_r = nan
    else:
        norm_t = math.sqrt(float(np.sum(dt_u * dt_u)))
        norm_p = math.sqrt(float(np.sum(dp_u * dp_u)))
        pearson_r = float(
            np.clip(float(np.sum(dt_u * dp_u)) / norm_t / norm_p, -1.0, 1.0)
        )

    if y_const and p_const:
        ccc = 1.0 if exact_match else 0.0
    elif dt_u is None or dp_u is None:
        ccc = 0.0
    else:
        v_t = float(np.mean(dt_u * dt_u))
        v_p = float(np.mean(dp_u * dp_u))
        cov_u = _scaled_mean(dt_u * dp_u)
        if bias_sum_m == 0.0:
            md_u, em = 0.0, 0
        else:
            md_m, md_e = math.frexp(bias_sum_m / count)
            md_u, em = md_m, bias_sum_e + md_e
        active_exps = [et, ep] + ([em] if md_u != 0.0 else [])
        big_e = max(active_exps)
        denom_u = (
            _ldexp_or_inf(v_t, 2 * (et - big_e))
            + _ldexp_or_inf(v_p, 2 * (ep - big_e))
            + (_ldexp_or_inf(md_u * md_u, 2 * (em - big_e)) if md_u != 0.0 else 0.0)
        )
        if denom_u > 0.0:
            ccc = float(
                np.clip(
                    _scaled_ratio(2.0 * cov_u, et + ep, denom_u, 2 * big_e),
                    -1.0,
                    1.0,
                )
            )
        else:
            ccc = 1.0 if exact_match else nan

    if count <= ddof_int:
        sd_true_u = nan
        sd_true_exp = 0
    elif y_const:
        sd_true_u = 0.0
        sd_true_exp = 0
    elif ddof_int == 0:
        sd_true_u = sd_t_u
        sd_true_exp = sd_t_exp
    else:
        sd_true_u = sd_t_u * math.sqrt(count / (count - 1))
        sd_true_exp = sd_t_exp

    if y_const or math.isnan(sd_true_u):
        rpd = nan
    elif rmse_u == 0.0:
        rpd = float("inf") if sd_true_u > 0.0 else nan
    else:
        rpd = _scaled_ratio(sd_true_u, sd_true_exp, rmse_u, rmse_exp)

    if y_const:
        iqr_w = 0.0
        val_range_w = 0.0
    else:
        yt_anchor = float(np.partition(yt_own, yt_own.size // 2)[yt_own.size // 2])
        q75_s, q25_s = np.percentile(yt_own - yt_anchor, [75.0, 25.0])
        iqr_w = float(q75_s - q25_s)
        val_range_w = float(np.max(yt_own) - np.min(yt_own))

    if y_const:
        rpiq = nan
    elif rmse_u == 0.0:
        rpiq = float("inf") if iqr_w > 0.0 else nan
    else:
        rpiq = _scaled_ratio(iqr_w, t_exp, rmse_u, rmse_exp)

    if nrmse_norm == "range":
        denom_u, denom_exp = val_range_w, t_exp
    elif nrmse_norm == "std":
        denom_u, denom_exp = (0.0, 0) if y_const else (sd_true_u, sd_true_exp)
    elif nrmse_norm == "mean":
        denom_u, denom_exp = abs(y_mean_w), t_exp
    else:
        denom_u, denom_exp = iqr_w, t_exp

    if math.isfinite(denom_u) and denom_u > 0.0:
        nrmse = (
            0.0
            if rmse_u == 0.0
            else _scaled_ratio(rmse_u, rmse_exp, denom_u, denom_exp)
        )
    else:
        nrmse = nan

    return {
        "count": count,
        "rmse": rmse,
        "mae": mae,
        "mse": mse,
        "bias": bias,
        "ubrmse": ubrmse,
        "r2": r2,
        "pearson_r": pearson_r,
        "ccc": ccc,
        "rpd": rpd,
        "rpiq": rpiq,
        "nrmse": nrmse,
    }
