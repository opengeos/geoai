"""
Landcover Classification Training Module

This module extends the base geoai training functionality with specialized
components for discrete landcover classification, including:
- Enhanced loss functions with boundary weighting
- Per-class frequency weighting for imbalanced datasets
- Configurable ignore_index handling
- Additional validation metrics

Key Features:
- Maintains full compatibility with base geoai workflow
- Adds optional advanced loss computation modes
- Provides flexible ignore_index configuration
- Optimized for multi-class landcover segmentation

Author: ValHab Project
Date: November 2025
"""

import logging
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

logger = logging.getLogger(__name__)


from geoai._torch_io import _safe_torch_load


def _accumulate_sparse_counts(
    preds: torch.Tensor,
    targets: torch.Tensor,
    num_classes: int,
    bg_class: int,
    resolved_ignore: Optional[int],
    tp: torch.Tensor,
    fn: torch.Tensor,
    fp_sparse: torch.Tensor,
) -> None:
    """Accumulate per-class sparse TP, FN, and FP counts in-place without host syncs."""
    if preds.shape != targets.shape:
        raise ValueError(f"Shape mismatch: pred {preds.shape}, target {targets.shape}")

    labeled_mask = targets != bg_class
    if resolved_ignore is not None:
        labeled_mask = labeled_mask & (targets != resolved_ignore)

    for cls in range(num_classes):
        if cls == bg_class or (resolved_ignore is not None and cls == resolved_ignore):
            continue
        pred_cls = preds == cls
        target_cls = targets == cls
        tp[cls] += (pred_cls & target_cls).sum()
        fn[cls] += (target_cls & ~pred_cls).sum()
        fp_sparse[cls] += (pred_cls & ~target_cls & labeled_mask).sum()


def _resolve_ignore_index(ignore_index: Union[int, bool, None]) -> Optional[int]:
    """Normalize an ignore_index argument.

    In Python, ``bool`` is a subclass of ``int`` (so ``isinstance(False, int)``
    is ``True`` and ``False == 0``). Return ``None`` when ``ignore_index`` is
    ``None`` or a boolean, and ``int(ignore_index)`` otherwise.
    """
    if ignore_index is None or isinstance(ignore_index, bool):
        return None
    return int(ignore_index)


def _one_hot_with_ignore(
    targets: torch.Tensor, num_classes: int, ignore_index: int = -100
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Convert class-index targets to one-hot encoding, masking ignored pixels.

    Args:
        targets: Ground truth tensor of shape (N, H, W) with class indices.
        num_classes: Number of classes.
        ignore_index: Target value that should be ignored.

    Returns:
        Tuple of (one_hot, valid_mask) where one_hot has shape (N, C, H, W)
        and valid_mask has shape (N, H, W).
    """
    valid_mask = targets != ignore_index
    safe_targets = targets.clone()
    safe_targets[~valid_mask] = 0
    one_hot = F.one_hot(safe_targets, num_classes)  # (N, H, W, C)
    one_hot = one_hot.permute(0, 3, 1, 2).float()  # (N, C, H, W)
    one_hot = one_hot * valid_mask.unsqueeze(1)
    return one_hot, valid_mask


class FocalLoss(nn.Module):
    """
    Focal Loss for addressing class imbalance in segmentation.

    Reference: Lin, T. Y., Goyal, P., Girshick, R., He, K., & Dollár, P. (2017).
    Focal loss for dense object detection. ICCV.

    Args:
        alpha: Weighting factor in range (0,1) to balance positive/negative examples
        gamma: Exponent of the modulating factor (1 - p_t)^gamma
        ignore_index: Specifies a target value that is ignored
        reduction: Specifies the reduction to apply to the output
        weight: Manual rescaling weight given to each class
    """

    def __init__(
        self, alpha=1.0, gamma=2.0, ignore_index=-100, reduction="mean", weight=None
    ):
        super(FocalLoss, self).__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.ignore_index = ignore_index
        self.reduction = reduction
        self.weight = weight

    def forward(self, inputs, targets):
        """
        Forward pass of focal loss.

        Args:
            inputs: Predictions (N, C, H, W) where C = number of classes
            targets: Ground truth (N, H, W) with class indices

        Returns:
            Loss value
        """
        # Compute unweighted CE to obtain true class probability p_t
        ce_unweighted = F.cross_entropy(
            inputs,
            targets,
            ignore_index=self.ignore_index,
            reduction="none",
        )
        p_t = torch.exp(-ce_unweighted)

        # Apply class weights separately so weights do not distort p_t
        if self.weight is not None:
            ce_loss = F.cross_entropy(
                inputs,
                targets,
                weight=self.weight.to(inputs.device),
                ignore_index=self.ignore_index,
                reduction="none",
            )
        else:
            ce_loss = ce_unweighted

        # Calculate focal loss
        focal_loss = self.alpha * (1.0 - p_t) ** self.gamma * ce_loss

        # Apply reduction
        if self.reduction == "mean":
            valid = targets != self.ignore_index
            if valid.any():
                return focal_loss[valid].mean()
            return focal_loss.mean()
        elif self.reduction == "sum":
            return focal_loss.sum()
        else:
            return focal_loss


class LandcoverCrossEntropyLoss(nn.Module):
    """
    Enhanced CrossEntropyLoss with optional ignore_index and class weights.

    This extends the standard CrossEntropyLoss with more flexible ignore_index
    handling, specifically designed for landcover classification tasks.

    Args:
        weight: Manual rescaling weight given to each class
        ignore_index: Specifies a target value that is ignored.
            - False: No values ignored (standard behavior)
            - int: Specific class index to ignore (e.g., 0 for background)
        reduction: Specifies the reduction to apply ('mean', 'sum', 'none')
    """

    def __init__(
        self,
        weight: Optional[torch.Tensor] = None,
        ignore_index: Union[int, bool] = False,
        reduction: str = "mean",
    ):
        super().__init__()
        self.weight = weight
        # Convert ignore_index: int stays as-is, bool/None becomes -100 (PyTorch default)
        resolved = _resolve_ignore_index(ignore_index)
        self.ignore_index = resolved if resolved is not None else -100
        self.reduction = reduction

    def forward(self, input: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """
        Compute cross entropy loss.

        Args:
            input: Predictions (N, C, H, W) where C = number of classes
            target: Ground truth (N, H, W) with class indices

        Returns:
            Loss value
        """
        if not torch.any(target != self.ignore_index):
            zero_scalar = input.reshape(-1)[:0].sum()
            if self.reduction == "none":
                return torch.zeros_like(target, dtype=input.dtype) + zero_scalar
            return zero_scalar
        return F.cross_entropy(
            input,
            target,
            weight=self.weight,
            ignore_index=self.ignore_index,
            reduction=self.reduction,
        )


class DiceLoss(nn.Module):
    """Dice loss for semantic segmentation.

    Computes the Sørensen–Dice coefficient between predictions and targets,
    which measures region overlap. Effective for class-imbalanced datasets
    because it evaluates per-class overlap rather than per-pixel accuracy.

    Args:
        smooth: Smoothing constant to avoid division by zero.
        ignore_index: Target value that is ignored and does not contribute
            to the loss.
        reduction: Reduction to apply: ``"mean"`` averages per-class losses,
            ``"sum"`` sums them.
        weight: Optional per-class weights tensor of shape ``(C,)``.
    """

    def __init__(
        self,
        smooth: float = 1.0,
        ignore_index: int = -100,
        reduction: str = "mean",
        weight: Optional[torch.Tensor] = None,
    ):
        super().__init__()
        self.smooth = smooth
        self.ignore_index = ignore_index
        self.reduction = reduction
        self.weight = weight

    def forward(self, inputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """Compute Dice loss.

        Args:
            inputs: Predictions of shape ``(N, C, H, W)`` (logits).
            targets: Ground truth of shape ``(N, H, W)`` with class indices.

        Returns:
            Scalar loss when ``reduction`` is ``"mean"`` or ``"sum"``,
            or a per-class tensor of shape ``(C,)`` when ``"none"``.
        """
        num_classes = inputs.shape[1]
        one_hot, valid_mask = _one_hot_with_ignore(
            targets, num_classes, self.ignore_index
        )
        probs = F.softmax(inputs, dim=1)
        probs = probs * valid_mask.unsqueeze(1)  # zero out ignored pixels

        dims = (0, 2, 3)  # reduce over batch and spatial dims
        intersection = (probs * one_hot).sum(dim=dims)
        cardinality = probs.sum(dim=dims) + one_hot.sum(dim=dims)
        dice = (2.0 * intersection + self.smooth) / (cardinality + self.smooth)
        loss = 1.0 - dice  # (C,)

        if self.weight is not None:
            w = self.weight.to(loss.device)
            loss = loss * w

        if self.reduction == "mean":
            return loss.mean()
        elif self.reduction == "sum":
            return loss.sum()
        elif self.reduction == "none":
            return loss
        raise ValueError(f"Unknown reduction: {self.reduction!r}")


class TverskyLoss(nn.Module):
    """Tversky loss for semantic segmentation.

    Generalises the Dice loss by allowing asymmetric weighting of false
    positives and false negatives.  Setting ``alpha = beta = 0.5`` recovers
    the standard Dice loss.  Increasing ``beta`` relative to ``alpha``
    penalises false negatives more, which improves recall on rare classes.

    Reference:
        Salehi, S. S. M., Erdogmus, D., & Gholipour, A. (2017).
        Tversky loss function for image segmentation using 3D fully
        convolutional deep networks. *MLMI Workshop, MICCAI*.

    Args:
        alpha: Weight for false positives.
        beta: Weight for false negatives.
        smooth: Smoothing constant to avoid division by zero.
        ignore_index: Target value that is ignored.
        reduction: ``"mean"`` or ``"sum"`` over classes.
        weight: Optional per-class weights tensor of shape ``(C,)``.
    """

    def __init__(
        self,
        alpha: float = 0.5,
        beta: float = 0.5,
        smooth: float = 1.0,
        ignore_index: int = -100,
        reduction: str = "mean",
        weight: Optional[torch.Tensor] = None,
    ):
        super().__init__()
        self.alpha = alpha
        self.beta = beta
        self.smooth = smooth
        self.ignore_index = ignore_index
        self.reduction = reduction
        self.weight = weight

    def forward(self, inputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """Compute Tversky loss.

        Args:
            inputs: Predictions of shape ``(N, C, H, W)`` (logits).
            targets: Ground truth of shape ``(N, H, W)`` with class indices.

        Returns:
            Scalar loss when ``reduction`` is ``"mean"`` or ``"sum"``,
            or a per-class tensor of shape ``(C,)`` when ``"none"``.
        """
        num_classes = inputs.shape[1]
        one_hot, valid_mask = _one_hot_with_ignore(
            targets, num_classes, self.ignore_index
        )
        probs = F.softmax(inputs, dim=1)
        probs = probs * valid_mask.unsqueeze(1)  # zero out ignored pixels

        dims = (0, 2, 3)
        tp = (probs * one_hot).sum(dim=dims)
        fp = (probs * (1.0 - one_hot)).sum(dim=dims)
        fn = ((1.0 - probs) * one_hot).sum(dim=dims)
        tversky = (tp + self.smooth) / (
            tp + self.alpha * fp + self.beta * fn + self.smooth
        )
        loss = 1.0 - tversky  # (C,)

        if self.weight is not None:
            w = self.weight.to(loss.device)
            loss = loss * w

        if self.reduction == "mean":
            return loss.mean()
        elif self.reduction == "sum":
            return loss.sum()
        elif self.reduction == "none":
            return loss
        raise ValueError(f"Unknown reduction: {self.reduction!r}")


class UnifiedFocalLoss(nn.Module):
    """Unified Focal Loss combining distribution-based and region-based losses.

    Implements the framework from Yeung et al. (2021) which unifies focal
    cross-entropy (distribution-based) and focal Tversky (region-based) losses
    into a single compound loss.  This is particularly effective for semantic
    segmentation with severe class imbalance.

    The combined loss is::

        L = lambda_ * L_dist + (1 - lambda_) * L_region

    where ``L_dist`` is focal cross-entropy and ``L_region`` is focal Tversky.

    Reference:
        Yeung, M., Sala, E., Schönlieb, C.-B., & Rundo, L. (2021).
        Unified Focal loss: Generalising Dice and cross entropy-based losses
        to handle class imbalanced medical image segmentation.
        *Computerized Medical Imaging and Graphics*, 95, 102026.

    Note:
        Inspired by the implementation in the
        `terrainseg <https://github.com/maxwell-geospatial/terrainseg>`_
        package by Maxwell (2026).

    Args:
        lambda_: Balance between distribution and region components.
            ``1.0`` = pure focal CE, ``0.0`` = pure focal Tversky.
        gamma: Focusing parameter for both components.  Higher values
            down-weight easy examples more aggressively.
        delta: Tversky false-negative weight; false-positive weight is
            ``1 - delta``.  Values > 0.5 emphasise recall.
        smooth: Smoothing constant for the Tversky denominator.
        ignore_index: Target value that is ignored.
        weight: Per-class weights for the distribution (focal CE) component.
        region_weight: Per-class weights for the region (focal Tversky)
            component.  Falls back to ``weight`` if *None*.
        use_log_cosh: Apply ``log(cosh(loss))`` for gradient smoothing.
    """

    def __init__(
        self,
        lambda_: float = 0.5,
        gamma: float = 0.75,
        delta: float = 0.6,
        smooth: float = 1.0,
        ignore_index: int = -100,
        weight: Optional[torch.Tensor] = None,
        region_weight: Optional[torch.Tensor] = None,
        use_log_cosh: bool = False,
    ):
        super().__init__()
        self.lambda_ = lambda_
        self.gamma = gamma
        self.delta = delta
        self.smooth = smooth
        self.ignore_index = ignore_index
        self.weight = weight
        self.region_weight = region_weight
        self.use_log_cosh = use_log_cosh

    def forward(self, inputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """Compute unified focal loss.

        Args:
            inputs: Predictions of shape ``(N, C, H, W)`` (logits).
            targets: Ground truth of shape ``(N, H, W)`` with class indices.

        Returns:
            Scalar loss value.
        """
        # Distribution component: focal cross-entropy
        ce_unweighted = F.cross_entropy(
            inputs,
            targets,
            ignore_index=self.ignore_index,
            reduction="none",
        )
        p_t = torch.exp(-ce_unweighted)
        if self.weight is not None:
            ce = F.cross_entropy(
                inputs,
                targets,
                weight=self.weight.to(inputs.device),
                ignore_index=self.ignore_index,
                reduction="none",
            )
        else:
            ce = ce_unweighted
        focal_ce = ((1.0 - p_t) ** self.gamma) * ce

        # Mean over valid pixels
        valid = targets != self.ignore_index
        if valid.any():
            dist_loss = focal_ce[valid].mean()
        else:
            dist_loss = focal_ce.mean()

        # Region component: focal Tversky
        num_classes = inputs.shape[1]
        one_hot, valid_mask = _one_hot_with_ignore(
            targets, num_classes, self.ignore_index
        )
        probs = F.softmax(inputs, dim=1)
        probs = probs * valid_mask.unsqueeze(1)  # zero out ignored pixels

        dims = (0, 2, 3)
        tp = (probs * one_hot).sum(dim=dims)
        fp = (probs * (1.0 - one_hot)).sum(dim=dims)
        fn = ((1.0 - probs) * one_hot).sum(dim=dims)
        tversky = (tp + self.smooth) / (
            tp + (1.0 - self.delta) * fp + self.delta * fn + self.smooth
        )
        focal_tversky = (1.0 - tversky).clamp(min=1e-7) ** self.gamma  # (C,)

        rw = self.region_weight if self.region_weight is not None else self.weight
        if rw is not None:
            rw = rw.to(focal_tversky.device)
            focal_tversky = focal_tversky * rw

        region_loss = focal_tversky.mean()

        # --- Combine ---
        loss = self.lambda_ * dist_loss + (1.0 - self.lambda_) * region_loss

        if self.use_log_cosh:
            # Numerically stable log-cosh: |x| + softplus(-2|x|) - log(2)
            abs_loss = torch.abs(loss)
            loss = abs_loss + F.softplus(-2.0 * abs_loss) - 0.6931471805599453

        return loss


def landcover_iou(
    pred: torch.Tensor,
    target: torch.Tensor,
    num_classes: int,
    ignore_index: Union[int, bool] = False,
    smooth: float = 1e-6,
    mode: str = "mean",
    boundary_weight_map: Optional[torch.Tensor] = None,
    background_class: Optional[int] = None,
) -> Union[float, Tuple[float, List[float], List[int]]]:
    """
    Calculate IoU for landcover classification with multiple weighting options.

    Supports four IoU calculation modes:
    1. "mean": Simple mean IoU across all classes
    2. "perclass_frequency": Weight by per-class pixel frequency
    3. "boundary_weighted": Weight by distance to class boundaries
    4. "sparse_labels": For incomplete ground truth - only penalize FP where GT is positive
       (does NOT penalize predictions in unlabeled/background areas)

    Args:
        pred: Predicted classes (N, H, W) or logits (N, C, H, W)
        target: Ground truth (N, H, W)
        num_classes: Number of classes
        ignore_index: Class index to ignore (default: None)
        smooth: Smoothing factor to avoid division by zero
        mode: IoU calculation mode ("mean", "perclass_frequency", "boundary_weighted", "sparse_labels")
        boundary_weight_map: Optional boundary weights (N, H, W)
        background_class: Background/unlabeled class for sparse_labels mode (default: 0)

    Returns:
        If mode == "mean": float (mean IoU)
        If mode == "perclass_frequency": tuple (weighted IoU, per-class IoUs, class counts)
        If mode == "boundary_weighted": float (boundary-weighted IoU)
        If mode == "sparse_labels": tuple (sparse IoU, per-class IoUs, per-class recall, per-class precision)
    """

    # Convert logits to class predictions if needed
    if pred.dim() == 4:
        pred = torch.argmax(pred, dim=1)

    # Ensure correct shape
    if pred.shape != target.shape:
        raise ValueError(f"Shape mismatch: pred {pred.shape}, target {target.shape}")

    # Create mask for valid pixels
    # Handle ignore_index: int means specific class, bool/None means don't ignore
    resolved_ignore = _resolve_ignore_index(ignore_index)
    if resolved_ignore is not None:
        valid_mask = target != resolved_ignore
    else:
        # ignore_index is False or None; do not ignore anything
        valid_mask = torch.ones_like(target, dtype=torch.bool)

    # Simple mean IoU
    if mode == "mean":
        ious = []
        for cls in range(num_classes):
            if resolved_ignore is not None and cls == resolved_ignore:
                continue

            pred_cls = (pred == cls) & valid_mask
            target_cls = (target == cls) & valid_mask

            intersection = (pred_cls & target_cls).sum().float()
            union = (pred_cls | target_cls).sum().float()

            if union > 0:
                iou = (intersection + smooth) / (union + smooth)
                ious.append(iou.item())

        return sum(ious) / len(ious) if ious else 0.0

    # Per-class frequency weighted IoU
    elif mode == "perclass_frequency":
        ious = []
        class_counts = []

        # Filter out ignore_index from target
        if resolved_ignore is not None:
            target_filtered = target[valid_mask]
            pred_filtered = pred[valid_mask]
        else:
            target_filtered = target.reshape(-1)
            pred_filtered = pred.reshape(-1)

        total_valid_pixels = target_filtered.numel()

        for cls in range(num_classes):
            if resolved_ignore is not None and cls == resolved_ignore:
                continue

            pred_cls = pred_filtered == cls
            target_cls = target_filtered == cls

            intersection = (pred_cls & target_cls).sum().float()
            union = (pred_cls | target_cls).sum().float()

            class_pixel_count = target_cls.sum().item()

            if union > 0:
                iou = (intersection + smooth) / (union + smooth)
                ious.append(iou.item())
                class_counts.append(class_pixel_count)
            else:
                ious.append(0.0)
                class_counts.append(0)

        # Calculate frequency-weighted IoU
        if sum(class_counts) > 0:
            weights = [count / total_valid_pixels for count in class_counts]
            weighted_iou = sum(iou * weight for iou, weight in zip(ious, weights))
        else:
            weighted_iou = 0.0

        return weighted_iou, ious, class_counts

    # Boundary-weighted IoU
    elif mode == "boundary_weighted":
        if boundary_weight_map is None:
            raise ValueError("boundary_weight_map required for boundary_weighted mode")

        ious = []
        weights = []

        for cls in range(num_classes):
            if resolved_ignore is not None and cls == resolved_ignore:
                continue

            pred_cls = (pred == cls) & valid_mask
            target_cls = (target == cls) & valid_mask

            # Weight by boundary map
            weighted_intersection = (
                pred_cls & target_cls
            ).float() * boundary_weight_map
            weighted_union = (pred_cls | target_cls).float() * boundary_weight_map

            intersection_sum = weighted_intersection.sum()
            union_sum = weighted_union.sum()

            if union_sum > 0:
                iou = (intersection_sum + smooth) / (union_sum + smooth)
                weight = union_sum.item()
                ious.append(iou.item())
                weights.append(weight)

        if sum(weights) > 0:
            weighted_iou = sum(iou * w for iou, w in zip(ious, weights)) / sum(weights)
        else:
            weighted_iou = 0.0

        return weighted_iou

    # Sparse labels IoU - for incomplete ground truth
    # Key insight: background (0) means "unlabeled", not "definitely not this class"
    # So we DON'T penalize predictions in background areas
    elif mode == "sparse_labels":
        # Default background class is 0 if not specified
        bg_class = background_class if background_class is not None else 0

        tp_counts = torch.zeros(num_classes, dtype=torch.long, device=pred.device)
        fn_counts = torch.zeros(num_classes, dtype=torch.long, device=pred.device)
        fp_counts = torch.zeros(num_classes, dtype=torch.long, device=pred.device)
        _accumulate_sparse_counts(
            pred,
            target,
            num_classes,
            bg_class,
            resolved_ignore,
            tp_counts,
            fn_counts,
            fp_counts,
        )

        tp_host = tp_counts.cpu().to(torch.float64)
        fn_host = fn_counts.cpu().to(torch.float64)
        fp_host = fp_counts.cpu().to(torch.float64)

        ious = []
        recalls = []
        precisions = []
        per_class_ious = []

        for cls in range(num_classes):
            # Skip background class and ignore_index
            if cls == bg_class:
                per_class_ious.append(0.0)
                recalls.append(0.0)
                precisions.append(0.0)
                continue
            if resolved_ignore is not None and cls == resolved_ignore:
                per_class_ious.append(0.0)
                recalls.append(0.0)
                precisions.append(0.0)
                continue

            tp = tp_host[cls].item()
            fn = fn_host[cls].item()
            fp_sparse = fp_host[cls].item()
            union_sparse = tp + fn + fp_sparse

            if union_sparse > 0:
                iou = (tp + smooth) / (union_sparse + smooth)
                ious.append(iou)
                per_class_ious.append(iou)
            else:
                per_class_ious.append(0.0)

            recalls.append(tp / (tp + fn) if (tp + fn) > 0 else 0.0)
            precisions.append(tp / (tp + fp_sparse) if (tp + fp_sparse) > 0 else 0.0)

        # Mean IoU across classes (excluding background)
        mean_sparse_iou = sum(ious) / len(ious) if ious else 0.0

        return mean_sparse_iou, per_class_ious, recalls, precisions

    else:
        raise ValueError(
            f"Unknown mode: {mode}. Use 'mean', 'perclass_frequency', 'boundary_weighted', or 'sparse_labels'"
        )


def get_landcover_loss_function(
    loss_name: str = "crossentropy",
    num_classes: int = 2,
    ignore_index: Union[int, bool] = -100,
    class_weights: Optional[torch.Tensor] = None,
    use_class_weights: bool = False,
    focal_alpha: float = 1.0,
    focal_gamma: float = 2.0,
    device: Optional[torch.device] = None,
    smooth: float = 1.0,
    tversky_alpha: float = 0.5,
    tversky_beta: float = 0.5,
    ufl_lambda: float = 0.5,
    ufl_gamma: float = 0.75,
    ufl_delta: float = 0.6,
    region_weights: Optional[torch.Tensor] = None,
    use_log_cosh: bool = False,
) -> nn.Module:
    """Get loss function configured for landcover segmentation.

    Args:
        loss_name: Name of loss function. One of ``"crossentropy"``,
            ``"focal"``, ``"dice"``, ``"tversky"``, ``"unified_focal"``
            (alias ``"ufl"``).
        num_classes: Number of classes.
        ignore_index: Class index to ignore, or ``False`` to not ignore any
            class.
        class_weights: Manual class weights tensor.
        use_class_weights: Whether to use class weights.
        focal_alpha: Alpha parameter for focal loss.
        focal_gamma: Gamma parameter for focal loss.
        device: Device to place loss function on.
        smooth: Smoothing constant for Dice / Tversky denominator.
        tversky_alpha: False-positive weight for Tversky loss.
        tversky_beta: False-negative weight for Tversky loss.
        ufl_lambda: Balance between distribution and region components in
            Unified Focal Loss (``1.0`` = pure focal CE, ``0.0`` = pure
            focal Tversky).
        ufl_gamma: Focusing parameter for Unified Focal Loss.
        ufl_delta: Tversky false-negative weight for Unified Focal Loss
            (false-positive weight is ``1 - ufl_delta``).
        region_weights: Per-class weights for the region component of
            Unified Focal Loss.  Falls back to *class_weights* if ``None``.
        use_log_cosh: Apply ``log(cosh(loss))`` stabilisation in Unified
            Focal Loss.

    Returns:
        Configured loss function.
    """

    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    loss_name = loss_name.lower()

    # Common helpers
    weights = class_weights if use_class_weights else None
    if weights is not None:
        weights = weights.to(device)
    resolved_ignore = _resolve_ignore_index(ignore_index)
    idx = resolved_ignore if resolved_ignore is not None else -100

    if loss_name == "crossentropy":
        return LandcoverCrossEntropyLoss(
            weight=weights,
            ignore_index=idx,
            reduction="mean",
        )

    elif loss_name == "focal":
        return FocalLoss(
            alpha=focal_alpha,
            gamma=focal_gamma,
            ignore_index=idx,
            reduction="mean",
            weight=weights,
        )

    elif loss_name == "dice":
        return DiceLoss(
            smooth=smooth,
            ignore_index=idx,
            reduction="mean",
            weight=weights,
        )

    elif loss_name == "tversky":
        return TverskyLoss(
            alpha=tversky_alpha,
            beta=tversky_beta,
            smooth=smooth,
            ignore_index=idx,
            reduction="mean",
            weight=weights,
        )

    elif loss_name in ("unified_focal", "ufl"):
        rw = region_weights
        if rw is not None:
            rw = rw.to(device)
        return UnifiedFocalLoss(
            lambda_=ufl_lambda,
            gamma=ufl_gamma,
            delta=ufl_delta,
            smooth=smooth,
            ignore_index=idx,
            weight=weights,
            region_weight=rw,
            use_log_cosh=use_log_cosh,
        )

    else:
        # Fall back to standard PyTorch loss
        return nn.CrossEntropyLoss(
            weight=weights,
            ignore_index=idx,
            reduction="mean",
        )


def compute_class_weights(
    labels_dir: str,
    num_classes: int,
    ignore_index: Union[int, bool] = -100,
    custom_multipliers: Optional[Dict[int, float]] = None,
    max_weight: float = 50.0,
    use_inverse_frequency: bool = True,
) -> torch.Tensor:
    """
    Compute class weights for imbalanced datasets with optional custom multipliers and maximum weight cap.

    Args:
        labels_dir: Directory containing label files
        num_classes: Number of classes
        ignore_index: Class index to ignore when computing weights.
            - If int: specific class to ignore (pixels will be excluded from weight calc)
            - If False: no class ignored (all classes contribute to weights)
        custom_multipliers: Custom multipliers for specific classes after inverse frequency calculation.
            Format: {class_id: multiplier}
            Example: {1: 0.5, 7: 2.0} - reduce class 1 weight by half, double class 7 weight
        max_weight: Maximum allowed weight value to prevent extreme values (default: 50.0)
        use_inverse_frequency: Whether to compute inverse frequency weights.
            - True (default): Compute inverse frequency weights, then apply custom multipliers
            - False: Use uniform weights (1.0) for all classes, then apply custom multipliers

    Returns:
        Tensor of class weights (num_classes,) with custom adjustments and maximum weight cap applied
    """
    import os
    import rasterio
    from collections import Counter

    # Count pixels for each class
    class_counts = Counter()
    total_pixels = 0

    # Get all label files
    label_extensions = (".tif", ".tiff", ".png", ".jpg", ".jpeg")
    label_files = [
        os.path.join(labels_dir, f)
        for f in os.listdir(labels_dir)
        if f.lower().endswith(label_extensions)
    ]

    logger.info("Computing class weights from %d label files...", len(label_files))

    resolved_ignore = _resolve_ignore_index(ignore_index)

    for label_file in label_files:
        try:
            with rasterio.open(label_file) as src:
                label_data = src.read(1)
                for class_id in range(num_classes):
                    if resolved_ignore is not None and class_id == resolved_ignore:
                        continue
                    count = (label_data == class_id).sum()
                    class_counts[class_id] += int(count)
                    total_pixels += int(count)
        except Exception as e:
            logger.warning("Could not read %s: %s", label_file, e)
            continue

    if total_pixels == 0:
        raise ValueError("No valid pixels found in label files")

    # Initialize weights
    weights = torch.ones(num_classes)

    if use_inverse_frequency:
        # Compute inverse frequency weights
        for class_id in range(num_classes):
            if resolved_ignore is not None and class_id == resolved_ignore:
                weights[class_id] = 0.0
            elif class_counts[class_id] > 0:
                # Inverse frequency: total_pixels / class_pixels
                weights[class_id] = total_pixels / class_counts[class_id]
            else:
                weights[class_id] = 0.0

        # Normalize to have mean weight of 1.0
        non_zero_weights = weights[weights > 0]
        if len(non_zero_weights) > 0:
            weights = weights / non_zero_weights.mean()
    else:
        # Use uniform weights (all 1.0)
        for class_id in range(num_classes):
            if resolved_ignore is not None and class_id == resolved_ignore:
                weights[class_id] = 0.0

    # Apply custom multipliers if provided
    if custom_multipliers:
        logger.info("Applying custom multipliers: %s", custom_multipliers)
        for class_id, multiplier in custom_multipliers.items():
            if class_id < 0 or class_id >= num_classes:
                logger.warning("Invalid class_id %d, skipping", class_id)
                continue

            original_weight = weights[class_id].item()
            weights[class_id] = weights[class_id] * multiplier
            logger.info(
                "  Class %d: %.4f x %s = %.4f",
                class_id,
                original_weight,
                multiplier,
                weights[class_id].item(),
            )
    else:
        logger.info("No custom multipliers provided, using computed weights as-is")

    # Apply maximum weight cap to prevent extreme values
    weights_capped = False
    logger.info("Applying maximum weight cap of %s...", max_weight)
    for class_id in range(num_classes):
        if weights[class_id] > max_weight:
            logger.info(
                "  Class %d: %.4f -> %s (capped)",
                class_id,
                weights[class_id].item(),
                max_weight,
            )
            weights[class_id] = max_weight
            weights_capped = True

    if not weights_capped:
        logger.info("  No weights exceeded the cap")

    logger.info("Class pixel counts: %s", dict(class_counts))
    logger.info("Final class weights:")
    for class_id in range(num_classes):
        pixel_count = class_counts.get(class_id, 0)
        percent = (pixel_count / total_pixels * 100) if total_pixels > 0 else 0
        logger.info(
            "  Class %d: weight=%.4f, pixels=%s (%.2f%%)",
            class_id,
            weights[class_id].item(),
            f"{pixel_count:,}",
            percent,
        )

    if resolved_ignore is not None and 0 <= resolved_ignore < num_classes:
        logger.info("Note: Class %d (ignore_index) has weight 0.0", resolved_ignore)

    return weights


def train_segmentation_landcover(
    images_dir: str,
    labels_dir: str,
    output_dir: str,
    input_format: str = "directory",
    architecture: str = "unet",
    encoder_name: str = "resnet34",
    encoder_weights: Optional[str] = "imagenet",
    num_channels: int = 3,
    num_classes: int = 2,
    batch_size: int = 8,
    num_epochs: int = 50,
    learning_rate: float = 0.001,
    weight_decay: float = 1e-4,
    seed: int = 42,
    val_split: float = 0.2,
    print_freq: int = 10,
    verbose: bool = True,
    save_best_only: bool = True,
    plot_curves: bool = False,
    device: Optional[torch.device] = None,
    checkpoint_path: Optional[str] = None,
    resume_training: bool = False,
    target_size: Optional[Tuple[int, int]] = None,
    resize_mode: str = "resize",
    num_workers: Optional[int] = None,
    loss_function: str = "crossentropy",
    ignore_index: Union[int, bool] = 0,
    use_class_weights: bool = False,
    focal_alpha: float = 1.0,
    focal_gamma: float = 2.0,
    smooth: float = 1.0,
    tversky_alpha: float = 0.5,
    tversky_beta: float = 0.5,
    ufl_lambda: float = 0.5,
    ufl_gamma: float = 0.75,
    ufl_delta: float = 0.6,
    region_weights: Optional[torch.Tensor] = None,
    use_log_cosh: bool = False,
    custom_multipliers: Optional[Dict[int, float]] = None,
    max_class_weight: float = 50.0,
    use_inverse_frequency: bool = True,
    validation_iou_mode: str = "standard",
    boundary_alpha: float = 1.0,
    background_class: int = 0,
    training_callback: Optional[callable] = None,
    normalization_stats: Optional[Union[Dict[str, Any], str]] = None,
    save_normalization: bool = True,
    **kwargs: Any,
) -> torch.nn.Module:
    """Train a semantic segmentation model with landcover-specific enhancements.

    This is a standalone version that wraps geoai.train.train_segmentation_model
    with landcover-specific loss functions, class weights, and metrics.

    Args:
        images_dir: Directory containing training images.
        labels_dir: Directory containing training labels.
        output_dir: Directory to save model checkpoints and training history.
        input_format: Data format (only ``"directory"`` is supported).
        architecture: Model architecture (default: ``"unet"``).
        encoder_name: Encoder backbone (default: ``"resnet34"``).
        encoder_weights: Pretrained weights (``"imagenet"`` or ``None``).
        num_channels: Number of input channels (default: 3).
        num_classes: Number of output classes (default: 2).
        batch_size: Training batch size (default: 8).
        num_epochs: Number of training epochs (default: 50).
        learning_rate: Initial learning rate (default: 0.001).
        weight_decay: Weight decay for optimizer (default: 1e-4).
        seed: Random seed for reproducibility (default: 42).
        val_split: Validation split ratio (default: 0.2).
        print_freq: Frequency of training progress prints (default: 10).
        verbose: Enable verbose output (default: True).
        save_best_only: Only save best model checkpoint (default: True).
        plot_curves: Plot training curves at end (default: False).
        device: Torch device (auto-detected if ``None``).
        checkpoint_path: Path to checkpoint for resuming training.
        resume_training: Whether to resume from checkpoint (default: False).
        target_size: Target size for resizing images ``(H, W)`` or ``None``.
        resize_mode: How to match ``target_size``. ``"resize"`` interpolates.
            ``"crop"`` center-crops oversized dimensions. ``"pad"`` keeps the
            top-left portion of oversized dimensions, matching the semantic
            segmentation dataset. Both modes symmetrically pad undersized
            dimensions. Padded labels use ``ignore_index`` when set, or class
            0 when no ignore index is configured.
        num_workers: Number of dataloader workers (default: auto).
        loss_function: Loss function name. One of ``"crossentropy"``,
            ``"focal"``, ``"dice"``, ``"tversky"``, ``"unified_focal"``
            (alias ``"ufl"``).
        ignore_index: Class index to ignore during training (default: 0).
            Set to ``False`` so that all pixels contribute to the loss.
        use_class_weights: Whether to compute and use class weights
            (default: False).
        focal_alpha: Focal loss alpha parameter (default: 1.0).
        focal_gamma: Focal loss gamma parameter (default: 2.0).
        smooth: Smoothing constant for Dice / Tversky denominator
            (default: 1.0).
        tversky_alpha: False-positive weight for Tversky loss (default: 0.5).
        tversky_beta: False-negative weight for Tversky loss (default: 0.5).
            Increase relative to *tversky_alpha* to improve recall.
        ufl_lambda: Balance between distribution and region components in
            Unified Focal Loss (default: 0.5).
        ufl_gamma: Focusing parameter for Unified Focal Loss (default: 0.75).
        ufl_delta: Tversky false-negative weight inside Unified Focal Loss
            (default: 0.6).
        region_weights: Per-class weights for the region component of
            Unified Focal Loss.  Falls back to *class_weights* if ``None``.
        use_log_cosh: Apply ``log(cosh(loss))`` stabilisation in Unified
            Focal Loss (default: False).
        custom_multipliers: Custom class weight multipliers
            ``{class_id: multiplier}``.
        max_class_weight: Maximum allowed class weight (default: 50.0).
        use_inverse_frequency: Use inverse frequency for weights
            (default: True).
        validation_iou_mode: IoU calculation mode for validation
            (default: ``"standard"``).  Options:
            ``"standard"``, ``"perclass_frequency"``,
            ``"boundary_weighted"``, ``"sparse_labels"``.
        boundary_alpha: Boundary importance factor for wIoU mode
            (default: 1.0).
        background_class: Class ID for background/unlabeled pixels in
            sparse_labels mode (default: 0).
        training_callback: Optional callback function for automatic metric
            tracking.
        **kwargs: Additional arguments passed to base training function.

    Returns:
        Trained model

    Example:
        >>> from landcover_train import train_segmentation_landcover
        >>>
        >>> model = train_segmentation_landcover(
        ...     images_dir="tiles/images",
        ...     labels_dir="tiles/labels",
        ...     output_dir="models/landcover_001",
        ...     num_classes=5,
        ...     loss_function="focal",
        ...     ignore_index=0,  # Ignore background
        ...     use_class_weights=True,
        ...     custom_multipliers={1: 1.5, 4: 0.8},  # Boost class 1, reduce class 4
        ...     max_class_weight=50.0,
        ...     use_inverse_frequency=True,  # Use inverse frequency weighting
        ...     validation_iou_mode="boundary_weighted",  # Focus on boundaries
        ...     boundary_alpha=2.0,  # Moderate boundary emphasis
        ... )
    """

    if not isinstance(input_format, str) or input_format.lower() != "directory":
        raise ValueError(
            f"Unsupported input_format '{input_format}'. "
            "train_segmentation_landcover currently only supports 'directory'."
        )

    valid_resize_modes = ("resize", "pad", "crop")
    if resize_mode not in valid_resize_modes:
        raise ValueError(
            f"Invalid resize_mode '{resize_mode}'. "
            f"Expected one of {valid_resize_modes}."
        )

    # Convert ignore_index to format expected by PyTorch loss functions
    resolved_ignore = _resolve_ignore_index(ignore_index)
    ignore_idx_for_loss = resolved_ignore if resolved_ignore is not None else -100

    # Compute class weights if requested
    class_weights_tensor = None
    if use_class_weights:
        if verbose:
            logger.info("=" * 60)
            logger.info("COMPUTING CLASS WEIGHTS")
            logger.info("=" * 60)

        class_weights_tensor = compute_class_weights(
            labels_dir=labels_dir,
            num_classes=num_classes,
            ignore_index=ignore_index,
            custom_multipliers=custom_multipliers,
            max_weight=max_class_weight,
            use_inverse_frequency=use_inverse_frequency,
        )

        if verbose:
            logger.info("=" * 60)

    # Create custom loss function using landcover-specific implementation
    # This ensures ignore_index and class_weights are properly used
    import torch

    device = (
        device
        if device is not None
        else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    )

    if class_weights_tensor is not None:
        class_weights_tensor = class_weights_tensor.to(device)

    # Create the loss function with proper ignore_index support
    criterion = get_landcover_loss_function(
        loss_name=loss_function,
        num_classes=num_classes,
        ignore_index=ignore_idx_for_loss,
        class_weights=class_weights_tensor,
        use_class_weights=use_class_weights,
        focal_alpha=focal_alpha,
        focal_gamma=focal_gamma,
        device=device,
        smooth=smooth,
        tversky_alpha=tversky_alpha,
        tversky_beta=tversky_beta,
        ufl_lambda=ufl_lambda,
        ufl_gamma=ufl_gamma,
        ufl_delta=ufl_delta,
        region_weights=region_weights,
        use_log_cosh=use_log_cosh,
    )

    if verbose:
        logger.info(
            "Created %s loss function with ignore_index=%s",
            loss_function,
            ignore_idx_for_loss,
        )
        if use_class_weights:
            logger.info("Class weights applied: %s", class_weights_tensor)

    # ==========================================================================
    # ALL MODES: Use custom training loop with landcover_iou for model selection
    # ==========================================================================
    # This ensures ALL IoU modes work correctly, not just sparse_labels
    # The base geoai training function ignores validation_iou_mode parameter

    if verbose:
        mode_descriptions = {
            "standard": "STANDARD (unweighted mean IoU)",
            "perclass_frequency": "PER-CLASS FREQUENCY-WEIGHTED IoU",
            "boundary_weighted": f"BOUNDARY-WEIGHTED IoU (wIoU, α={boundary_alpha})",
            "sparse_labels": f"SPARSE LABELS IoU (bg={background_class} ignored)",
        }
        logger.info("=" * 60)
        logger.info(
            "CUSTOM TRAINING LOOP: %s",
            mode_descriptions.get(validation_iou_mode, validation_iou_mode),
        )
        logger.info("=" * 60)
        if validation_iou_mode == "sparse_labels":
            logger.info(
                "Background class: %d (predictions here NOT penalized)",
                background_class,
            )
        elif validation_iou_mode == "boundary_weighted":
            logger.info(
                "Boundary alpha: %s (higher = more focus on boundaries)",
                boundary_alpha,
            )
        elif validation_iou_mode == "perclass_frequency":
            logger.info("Classes weighted by pixel frequency in dataset")
        logger.info(
            "Using %s IoU for model selection during training", validation_iou_mode
        )
        logger.info("=" * 60)

    model = _train_with_custom_iou(
        images_dir=images_dir,
        labels_dir=labels_dir,
        output_dir=output_dir,
        architecture=architecture,
        encoder_name=encoder_name,
        encoder_weights=encoder_weights,
        num_channels=num_channels,
        num_classes=num_classes,
        batch_size=batch_size,
        num_epochs=num_epochs,
        learning_rate=learning_rate,
        weight_decay=weight_decay,
        seed=seed,
        val_split=val_split,
        print_freq=print_freq,
        verbose=verbose,
        save_best_only=save_best_only,
        plot_curves=plot_curves,
        device=device,
        checkpoint_path=checkpoint_path,
        resume_training=resume_training,
        target_size=target_size,
        resize_mode=resize_mode,
        num_workers=num_workers,
        criterion=criterion,
        validation_iou_mode=validation_iou_mode,
        boundary_alpha=boundary_alpha,
        background_class=background_class,
        ignore_index=ignore_index,
        training_callback=training_callback,
        normalization_stats=normalization_stats,
        save_normalization=save_normalization,
        **kwargs,
    )
    return model


def _compute_boundary_weight_map(
    target: torch.Tensor,
    alpha: float = 1.0,
    num_classes: int = None,
) -> torch.Tensor:
    """
    Compute boundary weight map for boundary-weighted IoU.

    Pixels near class boundaries get higher weight.
    Uses distance transform from scipy.

    Args:
        target: Ground truth tensor (N, H, W)
        alpha: Weight decay rate (higher = sharper boundary focus)
        num_classes: Number of classes (for edge detection)

    Returns:
        Weight map (N, H, W) with values in [0, 1]
    """
    import numpy as np
    from scipy import ndimage

    batch_size = target.shape[0]
    weight_maps = []

    for b in range(batch_size):
        label = target[b].numpy()

        # Find boundaries using gradient magnitude
        # Boundaries are where adjacent pixels have different classes
        gradient_x = np.abs(np.diff(label, axis=1, prepend=label[:, :1]))
        gradient_y = np.abs(np.diff(label, axis=0, prepend=label[:1, :]))
        boundary = (gradient_x > 0) | (gradient_y > 0)

        # Compute distance transform from boundaries
        # Distance is 0 at boundary, increases away from boundary
        if boundary.any():
            distance = ndimage.distance_transform_edt(~boundary)
            # Normalize distance to [0, 1]
            max_dist = distance.max()
            if max_dist > 0:
                distance = distance / max_dist
            # Compute weight: exp(-alpha * distance)
            # At boundary (distance=0): weight = 1.0
            # Far from boundary: weight approaches 0
            weight = np.exp(-alpha * distance)
        else:
            # No boundaries found - uniform weight
            weight = np.ones_like(label, dtype=np.float32)

        weight_maps.append(torch.from_numpy(weight.astype(np.float32)))

    return torch.stack(weight_maps, dim=0)


def _train_with_custom_iou(
    images_dir: str,
    labels_dir: str,
    output_dir: str,
    architecture: str,
    encoder_name: str,
    encoder_weights: Optional[str],
    num_channels: int,
    num_classes: int,
    batch_size: int,
    num_epochs: int,
    learning_rate: float,
    weight_decay: float,
    seed: int,
    val_split: float,
    print_freq: int,
    verbose: bool,
    save_best_only: bool,
    plot_curves: bool,
    device: torch.device,
    checkpoint_path: Optional[str],
    resume_training: bool,
    target_size: Optional[Tuple[int, int]],
    num_workers: Optional[int],
    criterion: nn.Module,
    validation_iou_mode: str,
    boundary_alpha: float,
    background_class: int,
    ignore_index: Union[int, bool],
    training_callback: Optional[callable],
    normalization_stats: Optional[Union[Dict[str, Any], str]] = None,
    save_normalization: bool = True,
    resize_mode: str = "resize",
    **kwargs,
) -> torch.nn.Module:
    """
    Internal training function with custom IoU modes for model selection.

    This implements a custom training loop that uses landcover_iou with
    the specified mode for validation and model selection, instead of
    the standard geoai IoU which only supports mean IoU.

    Supports all landcover_iou modes:
    - "standard": Simple unweighted mean IoU
    - "perclass_frequency": Classes weighted by pixel frequency
    - "boundary_weighted": Pixels near boundaries weighted more (wIoU)
    - "sparse_labels": FP only counted where ground truth is positive
    """
    import os
    import platform
    import rasterio
    import numpy as np
    from PIL import Image
    from sklearn.model_selection import train_test_split
    from torch.utils.data import DataLoader, Dataset

    # Try to import segmentation_models_pytorch
    try:
        import segmentation_models_pytorch as smp
    except ImportError:
        raise ImportError(
            "segmentation_models_pytorch not found. Install with: pip install segmentation-models-pytorch"
        )

    # Set random seed for reproducibility
    torch.manual_seed(seed)
    np.random.seed(seed)

    # Create output directory
    os.makedirs(output_dir, exist_ok=True)

    resolved_norm_stats = None
    if normalization_stats is not None:
        from .utils.normalization import resolve_normalization_stats

        resolved_norm_stats = resolve_normalization_stats(normalization_stats)

    def _save_checkpoint_with_sidecar(payload: Any, ckpt_path: str) -> None:
        """Validate, stage, and publish checkpoint and normalization sidecars together."""
        import json
        import tempfile
        from .utils.normalization import NORMALIZATION_STATS_FILENAME

        def _json_default(obj: Any) -> Any:
            if isinstance(obj, np.ndarray):
                return obj.tolist()
            if isinstance(obj, np.generic):
                return obj.item()
            raise TypeError(
                f"Object of type {type(obj).__name__} is not JSON serializable"
            )

        abs_ckpt = os.path.abspath(ckpt_path)
        per_ckpt_json = f"{abs_ckpt}.normalization.json"
        shared_json = os.path.join(output_dir, NORMALIZATION_STATS_FILENAME)

        # Serialize JSON payloads before touching any files on disk
        contract_str = json.dumps(
            {"normalization_stats": resolved_norm_stats},
            indent=2,
            default=_json_default,
        )
        shared_str = (
            json.dumps(resolved_norm_stats, indent=2, default=_json_default)
            if resolved_norm_stats is not None and save_normalization
            else None
        )

        staged_pairs: List[Tuple[str, str]] = []
        backup_pairs: List[Tuple[str, str]] = []
        fresh_dsts: List[str] = []
        bak_dir: Optional[str] = None
        try:
            fd_ckpt, tmp_ckpt = tempfile.mkstemp(
                dir=output_dir, prefix=".ckpt.", suffix=".tmp"
            )
            os.close(fd_ckpt)
            staged_pairs.append((tmp_ckpt, abs_ckpt))
            torch.save(payload, tmp_ckpt)

            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                dir=output_dir,
                prefix=".norm.",
                suffix=".tmp",
                delete=False,
            ) as fh:
                tmp_contract = fh.name
                fh.write(contract_str)
            staged_pairs.append((tmp_contract, per_ckpt_json))

            if shared_str is not None:
                with tempfile.NamedTemporaryFile(
                    mode="w",
                    encoding="utf-8",
                    dir=output_dir,
                    prefix=".norm_shared.",
                    suffix=".tmp",
                    delete=False,
                ) as fh:
                    tmp_shared = fh.name
                    fh.write(shared_str)
                staged_pairs.append((tmp_shared, shared_json))

            bak_dir = tempfile.mkdtemp(dir=output_dir, prefix=".ckpt_bak.")
            for idx_p, (src_p, dst_p) in enumerate(staged_pairs):
                if os.path.lexists(dst_p):
                    bak_p = os.path.join(bak_dir, f"bak_{idx_p}")
                    backup_pairs.append((dst_p, bak_p))
                    os.replace(dst_p, bak_p)
                else:
                    fresh_dsts.append(dst_p)
                os.replace(src_p, dst_p)
        except BaseException:
            for dst_p in reversed(fresh_dsts):
                if os.path.lexists(dst_p):
                    try:
                        os.remove(dst_p)
                    except OSError:
                        pass
            for dst_p, bak_p in reversed(backup_pairs):
                if os.path.lexists(bak_p):
                    try:
                        os.replace(bak_p, dst_p)
                    except OSError:
                        pass
            raise
        finally:
            for src_p, _ in staged_pairs:
                if os.path.lexists(src_p):
                    try:
                        os.remove(src_p)
                    except OSError:
                        pass
            if bak_dir is not None and os.path.isdir(bak_dir):
                import shutil

                shutil.rmtree(bak_dir, ignore_errors=True)

    # Get image and label files
    image_extensions = (".tif", ".tiff", ".png", ".jpg", ".jpeg")
    image_files = sorted(
        [
            os.path.join(images_dir, f)
            for f in os.listdir(images_dir)
            if f.lower().endswith(image_extensions)
        ]
    )
    label_files = sorted(
        [
            os.path.join(labels_dir, f)
            for f in os.listdir(labels_dir)
            if f.lower().endswith(image_extensions)
        ]
    )

    # Ensure matching files
    if len(image_files) != len(label_files):
        logger.warning("Number of image files and label files don't match!")
        basenames = [os.path.basename(f) for f in image_files]
        label_files = [
            os.path.join(labels_dir, os.path.basename(f))
            for f in image_files
            if os.path.exists(os.path.join(labels_dir, os.path.basename(f)))
        ]
        image_files = [
            f
            for f, b in zip(image_files, basenames)
            if os.path.exists(os.path.join(labels_dir, b))
        ]
        logger.info("Using %d matching files", len(image_files))

    logger.info(
        "Found %d image files and %d label files", len(image_files), len(label_files)
    )

    if len(image_files) == 0:
        raise FileNotFoundError("No matching image and label files found")

    # Split data into train and validation sets
    train_imgs, val_imgs, train_labels, val_labels = train_test_split(
        image_files, label_files, test_size=val_split, random_state=seed
    )

    logger.info(
        "Training on %d images, validating on %d images",
        len(train_imgs),
        len(val_imgs),
    )

    # Simple dataset class for sparse labels training
    class SparseLabelsDataset(Dataset):
        def __init__(
            self,
            image_files,
            label_files,
            num_channels,
            target_size=None,
            norm_stats=None,
            resize_mode="resize",
            label_pad_value=0,
        ):
            self.image_files = image_files
            self.label_files = label_files
            self.num_channels = num_channels
            self.target_size = target_size
            self.norm_stats = norm_stats
            self.resize_mode = resize_mode
            self.label_pad_value = label_pad_value

        @staticmethod
        def _pad_or_crop(tensor, target_h, target_w, mode, pad_value=0):
            if tensor.dim() == 3:
                _, h, w = tensor.shape
            elif tensor.dim() == 2:
                h, w = tensor.shape
            else:
                raise ValueError(f"Unexpected tensor dimensions: {tensor.shape}")

            if mode == "crop":
                if h > target_h:
                    top = (h - target_h) // 2
                    tensor = (
                        tensor[:, top : top + target_h, :]
                        if tensor.dim() == 3
                        else tensor[top : top + target_h, :]
                    )
                    h = target_h
                if w > target_w:
                    left = (w - target_w) // 2
                    tensor = (
                        tensor[:, :, left : left + target_w]
                        if tensor.dim() == 3
                        else tensor[:, left : left + target_w]
                    )
                    w = target_w

            pad_h = max(0, target_h - h)
            pad_w = max(0, target_w - w)
            if pad_h > 0 or pad_w > 0:
                pad_top = pad_h // 2
                pad_bottom = pad_h - pad_top
                pad_left = pad_w // 2
                pad_right = pad_w - pad_left
                tensor = F.pad(
                    tensor, (pad_left, pad_right, pad_top, pad_bottom), value=pad_value
                )

            if tensor.dim() == 3:
                return tensor[:, :target_h, :target_w]
            return tensor[:target_h, :target_w]

        def __len__(self):
            return len(self.image_files)

        def __getitem__(self, idx):
            # Load image
            img_path = self.image_files[idx]
            src_nodata_mask = None
            if img_path.lower().endswith((".tif", ".tiff")):
                with rasterio.open(img_path) as src:
                    raw_image = src.read()[: self.num_channels]  # (C, H, W)
                    if self.norm_stats is not None:
                        nodatavals = getattr(src, "nodatavals", None)
                        src_nd_fallback = getattr(src, "nodata", None)
                        mask = (
                            ~np.isfinite(raw_image)
                            if np.issubdtype(raw_image.dtype, np.floating)
                            else np.zeros(raw_image.shape, dtype=bool)
                        )
                        for b_i in range(raw_image.shape[0]):
                            b_nd = (
                                nodatavals[b_i]
                                if nodatavals is not None and b_i < len(nodatavals)
                                else src_nd_fallback
                            )
                            if b_nd is None:
                                b_nd = src_nd_fallback
                            if b_nd is not None:
                                try:
                                    is_nan = bool(np.isnan(b_nd))
                                except (TypeError, ValueError):
                                    is_nan = False
                                if not is_nan:
                                    mask[b_i] |= raw_image[b_i] == b_nd
                        if np.any(mask):
                            src_nodata_mask = mask
                    image = raw_image
            else:
                with Image.open(img_path) as img:
                    image = np.array(img)
                    if image.ndim == 2:
                        image = np.expand_dims(image, 0)
                    elif image.ndim == 3:
                        image = np.transpose(image, (2, 0, 1))
                    image = image[: self.num_channels]

            # Load label
            label_path = self.label_files[idx]
            if label_path.lower().endswith((".tif", ".tiff")):
                with rasterio.open(label_path) as src:
                    label = src.read(1)  # (H, W)
            else:
                with Image.open(label_path) as lbl:
                    label = np.array(lbl)

            # Apply explicit normalization stats or legacy 0-1 scaling
            if self.norm_stats is not None:
                from .utils.normalization import apply_normalization

                image = apply_normalization(image, self.norm_stats, channel_first=True)
                if src_nodata_mask is not None:
                    image = image.copy()
                    image[src_nodata_mask] = 0.0
            else:
                image = image.astype(np.float32)
                if image.max() > 1.0:
                    image = image / 255.0

            # Resize tensors with F.interpolate so 1-band and >4-band rasters work
            image_tensor = torch.from_numpy(image)
            label_tensor = torch.from_numpy(label.astype(np.int64))

            if self.target_size is not None:
                target_h, target_w = self.target_size
                if self.resize_mode == "resize":
                    if src_nodata_mask is not None and self.norm_stats is not None:
                        # Validity-weighted bilinear resize prevents zeroed NoData pixels
                        # from diluting adjacent valid normalized values.
                        valid_w = torch.from_numpy(
                            (~src_nodata_mask).astype(np.float32)
                        )
                        resized_num = F.interpolate(
                            image_tensor.unsqueeze(0),
                            size=(target_h, target_w),
                            mode="bilinear",
                            align_corners=False,
                        ).squeeze(0)
                        resized_w = F.interpolate(
                            valid_w.unsqueeze(0),
                            size=(target_h, target_w),
                            mode="bilinear",
                            align_corners=False,
                        ).squeeze(0)
                        image_tensor = torch.where(
                            resized_w > 1e-6,
                            resized_num / resized_w.clamp_min(1e-6),
                            torch.zeros_like(resized_num),
                        )
                    else:
                        image_tensor = F.interpolate(
                            image_tensor.unsqueeze(0),
                            size=(target_h, target_w),
                            mode="bilinear",
                            align_corners=False,
                        ).squeeze(0)
                    label_tensor = (
                        F.interpolate(
                            label_tensor.unsqueeze(0).unsqueeze(0).float(),
                            size=(target_h, target_w),
                            mode="nearest",
                        )
                        .squeeze(0)
                        .squeeze(0)
                        .long()
                    )
                else:
                    image_tensor = self._pad_or_crop(
                        image_tensor,
                        target_h,
                        target_w,
                        self.resize_mode,
                        pad_value=0.0,
                    )
                    label_tensor = self._pad_or_crop(
                        label_tensor,
                        target_h,
                        target_w,
                        self.resize_mode,
                        pad_value=self.label_pad_value,
                    )

            return image_tensor, label_tensor

    # Create datasets
    resolved_ignore = _resolve_ignore_index(ignore_index)
    label_pad_value = resolved_ignore if resolved_ignore is not None else 0
    train_dataset = SparseLabelsDataset(
        train_imgs,
        train_labels,
        num_channels,
        target_size,
        norm_stats=resolved_norm_stats,
        resize_mode=resize_mode,
        label_pad_value=label_pad_value,
    )
    val_dataset = SparseLabelsDataset(
        val_imgs,
        val_labels,
        num_channels,
        target_size,
        norm_stats=resolved_norm_stats,
        resize_mode=resize_mode,
        label_pad_value=label_pad_value,
    )

    # Create data loaders
    if num_workers is None:
        num_workers = 0 if platform.system() in ["Darwin", "Windows"] else 4

    is_cuda = torch.device(device).type == "cuda"

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=is_cuda,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=is_cuda,
    )

    # Test data loader
    logger.info("Testing data loader...")
    try:
        next(iter(train_loader))
        logger.info("Data loader test passed.")
    except RuntimeError as e:
        if "stack expects each tensor to be equal size" in str(e):
            raise RuntimeError(
                "Images have different sizes and cannot be batched together. "
                "Please set target_size parameter to standardize image dimensions. "
                f"Example: target_size=(512, 512). Original error: {str(e)}"
            ) from e
        else:
            raise

    # Initialize model using segmentation_models_pytorch
    arch_map = {
        "unet": smp.Unet,
        "unetplusplus": smp.UnetPlusPlus,
        "deeplabv3": smp.DeepLabV3,
        "deeplabv3plus": smp.DeepLabV3Plus,
        "fpn": smp.FPN,
        "pspnet": smp.PSPNet,
        "linknet": smp.Linknet,
        "manet": smp.MAnet,
        "pan": smp.PAN,
    }

    if architecture.lower() not in arch_map:
        raise ValueError(
            f"Unknown architecture: {architecture}. Available: {list(arch_map.keys())}"
        )

    model = arch_map[architecture.lower()](
        encoder_name=encoder_name,
        encoder_weights=encoder_weights,
        in_channels=num_channels,
        classes=num_classes,
        activation=None,
    )
    model.to(device)

    is_cuda = torch.device(device).type == "cuda"

    # Enable multi-GPU training only when running on CUDA with multiple GPUs
    if is_cuda and torch.cuda.device_count() > 1:
        logger.info("Using %d GPUs for training", torch.cuda.device_count())
        model = torch.nn.DataParallel(model)

    # ===== PERFORMANCE OPTIMIZATIONS =====
    # Enable cuDNN auto-tuner for optimal conv algorithms (fixed input size)
    if is_cuda:
        torch.backends.cudnn.benchmark = True
        logger.info("cuDNN benchmark mode enabled")

    # Setup mixed precision training (AMP) for ~2x speedup
    use_amp = is_cuda
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)
    if use_amp:
        logger.info("Mixed precision training (AMP) enabled")

    logger.info("Starting training with %s + %s", architecture, encoder_name)
    logger.info(
        "Model parameters: %s", f"{sum(p.numel() for p in model.parameters()):,}"
    )

    # Setup optimizer and scheduler
    optimizer = torch.optim.Adam(
        model.parameters(), lr=learning_rate, weight_decay=weight_decay
    )
    lr_scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.5, patience=5
    )

    # Training state
    best_iou = 0.0
    start_epoch = 0
    train_losses = []
    val_losses = []
    val_ious = []

    # Load checkpoint if provided
    if checkpoint_path is not None and os.path.exists(checkpoint_path):
        logger.info("Loading checkpoint from %s", checkpoint_path)
        checkpoint = _safe_torch_load(checkpoint_path, map_location=device)
        if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
            target_model = model.module if isinstance(model, nn.DataParallel) else model
            state_dict = {
                (k[7:] if k.startswith("module.") else k): v
                for k, v in checkpoint["model_state_dict"].items()
            }
            target_model.load_state_dict(state_dict)
            if resume_training:
                if "optimizer_state_dict" in checkpoint:
                    optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
                if "scheduler_state_dict" in checkpoint and lr_scheduler is not None:
                    lr_scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
                start_epoch = checkpoint.get("epoch", 0) + 1
                best_iou = checkpoint.get("best_iou", 0.0)
                logger.info(
                    "Resuming from epoch %d, best IoU: %.4f",
                    start_epoch,
                    best_iou,
                )
        else:
            target_model = model.module if isinstance(model, nn.DataParallel) else model
            state_dict = {
                (k[7:] if k.startswith("module.") else k): v
                for k, v in checkpoint.items()
            }
            target_model.load_state_dict(state_dict)

    # Training loop
    mode_labels = {
        "standard": "STANDARD (unweighted mean)",
        "mean": "STANDARD (unweighted mean)",
        "perclass_frequency": "PER-CLASS FREQUENCY-WEIGHTED",
        "boundary_weighted": f"BOUNDARY-WEIGHTED (wIoU, α={boundary_alpha})",
        "sparse_labels": f"SPARSE LABELS (bg={background_class} ignored)",
    }
    logger.info(
        "Starting training with %s IoU...",
        mode_labels.get(validation_iou_mode, validation_iou_mode),
    )

    for epoch in range(start_epoch, num_epochs):
        # ===== TRAINING PHASE =====
        model.train()
        epoch_loss = 0.0
        num_batches = 0

        for batch_idx, (images, targets) in enumerate(train_loader):
            # Non-blocking transfers overlap CPU→GPU copy with computation
            images = images.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)

            # set_to_none=True is faster than zero_grad()
            optimizer.zero_grad(set_to_none=True)

            # Mixed precision forward pass
            with torch.cuda.amp.autocast(enabled=use_amp):
                outputs = model(images)
                loss = criterion(outputs, targets)

            # Scaled backward pass for mixed precision
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            epoch_loss += loss.item()
            num_batches += 1

            if verbose and batch_idx % print_freq == 0:
                logger.debug(
                    "  Epoch %d [%d/%d] Loss: %.4f",
                    epoch + 1,
                    batch_idx,
                    len(train_loader),
                    loss.item(),
                )

        train_loss = epoch_loss / num_batches
        train_losses.append(train_loss)

        # ===== VALIDATION PHASE WITH CUSTOM IoU =====
        model.eval()
        val_loss = 0.0

        # Map "standard" to "mean" for landcover_iou
        iou_mode = "mean" if validation_iou_mode == "standard" else validation_iou_mode

        # Streaming confusion matrix for "mean" mode avoids materializing the
        # full validation set on CPU each epoch (root cause of OOM after epoch 1
        # when training set grew). Other modes still need full tensors.
        stream_iou = iou_mode == "mean"
        resolved_ignore = _resolve_ignore_index(ignore_index)
        conf = (
            torch.zeros(num_classes, num_classes, dtype=torch.long, device=device)
            if stream_iou
            else None
        )
        all_preds = [] if not stream_iou else None
        all_targets = [] if not stream_iou else None

        with torch.no_grad():
            for images, targets in val_loader:
                # Non-blocking transfers
                images = images.to(device, non_blocking=True)
                targets = targets.to(device, non_blocking=True)

                # Mixed precision inference
                with torch.cuda.amp.autocast(enabled=use_amp):
                    outputs = model(images)
                    loss = criterion(outputs, targets)
                val_loss += loss.item()

                preds = torch.argmax(outputs, dim=1)

                if stream_iou:
                    # Stream confusion matrix on GPU, accumulate on CPU.
                    if resolved_ignore is not None:
                        valid = targets != resolved_ignore
                        t_flat = targets[valid].to(torch.int64)
                        p_flat = preds[valid].to(torch.int64)
                    else:
                        t_flat = targets.reshape(-1).to(torch.int64)
                        p_flat = preds.reshape(-1).to(torch.int64)
                    # Exclude out-of-range targets (e.g. nodata=255) instead of clamping
                    in_range = (t_flat >= 0) & (t_flat < num_classes)
                    if not torch.all(in_range):
                        t_flat = t_flat[in_range]
                        p_flat = p_flat[in_range]
                    idx = t_flat * num_classes + p_flat
                    conf += torch.bincount(
                        idx, minlength=num_classes * num_classes
                    ).view(num_classes, num_classes)
                else:
                    all_preds.append(preds.cpu())
                    all_targets.append(targets.cpu())

        val_loss = val_loss / len(val_loader)
        val_losses.append(val_loss)

        if stream_iou:
            conf = conf.cpu()
            tp = conf.diag().to(torch.float64)
            fp = conf.sum(0).to(torch.float64) - tp
            fn = conf.sum(1).to(torch.float64) - tp
            denom = tp + fp + fn
            iou_per_class = torch.where(
                denom > 0, tp / (denom + 1e-10), torch.zeros_like(tp)
            )
            present = denom > 0
            # Exclude ignore_index from mean, matching landcover_iou(mode='mean') behaviour.
            if resolved_ignore is not None and 0 <= resolved_ignore < num_classes:
                present[resolved_ignore] = False
            val_iou = iou_per_class[present].mean().item() if present.any() else 0.0
            iou_display = f"Val IoU: {val_iou:.4f}"
        else:
            # Concatenate all predictions and targets (legacy path for non-mean modes)
            all_preds = torch.cat(all_preds, dim=0)
            all_targets = torch.cat(all_targets, dim=0)

        if stream_iou:
            pass  # val_iou already computed above

        elif iou_mode == "perclass_frequency":
            # Per-class frequency weighted IoU
            val_iou, per_class_ious, class_counts = landcover_iou(
                pred=all_preds,
                target=all_targets,
                num_classes=num_classes,
                ignore_index=ignore_index,
                mode="perclass_frequency",
            )
            iou_display = f"Val wIoU: {val_iou:.4f} (freq-weighted)"

        elif iou_mode == "boundary_weighted":
            # Boundary-weighted IoU - compute boundary weight map
            boundary_weight_map = _compute_boundary_weight_map(
                all_targets, alpha=boundary_alpha, num_classes=num_classes
            )
            val_iou = landcover_iou(
                pred=all_preds,
                target=all_targets,
                num_classes=num_classes,
                ignore_index=ignore_index,
                mode="boundary_weighted",
                boundary_weight_map=boundary_weight_map,
            )
            iou_display = f"Val wIoU: {val_iou:.4f} (boundary, α={boundary_alpha})"

        elif iou_mode == "sparse_labels":
            # Sparse labels IoU - FP only in labeled areas
            val_iou, per_class_ious, recalls, precisions = landcover_iou(
                pred=all_preds,
                target=all_targets,
                num_classes=num_classes,
                ignore_index=ignore_index,
                mode="sparse_labels",
                background_class=background_class,
            )
            iou_display = (
                f"Val Sparse IoU: {val_iou:.4f} (bg={background_class} ignored)"
            )

        else:
            raise ValueError(f"Unknown validation_iou_mode: {validation_iou_mode}")

        val_ious.append(val_iou)

        # Update learning rate based on IoU
        lr_scheduler.step(val_iou)

        # Print metrics
        logger.info(
            "Epoch %d/%d: Train Loss: %.4f, Val Loss: %.4f, %s",
            epoch + 1,
            num_epochs,
            train_loss,
            val_loss,
            iou_display,
        )

        # Call training callback if provided
        if training_callback is not None:
            try:
                # Determine if this is the best epoch
                is_best = val_iou > best_iou

                # Call callback with positional arguments
                training_callback(
                    epoch=epoch,
                    train_loss=train_loss,
                    val_loss=val_loss,
                    val_iou=val_iou,
                    val_dice=0.0,  # Dice score not computed in this loop
                    is_best=is_best,
                )
            except Exception as e:
                logger.warning("Training callback error: %s", e)

        # Save best model based on validation IoU
        if val_iou > best_iou:
            best_iou = val_iou
            logger.info("New best model! %s", iou_display)
            best_ckpt_path = os.path.join(output_dir, "best_model.pth")
            _save_checkpoint_with_sidecar(model.state_dict(), best_ckpt_path)

        # Save checkpoint every 10 epochs if not save_best_only
        if not save_best_only and ((epoch + 1) % 10 == 0 or epoch == num_epochs - 1):
            epoch_ckpt_path = os.path.join(
                output_dir, f"checkpoint_epoch_{epoch+1}.pth"
            )
            _save_checkpoint_with_sidecar(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "scheduler_state_dict": lr_scheduler.state_dict(),
                    "best_iou": best_iou,
                    "architecture": architecture,
                    "encoder_name": encoder_name,
                    "num_channels": num_channels,
                    "num_classes": num_classes,
                    "train_losses": train_losses,
                    "val_losses": val_losses,
                    "val_ious": val_ious,
                    "validation_iou_mode": validation_iou_mode,
                },
                epoch_ckpt_path,
            )

    # Mode-agnostic display labels
    mode_labels = {
        "standard": "Standard IoU",
        "mean": "Mean IoU",
        "perclass_frequency": "Frequency-Weighted IoU",
        "boundary_weighted": "Boundary-Weighted IoU",
        "sparse_labels": "Sparse Labels IoU",
    }
    iou_label = mode_labels.get(validation_iou_mode, validation_iou_mode)

    logger.info("Training complete! Best %s: %.4f", iou_label, best_iou)
    logger.info("Best model saved to: %s", os.path.join(output_dir, "best_model.pth"))

    # Plot training curves if requested
    if plot_curves:
        try:
            import matplotlib.pyplot as plt

            fig, axes = plt.subplots(1, 2, figsize=(12, 4))

            # Loss plot
            axes[0].plot(train_losses, label="Train Loss")
            axes[0].plot(val_losses, label="Val Loss")
            axes[0].set_xlabel("Epoch")
            axes[0].set_ylabel("Loss")
            axes[0].set_title("Training and Validation Loss")
            axes[0].legend()

            # IoU plot
            axes[1].plot(val_ious, label=f"Val {iou_label}", color="green")
            axes[1].axhline(
                y=best_iou, color="r", linestyle="--", label=f"Best: {best_iou:.4f}"
            )
            axes[1].set_xlabel("Epoch")
            axes[1].set_ylabel(iou_label)
            axes[1].set_title(f"Validation {iou_label}")
            axes[1].legend()

            plt.tight_layout()
            plot_filename = f"training_curves_{validation_iou_mode}.png"
            plt.savefig(os.path.join(output_dir, plot_filename), dpi=150)
            plt.show()
            logger.info(
                "Training curves saved to: %s",
                os.path.join(output_dir, plot_filename),
            )
        except Exception as e:
            logger.warning("Could not plot training curves: %s", e)

    # Load best model weights
    best_model_path = os.path.join(output_dir, "best_model.pth")
    if os.path.exists(best_model_path):
        model.load_state_dict(_safe_torch_load(best_model_path, map_location=device))
        logger.info("Loaded best model (%s: %.4f)", iou_label, best_iou)

    return model


def evaluate_sparse_iou(
    model: torch.nn.Module,
    images_dir: str,
    labels_dir: str,
    num_classes: int,
    num_channels: int = 3,
    batch_size: int = 8,
    background_class: int = 0,
    ignore_index: Union[int, bool] = False,
    device: Optional[torch.device] = None,
    verbose: bool = True,
) -> Dict[str, Any]:
    """
    Evaluate a trained model using sparse labels IoU.

    This function is designed for incomplete/sparse ground truth where
    background (0) means "unlabeled" rather than "definitely not this class".
    Predictions in background areas are NOT penalized as false positives.

    Use this for post-training evaluation when your training masks are incomplete.

    Args:
        model: Trained segmentation model
        images_dir: Directory containing validation images
        labels_dir: Directory containing validation labels
        num_classes: Number of classes, matching the model output channels
        num_channels: Number of input channels (default: 3)
        batch_size: Batch size for evaluation (default: 8)
        background_class: Class ID for background/unlabeled pixels (default: 0)
        ignore_index: Class to ignore during evaluation.
            - If int: specific class index to ignore
            - If False: no class ignored (default)
        device: Torch device (auto-detected if None)
        verbose: Print detailed results (default: True)

    Returns:
        Dictionary containing:
        - 'mean_sparse_iou': Mean IoU across all non-background classes
        - 'per_class_iou': Dict of class_id -> IoU
        - 'per_class_recall': Dict of class_id -> recall (sensitivity)
        - 'per_class_precision': Dict of class_id -> precision
        - 'mean_recall': Mean recall across classes
        - 'mean_precision': Mean precision across classes

    Example:
        >>> model = torch.load("best_model.pth")
        >>> results = evaluate_sparse_iou(
        ...     model=model,
        ...     images_dir="tiles/images",
        ...     labels_dir="tiles/labels",
        ...     num_classes=18,
        ...     background_class=0,
        ... )
        >>> print(f"Sparse IoU: {results['mean_sparse_iou']:.4f}")
    """
    import os
    import numpy as np
    import rasterio
    from PIL import Image
    from torch.utils.data import DataLoader, Dataset

    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size}")

    model.to(device)
    model.eval()

    # Get all image and label files
    image_extensions = (".tif", ".tiff", ".png", ".jpg", ".jpeg")
    image_files = sorted(
        [
            os.path.join(images_dir, f)
            for f in os.listdir(images_dir)
            if f.lower().endswith(image_extensions)
        ]
    )
    label_files = sorted(
        [
            os.path.join(labels_dir, f)
            for f in os.listdir(labels_dir)
            if f.lower().endswith(image_extensions)
        ]
    )

    if len(image_files) != len(label_files):
        raise ValueError(
            f"Mismatch: {len(image_files)} images vs {len(label_files)} labels"
        )

    if verbose:
        logger.info("=" * 60)
        logger.info("SPARSE LABELS IoU EVALUATION")
        logger.info("=" * 60)
        logger.info("Evaluating %d image-label pairs", len(image_files))
        logger.info(
            "Background class: %d (predictions here NOT penalized)", background_class
        )
        logger.info("Number of classes: %d", num_classes)

    class _SparseEvalDataset(Dataset):
        def __init__(self, img_paths, lbl_paths, channels):
            self.img_paths = img_paths
            self.lbl_paths = lbl_paths
            self.channels = channels

        def __len__(self):
            return len(self.img_paths)

        def __getitem__(self, idx):
            img_path = self.img_paths[idx]
            if img_path.lower().endswith((".tif", ".tiff")):
                with rasterio.open(img_path) as src:
                    image = src.read()[: self.channels]
            else:
                with Image.open(img_path) as img:
                    image = np.array(img)
                    if image.ndim == 2:
                        image = np.expand_dims(image, 0)
                    elif image.ndim == 3:
                        image = np.transpose(image, (2, 0, 1))
                    image = image[: self.channels]

            label_path = self.lbl_paths[idx]
            if label_path.lower().endswith((".tif", ".tiff")):
                with rasterio.open(label_path) as src:
                    label = src.read(1)
            else:
                with Image.open(label_path) as lbl:
                    label = np.array(lbl)
                    if label.ndim == 3:
                        label = label[:, :, 0]

            image = image.astype(np.float32)
            if image.size > 0 and image.max() > 1.0:
                image = image / 255.0

            return torch.from_numpy(image), torch.from_numpy(label.astype(np.int64))

    eval_dataset = _SparseEvalDataset(image_files, label_files, num_channels)

    def _collate_maybe_variable(batch):
        first_shape = batch[0][0].shape
        if len(batch) > 1 and all(
            img.shape == first_shape and lbl.shape == batch[0][1].shape
            for img, lbl in batch
        ):
            return [
                (
                    torch.stack([b[0] for b in batch]),
                    torch.stack([b[1] for b in batch]),
                )
            ]
        return [(img.unsqueeze(0), lbl.unsqueeze(0)) for img, lbl in batch]

    eval_loader = DataLoader(
        eval_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        collate_fn=_collate_maybe_variable,
    )

    smooth = 1e-6
    bg_class = background_class if background_class is not None else 0
    resolved_ignore = _resolve_ignore_index(ignore_index)

    # Stream per-class TP, FN, and sparse FP counts on device without per-batch
    # host syncs or materializing all predictions and targets in memory.
    tp = torch.zeros(num_classes, dtype=torch.long, device=device)
    fn = torch.zeros(num_classes, dtype=torch.long, device=device)
    fp_sparse = torch.zeros(num_classes, dtype=torch.long, device=device)

    processed = 0
    next_log = 50
    with torch.no_grad():
        for chunks in eval_loader:
            for images, targets in chunks:
                images = images.to(device)
                outputs = model(images)
                if outputs.shape[1] != num_classes:
                    raise ValueError(
                        f"Model output channels ({outputs.shape[1]}) do not match "
                        f"num_classes ({num_classes})."
                    )
                preds = torch.argmax(outputs, dim=1)
                targets = targets.to(preds.device)
                if tp.device != preds.device:
                    tp = tp.to(preds.device)
                    fn = fn.to(preds.device)
                    fp_sparse = fp_sparse.to(preds.device)

                _accumulate_sparse_counts(
                    preds,
                    targets,
                    num_classes,
                    bg_class,
                    resolved_ignore,
                    tp,
                    fn,
                    fp_sparse,
                )

                processed += images.shape[0]
                if verbose and processed >= next_log:
                    logger.info(
                        "   Processed %d/%d tiles...", processed, len(image_files)
                    )
                    next_log += 50

    tp = tp.cpu().to(torch.float64)
    fn = fn.cpu().to(torch.float64)
    fp_sparse = fp_sparse.cpu().to(torch.float64)

    # Build results dictionary
    ious = []
    per_class_iou_dict = {}
    per_class_recall_dict = {}
    per_class_precision_dict = {}

    for cls in range(num_classes):
        if cls == bg_class:
            continue
        if resolved_ignore is not None and cls == resolved_ignore:
            continue

        cls_tp = tp[cls].item()
        cls_fn = fn[cls].item()
        cls_fp = fp_sparse[cls].item()
        union_sparse = cls_tp + cls_fn + cls_fp

        if union_sparse > 0:
            iou = (cls_tp + smooth) / (union_sparse + smooth)
            ious.append(iou)
            per_class_iou_dict[cls] = iou
        else:
            per_class_iou_dict[cls] = 0.0

        per_class_recall_dict[cls] = (
            cls_tp / (cls_tp + cls_fn) if (cls_tp + cls_fn) > 0 else 0.0
        )
        per_class_precision_dict[cls] = (
            cls_tp / (cls_tp + cls_fp) if (cls_tp + cls_fp) > 0 else 0.0
        )

    mean_iou = sum(ious) / len(ious) if ious else 0.0

    # Calculate means over evaluated foreground classes
    if per_class_recall_dict:
        mean_recall = sum(per_class_recall_dict.values()) / len(per_class_recall_dict)
        mean_precision = sum(per_class_precision_dict.values()) / len(
            per_class_precision_dict
        )
    else:
        mean_recall = 0.0
        mean_precision = 0.0

    results = {
        "mean_sparse_iou": mean_iou,
        "per_class_iou": per_class_iou_dict,
        "per_class_recall": per_class_recall_dict,
        "per_class_precision": per_class_precision_dict,
        "mean_recall": mean_recall,
        "mean_precision": mean_precision,
    }

    if verbose:
        logger.info("SPARSE LABELS IoU RESULTS:")
        logger.info(
            "   (Predictions in background areas NOT counted as false positives)"
        )
        logger.info("   %-8s %8s %8s %10s", "Class", "IoU", "Recall", "Precision")
        logger.info("   %s", "-" * 36)
        for cls in sorted(per_class_iou_dict.keys()):
            iou = per_class_iou_dict.get(cls, 0.0)
            recall = per_class_recall_dict.get(cls, 0.0)
            precision = per_class_precision_dict.get(cls, 0.0)
            logger.info("   %-8s %8.4f %8.4f %10.4f", cls, iou, recall, precision)

        logger.info("   %s", "-" * 36)
        logger.info(
            "   %-8s %8.4f %8.4f %10.4f",
            "MEAN",
            mean_iou,
            mean_recall,
            mean_precision,
        )
        logger.info("Sparse IoU evaluation complete!")
        logger.info("=" * 60)

    return results


# Export main functions
__all__ = [
    "DiceLoss",
    "FocalLoss",
    "LandcoverCrossEntropyLoss",
    "TverskyLoss",
    "UnifiedFocalLoss",
    "landcover_iou",
    "get_landcover_loss_function",
    "compute_class_weights",
    "train_segmentation_landcover",
    "evaluate_sparse_iou",
]
