"""Shared loss functions for GeoAI training modules."""

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

__all__ = ["SafeCrossEntropyLoss"]


class SafeCrossEntropyLoss(nn.Module):
    """Cross-entropy loss that gracefully handles batches where every target is ignored.

    Standard ``torch.nn.CrossEntropyLoss(reduction="mean")`` produces ``NaN`` when all
    pixels or samples in a batch equal ``ignore_index``. ``SafeCrossEntropyLoss``
    returns a zero loss connected to the autograd graph in that case so backward
    passes remain finite and stable.

    This class is defined at module scope so it can be pickled (for example with
    multiprocessing workers or checkpoint serialization).

    Args:
        weight: Optional manual rescaling weight given to each class.
        ignore_index: Target value that is ignored and does not contribute to
            the input gradient. Defaults to ``-100``.
        reduction: Reduction mode: ``"none"``, ``"mean"``, or ``"sum"``.
            Defaults to ``"mean"``.
        label_smoothing: Label smoothing factor in ``[0.0, 1.0]``. Defaults
            to ``0.0``.
    """

    def __init__(
        self,
        weight: Optional[torch.Tensor] = None,
        ignore_index: int = -100,
        reduction: str = "mean",
        label_smoothing: float = 0.0,
    ) -> None:
        super().__init__()
        if reduction not in ("none", "mean", "sum"):
            raise ValueError(
                f"Invalid reduction mode '{reduction}'. "
                "Expected one of 'none', 'mean', or 'sum'."
            )
        if weight is not None:
            self.register_buffer("weight", weight)
        else:
            self.weight: Optional[torch.Tensor] = None
        self.ignore_index = ignore_index
        self.reduction = reduction
        self.label_smoothing = label_smoothing

    def forward(self, input: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """Compute cross-entropy loss with safe handling for all-ignored batches.

        Args:
            input: Predicted logits of shape ``(N, C, ...)``.
            target: Ground-truth class indices of shape ``(N, ...)``.

        Returns:
            Loss tensor. Scalar when ``reduction`` is ``"mean"`` or ``"sum"``,
            or tensor matching ``target.shape`` when ``reduction`` is ``"none"``.
        """
        valid_mask = target != self.ignore_index
        if not target.is_floating_point() and not torch.any(valid_mask):
            if input.ndim < 1:
                raise ValueError(
                    "Expected input tensor to have at least one dimension."
                )
            expected_shape = (
                torch.Size([])
                if input.ndim == 1
                else torch.Size((input.shape[0], *input.shape[2:]))
            )
            if target.shape != expected_shape:
                raise ValueError(
                    "Expected target shape "
                    f"{tuple(expected_shape)} for input shape {tuple(input.shape)}, "
                    f"got {tuple(target.shape)}."
                )
            # Sum an empty view of input to stay connected to autograd with the
            # same dtype/device without overflowing float16 on large logit tensors.
            zero = input.reshape(-1)[:0].sum()
            if self.reduction == "none":
                return (
                    torch.zeros(
                        target.shape,
                        dtype=input.dtype,
                        device=input.device,
                    )
                    + zero
                )
            return zero

        return F.cross_entropy(
            input,
            target,
            weight=self.weight,
            ignore_index=self.ignore_index,
            reduction=self.reduction,
            label_smoothing=self.label_smoothing,
        )
