"""Regression tests for all-ignored cross-entropy validation."""

import pytest
import torch

from geoai._loss import SafeCrossEntropyLoss


def test_all_ignored_target_still_validates_shape():
    """An ignored target must not hide a mismatched batch dimension."""
    logits = torch.randn(2, 3)
    mismatched_target = torch.tensor([-100])

    with pytest.raises(ValueError, match="Expected target shape"):
        SafeCrossEntropyLoss(ignore_index=-100)(logits, mismatched_target)
