"""Regression tests for spatial split input validation."""

import pytest

from geoai.utils.sampling import create_spatial_splits


@pytest.mark.parametrize(
    "invalid_ratio", [float("nan"), float("inf"), -float("inf"), 10**400, -(10**400)]
)
def test_create_spatial_splits_rejects_non_finite_ratios(invalid_ratio):
    """Reject ratios that are NaN, infinite, or too large for a float."""
    with pytest.raises(ValueError, match="split_ratios values must be finite"):
        create_spatial_splits(
            (0.0, 0.0, 100.0, 100.0),
            split_ratios=(invalid_ratio, 0.5, 0.5),
        )
