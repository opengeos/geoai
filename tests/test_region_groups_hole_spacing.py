"""region_groups measures holes in the same units as min_size when spacing is set."""

import numpy as np
import pytest

from geoai.utils.geometry import region_groups


def _square_with_hole(hole_px):
    arr = np.zeros((120, 120), dtype=np.uint8)
    arr[5:25, 5:25] = 1
    lo = 15 - hole_px // 2
    arr[lo : lo + hole_px, lo : lo + hole_px] = 0
    return arr


def test_hole_larger_than_threshold_is_kept_with_spacing():
    # 6 x 6 px hole at 10 m spacing is 3600 m^2, above min_size=1000 m^2.
    labels, df = region_groups(
        _square_with_hole(6),
        min_size=1000,
        properties=["label", "area"],
        spacing=(10, 10),
    )

    assert labels[15, 15] == 0
    assert df["area"].tolist() == [36400.0]


def test_hole_smaller_than_threshold_is_filled_with_spacing():
    # 3 x 3 px hole at 10 m spacing is 900 m^2, below min_size=1000 m^2.
    labels, df = region_groups(
        _square_with_hole(3),
        min_size=1000,
        properties=["label", "area"],
        spacing=(10, 10),
    )

    assert labels[15, 15] != 0
    assert df["area"].tolist() == [40000.0]


def test_background_touching_the_image_edge_is_not_filled():
    # The ring of background around the square touches the image edge, so
    # it is not a hole even though its area (0.76) is below min_size (1).
    arr = np.zeros((20, 20), dtype=np.uint8)
    arr[1:19, 1:19] = 1

    labels, df = region_groups(
        arr, min_size=1, properties=["label", "area"], spacing=(0.1, 0.1)
    )

    assert int((labels > 0).sum()) == 324
    assert df["area"].tolist() == pytest.approx([3.24])
