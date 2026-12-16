"""Regression tests for shared non-maximum suppression helpers."""

import numpy as np
import pytest

from geoai._geo_vision import nms_boxes


@pytest.mark.parametrize("threshold", [-0.1, 1.1, np.nan, np.inf, -np.inf])
def test_nms_rejects_invalid_iou_thresholds(threshold):
    """Invalid thresholds must not silently suppress unrelated boxes."""
    detections = [
        {"bbox": [0, 0, 10, 10], "score": 0.9},
        {"bbox": [20, 20, 30, 30], "score": 0.8},
    ]

    with pytest.raises(ValueError, match="iou_threshold"):
        nms_boxes(detections, iou_threshold=threshold)
