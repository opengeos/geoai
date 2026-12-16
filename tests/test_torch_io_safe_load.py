"""Regression tests for safe checkpoint loading."""

from unittest.mock import patch

import pytest

from geoai._torch_io import _safe_torch_load


def test_safe_torch_load_does_not_retry_unrelated_typeerror():
    """A load-time TypeError mentioning weights_only is not a compatibility error."""
    error = TypeError("checkpoint decoder failed while weights_only=True")

    with patch("geoai._torch_io.torch.load", side_effect=error) as load:
        with pytest.raises(TypeError, match="checkpoint decoder failed"):
            _safe_torch_load("model.pt")

    load.assert_called_once_with("model.pt", map_location=None, weights_only=True)


def test_safe_torch_load_does_not_retry_different_unexpected_keyword():
    """A different unsupported keyword must not trigger the compatibility retry."""
    error = TypeError("unexpected keyword argument 'foo'; weights_only=True")

    with patch("geoai._torch_io.torch.load", side_effect=error) as load:
        with pytest.raises(TypeError, match="unexpected keyword argument 'foo'"):
            _safe_torch_load("model.pt")

    load.assert_called_once_with("model.pt", map_location=None, weights_only=True)


def test_safe_torch_load_supports_torch_without_weights_only_keyword():
    """Older PyTorch versions still fall back when the keyword is unsupported."""
    results = [
        TypeError("load() got an unexpected keyword argument 'weights_only'"),
        {"state_dict": {}},
    ]

    with patch("geoai._torch_io.torch.load", side_effect=results) as load:
        result = _safe_torch_load("model.pt", map_location="cpu")

    assert result == {"state_dict": {}}
    assert load.call_args_list[0].kwargs["weights_only"] is True
    assert "weights_only" not in load.call_args_list[1].kwargs
