"""URL sources served with ``Content-Encoding`` must be decoded before PIL."""

import gzip
import io
import unittest
from unittest.mock import MagicMock, patch

import requests
import urllib3
from PIL import Image

from geoai import auto, onnx


def _gzip_png_response(*args, **kwargs):
    """Build a streamed ``requests.Response`` carrying a gzip-encoded PNG."""
    png = io.BytesIO()
    Image.new("RGB", (8, 6), (10, 20, 30)).save(png, format="PNG")
    response = requests.Response()
    response.status_code = 200
    response.raw = urllib3.HTTPResponse(
        body=io.BytesIO(gzip.compress(png.getvalue())),
        headers={"content-encoding": "gzip"},
        status=200,
        preload_content=False,
        decode_content=False,  # what requests.adapters passes
    )
    return response


@patch("requests.get", side_effect=_gzip_png_response)
class TestGzipEncodedUrlSource(unittest.TestCase):
    url = "https://example.com/image.png"

    def test_onnx_predict(self, _get):
        model = onnx.ONNXGeoModel.__new__(onnx.ONNXGeoModel)
        model.tile_size = 512
        model.task = "semantic-segmentation"
        model._predict_single = MagicMock(return_value={})

        model.predict(self.url)

        self.assertEqual(model._predict_single.call_args[0][0].shape, (3, 6, 8))

    def test_auto_predict(self, _get):
        model = auto.AutoGeoModel.__new__(auto.AutoGeoModel)
        model.tile_size = 512
        model.task = "semantic-segmentation"
        model._predict_single = MagicMock(return_value={})

        model.predict(self.url)

        self.assertIn(
            (3, 6, 8),
            [getattr(arg, "shape", None) for arg in model._predict_single.call_args[0]],
        )

    def test_auto_predict_detection(self, _get):
        model = auto.AutoGeoModel.__new__(auto.AutoGeoModel)
        model.task = "zero-shot-object-detection"
        model.processor = MagicMock()

        # The missing-prompt error is raised only after the image has loaded.
        with self.assertRaisesRegex(ValueError, "Text prompt is required"):
            model._predict_detection(self.url)


if __name__ == "__main__":
    unittest.main()
