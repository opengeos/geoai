#!/usr/bin/env python

"""Tests for `geoai.onnx` module (ONNX Runtime support)."""

import inspect
import sys
import unittest
from unittest.mock import MagicMock, patch

from geoai import onnx


class TestCheckOnnxDeps(unittest.TestCase):
    """Tests for the _check_onnx_deps function."""

    def test_success_when_both_installed(self):
        """Test that no error is raised when onnx and onnxruntime are available."""
        with patch.dict(sys.modules, {"onnx": MagicMock(), "onnxruntime": MagicMock()}):
            try:
                onnx._check_onnx_deps()
            except ImportError:
                self.fail("_check_onnx_deps raised ImportError unexpectedly")

    def test_raises_when_onnx_missing(self):
        """Test ImportError when onnx package is not installed."""
        with patch.dict(sys.modules, {"onnx": None}):
            with self.assertRaises(ImportError) as ctx:
                onnx._check_onnx_deps()
            self.assertIn("onnx", str(ctx.exception))

    def test_raises_when_onnxruntime_missing(self):
        """Test ImportError when onnxruntime is not installed."""
        with patch.dict(sys.modules, {"onnx": MagicMock(), "onnxruntime": None}):
            with self.assertRaises(ImportError) as ctx:
                onnx._check_onnx_deps()
            self.assertIn("onnxruntime", str(ctx.exception))


class TestCheckTorchDeps(unittest.TestCase):
    """Tests for the _check_torch_deps function."""

    def test_success_when_torch_installed(self):
        """Test no error when torch is available."""
        # torch is already installed in test environment
        try:
            onnx._check_torch_deps()
        except ImportError:
            self.fail("_check_torch_deps raised ImportError unexpectedly")


class TestONNXGeoModelClass(unittest.TestCase):
    """Tests for the ONNXGeoModel class."""

    def test_class_exists(self):
        """Test that ONNXGeoModel is available."""
        self.assertTrue(hasattr(onnx, "ONNXGeoModel"))

    def test_init_signature(self):
        """Test ONNXGeoModel.__init__ has expected parameters."""
        sig = inspect.signature(onnx.ONNXGeoModel.__init__)
        params = list(sig.parameters.keys())
        self.assertIn("self", params)

    def test_predict_method_exists(self):
        """Test that ONNXGeoModel has a predict method."""
        self.assertTrue(hasattr(onnx.ONNXGeoModel, "predict"))

    def test_mask_to_vector_rotated_transform_pixel_area(self):
        """Pixel area must use abs(transform.determinant) for rotations."""
        import numpy as np
        from rasterio.transform import Affine

        # 6 x 10 block = 60 pixels.
        mask = np.zeros((20, 20), dtype=np.uint8)
        mask[2:8, 2:12] = 1
        # A 2 x 2 pixel size checks the normalization, not just the rotation.
        for degrees in (45, 90, 180):
            transform = Affine.rotation(degrees) * Affine.scale(2, -2)
            meta = {"crs": "EPSG:32618", "transform": transform}
            # pixel_area must be 60.0 for every rotation.
            self.assertIsNone(
                onnx.ONNXGeoModel.mask_to_vector(mask, meta, min_object_area=61),
                msg=f"degrees={degrees}",
            )
            result = onnx.ONNXGeoModel.mask_to_vector(mask, meta, min_object_area=59)
            self.assertIsNotNone(result, msg=f"degrees={degrees}")
            self.assertEqual(len(result), 1, msg=f"degrees={degrees}")

    def test_mask_to_vector_rotated_transform_simplify_tolerance(self):
        """simplify_tolerance must be in pixels for rotated transforms too."""
        import numpy as np
        from rasterio.transform import Affine

        # A staircase triangle that simplifies to a 4-vertex ring.
        mask = np.zeros((40, 40), dtype=np.uint8)
        for i in range(30):
            mask[5 + i, 5 : 6 + i] = 1

        counts = {}
        for degrees in (0, 45, 90, 180, 270):
            transform = Affine.rotation(degrees) * Affine.scale(2, -2)
            meta = {"crs": "EPSG:32618", "transform": transform}
            result = onnx.ONNXGeoModel.mask_to_vector(
                mask, meta, min_object_area=1, simplify_tolerance=1.0
            )
            self.assertIsNotNone(result, msg=f"degrees={degrees}")
            counts[degrees] = len(result.geometry.iloc[0].exterior.coords)
        self.assertEqual(counts[0], 5)
        self.assertEqual(set(counts.values()), {counts[0]}, msg=str(counts))


class TestExportToOnnx(unittest.TestCase):
    """Tests for the export_to_onnx function."""

    def test_function_exists(self):
        """Test that export_to_onnx is available."""
        self.assertTrue(hasattr(onnx, "export_to_onnx"))
        self.assertTrue(callable(onnx.export_to_onnx))

    def test_function_signature(self):
        """Test that export_to_onnx has expected parameters."""
        sig = inspect.signature(onnx.export_to_onnx)
        self.assertIn("model_name_or_path", sig.parameters)
        self.assertIn("output_path", sig.parameters)


class TestOnnxModuleFunctions(unittest.TestCase):
    """Tests for module-level ONNX functions."""

    def test_onnx_semantic_segmentation_exists(self):
        """Test that onnx_semantic_segmentation is available."""
        self.assertTrue(hasattr(onnx, "onnx_semantic_segmentation"))
        self.assertTrue(callable(onnx.onnx_semantic_segmentation))

    def test_onnx_image_classification_exists(self):
        """Test that onnx_image_classification is available."""
        self.assertTrue(hasattr(onnx, "onnx_image_classification"))
        self.assertTrue(callable(onnx.onnx_image_classification))


if __name__ == "__main__":
    unittest.main()
