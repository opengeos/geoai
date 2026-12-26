#!/usr/bin/env python

"""Tests for `geoai.esrgan` module."""

import inspect
import os
import tempfile
import unittest
from unittest.mock import MagicMock, patch

import numpy as np
import torch


class TestEsrganImport(unittest.TestCase):
    """Tests for esrgan module import behavior."""

    def test_module_imports(self):
        """Test that the esrgan module can be imported."""
        import geoai.esrgan

        self.assertTrue(hasattr(geoai.esrgan, "ESRGAN"))
        self.assertTrue(hasattr(geoai.esrgan, "ESRGANGenerator"))
        self.assertTrue(hasattr(geoai.esrgan, "Discriminator"))
        self.assertTrue(hasattr(geoai.esrgan, "NormalizeToVGG"))


class TestEsrganSignatures(unittest.TestCase):
    """Signature-focused tests to keep things lightweight."""

    def test_esrgan_init_params(self):
        """Test ESRGAN.__init__ has expected parameters."""
        from geoai.esrgan import ESRGAN

        sig = inspect.signature(ESRGAN.__init__)
        self.assertIn("scale", sig.parameters)
        self.assertIn("band", sig.parameters)
        self.assertIn("manual_seed", sig.parameters)
        self.assertIn("data_path", sig.parameters)
        self.assertIn("model_path", sig.parameters)

    def test_train_esrgan_params(self):
        """Test train_esrgan has expected parameters."""
        from geoai.esrgan import ESRGAN

        sig = inspect.signature(ESRGAN.train_esrgan)
        self.assertIn("low_res", sig.parameters)
        self.assertIn("high_res", sig.parameters)
        self.assertIn("load_tensors", sig.parameters)
        self.assertIn("lr_generator", sig.parameters)
        self.assertIn("lr_discriminator", sig.parameters)
        self.assertIn("lambda_pixel", sig.parameters)
        self.assertIn("lambda_vgg", sig.parameters)
        self.assertIn("lambda_discriminator", sig.parameters)
        self.assertIn("batch_size", sig.parameters)
        self.assertIn("num_epochs", sig.parameters)
        self.assertIn("warmup_epochs", sig.parameters)


class TestEsrganForwardPasses(unittest.TestCase):
    """Forward-pass smoke tests for core torch modules."""

    def test_generator_forward_shape(self):
        """Generator should return a tensor with scaled spatial dimensions."""
        import torch
        from geoai.esrgan import ESRGANGenerator

        model = ESRGANGenerator(in_nc=1, out_nc=1, nf=16, nb=2, gc=8, scale=4)
        x = torch.randn(2, 1, 16, 16)
        y = model(x)
        self.assertEqual(tuple(y.shape), (2, 1, 64, 64))

    def test_discriminator_forward_shape(self):
        """Discriminator should return a (N, 1) score tensor."""
        import torch
        from geoai.esrgan import Discriminator

        model = Discriminator()
        x = torch.randn(4, 1, 64, 64)
        y = model(x)
        self.assertEqual(tuple(y.shape), (4, 1))


class TestNormalizeToVGG(unittest.TestCase):
    """Tests for NormalizeToVGG."""

    def test_normalize_buffers_exist(self):
        """NormalizeToVGG should register mean/std buffers."""
        from geoai.esrgan import NormalizeToVGG

        norm = NormalizeToVGG()
        self.assertTrue(hasattr(norm, "mean"))
        self.assertTrue(hasattr(norm, "std"))

    def test_normalize_forward_broadcast(self):
        """Normalize should broadcast (1,3,1,1) stats across a batch."""
        import torch
        from geoai.esrgan import NormalizeToVGG

        norm = NormalizeToVGG()
        x = torch.zeros(2, 3, 8, 8)
        y = norm(x)
        self.assertEqual(tuple(y.shape), (2, 3, 8, 8))


class TestVGGPerceptualLoss(unittest.TestCase):
    """Tests for VGGPerceptualLoss with mocked VGG to avoid downloads."""

    @patch("geoai.esrgan.models.vgg19")
    def test_init_uses_vgg_features(self, mock_vgg19):
        """VGGPerceptualLoss should slice vgg19().features without requiring weights."""
        import torch
        import torch.nn as nn
        from geoai.esrgan import VGGPerceptualLoss

        mock_model = MagicMock()
        mock_model.features = nn.Sequential(*[nn.Identity() for _ in range(20)])
        mock_vgg19.return_value = mock_model

        loss_fn = VGGPerceptualLoss(layer_index=9)
        self.assertTrue(hasattr(loss_fn, "slice"))

        x = torch.randn(1, 3, 16, 16)
        y = torch.randn(1, 3, 16, 16)
        out = loss_fn(x, y)
        self.assertTrue(torch.is_tensor(out))


class TestEsrganDataPreprocessHelpers(unittest.TestCase):
    """Tests for preprocessing helper methods."""

    def test_match_nulls_same_shape(self):
        """_match_nulls should zero-out arr1 where arr2 is <=0 or nan when shapes match."""
        from geoai.esrgan import ESRGANDataPreprocess

        arr1 = np.ones((4, 4), dtype=np.float32)
        arr2 = np.ones((4, 4), dtype=np.float32)
        arr2[0, 0] = 0
        arr2[1, 1] = np.nan

        out1, out2 = ESRGANDataPreprocess._match_nulls(arr1.copy(), arr2.copy())
        self.assertEqual(out1[0, 0], 0)
        self.assertEqual(out1[1, 1], 0)
        self.assertEqual(out2[0, 0], 0)
        self.assertEqual(out2[1, 1], 0)

    def test_match_nulls_resample_shape(self):
        """_match_nulls should handle shape mismatch by resampling arr2 to arr1's shape."""
        from geoai.esrgan import ESRGANDataPreprocess

        arr1 = np.ones((8, 8), dtype=np.float32)
        arr2 = np.ones((16, 16), dtype=np.float32)
        arr2[0:4, 0:4] = 0

        out1, out2 = ESRGANDataPreprocess._match_nulls(arr1.copy(), arr2.copy())
        self.assertEqual(out1.shape, (8, 8))
        self.assertEqual(out2.shape, (16, 16))
        self.assertTrue(np.any(out1 == 0))


class TestPreprocessSingleInputsNoData(unittest.TestCase):
    """Regression tests for NoData handling in the downsampling tiler (#1174)."""

    def _downsample(self, arr, nodata, resample_method="average"):
        """Tile a small raster and read back the target and input tiles.

        Args:
            arr: 4x4 source array.
            nodata: NoData value to declare on the source, or None.
            resample_method: Resampling method passed to the tiler.

        Returns:
            Tuple of (target array, target nodata, input array, input nodata).
        """
        try:
            from osgeo import gdal, gdal_array  # noqa: F401
        except ImportError:
            self.skipTest("GDAL Python bindings are not available")
        import rasterio
        from geoai.esrgan import ESRGANDataPreprocess

        ds = gdal.GetDriverByName("MEM").Create("", 4, 4, 1, gdal.GDT_Float32)
        ds.SetGeoTransform((0, 1, 0, 4, 0, -1))
        ds.GetRasterBand(1).WriteArray(arr)
        if nodata is not None:
            ds.GetRasterBand(1).SetNoDataValue(nodata)

        with tempfile.TemporaryDirectory() as tmp:
            prep = ESRGANDataPreprocess.__new__(ESRGANDataPreprocess)
            prep.output_dir = tmp
            prep.tile_size = 4
            prep.overlap = 0
            prep.scale_factor = 2
            prep.preprocess_single_inputs(ds, 1, resample_method=resample_method)
            result = []
            for kind in ("target", "input"):
                path = os.path.join(tmp, kind, "1", "tile_band1_0_0.tif")
                with rasterio.open(path) as src:
                    result.extend([src.read(1), src.nodata])
        return tuple(result)

    def test_nodata_excluded_from_downsampled_tile(self):
        """A NoData pixel must not leak into the resampled input tile."""
        arr = np.full((4, 4), 10, dtype=np.float32)
        arr[0, 0] = -9999
        for method in ("average", "bilinear", "min"):
            with self.subTest(method=method):
                target, target_nd, low, low_nd = self._downsample(arr, -9999, method)
                np.testing.assert_array_equal(target, arr)
                np.testing.assert_allclose(low, np.full((2, 2), 10), rtol=1e-5)
                self.assertEqual(target_nd, -9999)
                self.assertEqual(low_nd, -9999)

    def test_all_nodata_block_stays_nodata(self):
        """An output pixel with no valid sources must remain NoData."""
        arr = np.full((4, 4), 10, dtype=np.float32)
        arr[:2, :2] = -9999
        _, _, low, _ = self._downsample(arr, -9999)
        np.testing.assert_allclose(low, [[-9999, 10], [10, 10]], rtol=1e-5)

    def test_source_without_nodata(self):
        """Sources with no declared NoData must still tile normally."""
        arr = np.full((4, 4), 10, dtype=np.float32)
        _, target_nd, low, low_nd = self._downsample(arr, None)
        np.testing.assert_allclose(low, np.full((2, 2), 10), rtol=1e-5)
        self.assertIsNone(target_nd)
        self.assertIsNone(low_nd)


class TestEsrganManualSeedZero(unittest.TestCase):
    """``manual_seed=0`` is a valid seed and must not be treated as unset."""

    def _to_tensor_with_seed_zero(self, out_dir):
        from geoai.esrgan import ESRGANDataPreprocess

        pre = ESRGANDataPreprocess.__new__(ESRGANDataPreprocess)
        pre.output_dir = out_dir
        pre.tile_size = 8
        pre.scale_factor = 2

        def fake_array(path, resolution, band):
            size = resolution[0] * resolution[1]
            return np.arange(1, size + 1, dtype=np.float32).reshape(resolution)

        # The augmentation noise draws from the global NumPy state, so skip it
        # to compare only the order chosen by the seeded generator.
        with (
            patch.object(pre, "_get_as_array", side_effect=fake_array),
            patch.object(pre, "_noise", side_effect=lambda arr: arr),
        ):
            return pre.to_tensor(save_tensor=False, manual_seed=0, verbose=False)

    def test_to_tensor_seed_zero_is_reproducible(self):
        with tempfile.TemporaryDirectory() as tmp:
            for sub in ("target", "input"):
                os.makedirs(os.path.join(tmp, sub, "1"))
                for name in ("a.tif", "b.tif"):
                    open(os.path.join(tmp, sub, "1", name), "w").close()

            x1, y1 = self._to_tensor_with_seed_zero(tmp)
            x2, y2 = self._to_tensor_with_seed_zero(tmp)

        self.assertTrue(torch.equal(x1, x2))
        self.assertTrue(torch.equal(y1, y2))

    def test_esrgan_init_applies_seed_zero(self):
        from geoai.esrgan import ESRGAN

        with tempfile.TemporaryDirectory() as tmp, torch.random.fork_rng(devices=[]):
            torch.manual_seed(123)
            unseeded = ESRGAN(model_path=tmp)
            self.assertIsNone(unseeded.manual_seed)
            self.assertEqual(torch.initial_seed(), 123)

            seeded = ESRGAN(manual_seed=0, model_path=tmp)
            self.assertEqual(seeded.manual_seed, 0)
            self.assertEqual(torch.initial_seed(), 0)


class TestPredictGeotiffSuperres(unittest.TestCase):
    def test_predict_geotiff_superres_writes_scaled_raster(self):
        try:
            import tempfile

            import rasterio
            from rasterio.transform import Affine
            import torch
            import torch.nn as nn
            import torch.nn.functional as F

            from geoai.inference import predict_geotiff_superres
        except ImportError as e:
            self.skipTest(f"Missing dependency for superres inference test: {e}")

        class DummyUpsample(nn.Module):
            def __init__(self, scale: int):
                super().__init__()
                self.scale = scale

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return F.interpolate(x, scale_factor=self.scale, mode="nearest")

        scale = 4
        h, w = 10, 12
        transform = Affine(2.0, 0.0, 100.0, 0.0, -2.0, 200.0)
        crs = "EPSG:4326"

        data = np.arange(h * w, dtype=np.float32).reshape(h, w)

        with tempfile.TemporaryDirectory() as tmpdir:
            in_path = f"{tmpdir}/in.tif"
            out_path = f"{tmpdir}/out.tif"

            profile = {
                "driver": "GTiff",
                "height": h,
                "width": w,
                "count": 1,
                "dtype": "float32",
                "crs": crs,
                "transform": transform,
                "nodata": None,
            }

            with rasterio.open(in_path, "w", **profile) as dst:
                dst.write(data, 1)

            model = DummyUpsample(scale=scale)

            predict_geotiff_superres(
                model=model,
                input_raster=in_path,
                output_raster=out_path,
                scale=scale,
                tile_size=6,
                overlap=2,
                batch_size=2,
                input_bands=[1],
                num_classes=1,
                output_dtype="float32",
                output_nodata=-9999.0,
                blend_mode="spline",
                tta=False,
                preprocess_fn=lambda x: x.astype(np.float32),
                device="cpu",
                verbose=False,
            )

            with rasterio.open(out_path) as src:
                self.assertEqual(src.width, w * scale)
                self.assertEqual(src.height, h * scale)
                self.assertEqual(src.count, 1)
                self.assertEqual(src.crs.to_string(), crs)

                # Pixel sizes should be divided by scale
                self.assertAlmostEqual(src.transform.a, transform.a / scale)
                self.assertAlmostEqual(src.transform.e, transform.e / scale)
                self.assertAlmostEqual(src.transform.c, transform.c)
                self.assertAlmostEqual(src.transform.f, transform.f)

                out = src.read(1)
                self.assertEqual(out.shape, (h * scale, w * scale))
                self.assertNotEqual(float(out[0, 0]), -9999.0)

                # With nearest-neighbor upsampling, the top-left scale x scale block matches input[0,0]
                self.assertAlmostEqual(float(out[0, 0]), float(data[0, 0]))
                self.assertAlmostEqual(
                    float(out[scale - 1, scale - 1]), float(data[0, 0])
                )


if __name__ == "__main__":
    unittest.main()
