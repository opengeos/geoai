"""GeoTIFF outputs must not inherit the driver of a VRT or JPEG 2000 input."""

import os

import numpy as np
import pytest
import rasterio
import rasterio.shutil
import torch
from rasterio.transform import from_origin

from geoai.inference import predict_geotiff
from geoai.train import semantic_inference_on_geotiff
from geoai.utils.raster import clip_raster_by_bbox
from geoai.utils.training import export_geotiff_tiles


@pytest.fixture(params=["VRT", "JP2OpenJPEG", "JP2OpenJPEG-tiled"])
def source(request, tmp_path):
    """A 128 x 128 raster in a non-GeoTIFF format and its pixel values."""
    data = np.random.default_rng(0).integers(1, 3000, (3, 128, 128), dtype="uint16")
    tif = str(tmp_path / "source.tif")
    with rasterio.open(
        tif,
        "w",
        driver="GTiff",
        height=128,
        width=128,
        count=3,
        dtype="uint16",
        crs="EPSG:32611",
        transform=from_origin(500000, 4000000, 10, 10),
    ) as dst:
        dst.write(data)

    if request.param == "VRT":
        path = str(tmp_path / "source.vrt")
        rasterio.shutil.copy(tif, path, driver="VRT")
        return path, data

    if "JP2OpenJPEG" not in rasterio.drivers.raster_driver_extensions().values():
        pytest.skip("GDAL was built without OpenJPEG")
    options = {"QUALITY": "100", "REVERSIBLE": "YES"}
    if request.param == "JP2OpenJPEG-tiled":
        # A block size that is valid for JPEG 2000 but not for GeoTIFF
        options.update({"BLOCKXSIZE": "100", "BLOCKYSIZE": "100"})
    path = str(tmp_path / "source.jp2")
    rasterio.shutil.copy(tif, path, driver="JP2OpenJPEG", **options)
    return path, data


def _read(path):
    with rasterio.open(path) as src:
        assert src.driver == "GTiff"
        return src.read()


def test_clip_raster_by_bbox(source, tmp_path):
    path, data = source
    out = str(tmp_path / "clip.tif")
    clip_raster_by_bbox(path, out, (8, 16, 40, 56), bbox_type="pixel")
    np.testing.assert_array_equal(_read(out), data[:, 8:40, 16:56])


def test_predict_geotiff(source, tmp_path):
    class FirstBand(torch.nn.Module):
        def forward(self, x):
            return x[:, :1]

    path, data = source
    out = str(tmp_path / "prediction.tif")
    predict_geotiff(
        FirstBand(),
        path,
        out,
        tile_size=32,
        overlap=8,
        preprocess_fn=lambda tile: tile,
        device="cpu",
        verbose=False,
    )
    np.testing.assert_allclose(_read(out)[0], data[0], rtol=1e-6)


def test_export_geotiff_tiles(source, tmp_path):
    path, data = source
    out = str(tmp_path / "tiles")
    export_geotiff_tiles(path, out, tile_size=32, stride=32, quiet=True)
    first = os.path.join(out, "images", "tile_000000.tif")
    np.testing.assert_array_equal(_read(first), data[:, :32, :32])


def test_semantic_inference_on_geotiff(source, tmp_path):
    class CheckerBoard(torch.nn.Module):
        def forward(self, x):
            logits = torch.zeros(x.shape[0], 2, *x.shape[2:])
            logits[:, 1, ::2, 1::2] = 1
            logits[:, 1, 1::2, ::2] = 1
            return logits

    path, _ = source
    out, prob = str(tmp_path / "classes.tif"), str(tmp_path / "probabilities.tif")
    semantic_inference_on_geotiff(
        CheckerBoard(),
        path,
        out,
        window_size=128,
        overlap=0,
        device=torch.device("cpu"),
        probability_path=prob,
        quiet=True,
    )
    expected = np.indices((128, 128)).sum(axis=0) % 2
    np.testing.assert_array_equal(_read(out)[0], expected)
    assert _read(prob).shape == (2, 128, 128)


def test_onnx_save_geotiff(source, tmp_path):
    from geoai.onnx import ONNXGeoModel

    path, data = source
    with rasterio.open(path) as src:
        metadata = {"profile": src.profile.copy()}
    out = str(tmp_path / "onnx.tif")
    ONNXGeoModel._save_geotiff(data[0], out, metadata)
    np.testing.assert_array_equal(_read(out)[0], data[0])


def test_geotiff_layout_is_kept(tmp_path):
    data = np.zeros((1, 128, 128), dtype="uint8")
    path, out = str(tmp_path / "source.tif"), str(tmp_path / "prediction.tif")
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        height=128,
        width=128,
        count=1,
        dtype="uint8",
        tiled=True,
        blockxsize=64,
        blockysize=32,
    ) as dst:
        dst.write(data)
    predict_geotiff(
        torch.nn.Identity(),
        path,
        out,
        tile_size=64,
        overlap=16,
        device="cpu",
        verbose=False,
    )
    with rasterio.open(out) as src:
        assert src.block_shapes == [(32, 64)]
