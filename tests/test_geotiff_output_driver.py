"""GeoTIFF outputs must not inherit the driver of a VRT or other non-GeoTIFF input."""

import os
import subprocess
import sys
from types import SimpleNamespace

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


def test_clip_vrt_to_other_extension(tmp_path):
    """A VRT cannot be written, so its clip is a GeoTIFF under any name."""
    data = np.arange(64 * 64, dtype="uint16").reshape(1, 64, 64)
    tif, vrt = str(tmp_path / "source.tif"), str(tmp_path / "source.vrt")
    with rasterio.open(
        tif, "w", driver="GTiff", height=64, width=64, count=1, dtype="uint16"
    ) as dst:
        dst.write(data)
    rasterio.shutil.copy(tif, vrt, driver="VRT")
    out = str(tmp_path / "clip")
    clip_raster_by_bbox(vrt, out, (0, 0, 32, 32), bbox_type="pixel")
    np.testing.assert_array_equal(_read(out), data[:, :32, :32])


@pytest.mark.parametrize("driver", ["JPEG", "VRT"])
def test_jpeg_encoding_is_not_inherited(driver, tmp_path):
    """Outputs of a JPEG source, or a VRT over JPEG tiles, must be lossless."""
    from geoai.onnx import ONNXGeoModel

    data = np.random.default_rng(0).integers(1, 255, (3, 128, 128), dtype="uint8")
    tif, path = str(tmp_path / "source.tif"), str(tmp_path / f"source.{driver.lower()}")
    with rasterio.open(
        tif,
        "w",
        driver="GTiff",
        height=128,
        width=128,
        count=3,
        dtype="uint8",
        compress="jpeg",
        photometric="ycbcr",
        crs="EPSG:32611",
        transform=from_origin(500000, 4000000, 10, 10),
    ) as dst:
        dst.write(data)
    rasterio.shutil.copy(tif, path, driver=driver)
    with rasterio.open(path) as src:
        assert src.profile["compress"] == "jpeg"
        metadata = {"profile": src.profile.copy()}
        pixels = src.read()

    export_geotiff_tiles(
        path, str(tmp_path / "tiles"), tile_size=32, stride=32, quiet=True
    )
    first = str(tmp_path / "tiles" / "images" / "tile_000000.tif")
    np.testing.assert_array_equal(_read(first), pixels[:, :32, :32])

    mask = (pixels[0] > 120).astype("uint8")
    out = str(tmp_path / "mask.tif")
    ONNXGeoModel._save_geotiff(mask, out, metadata)
    np.testing.assert_array_equal(_read(out)[0], mask)


def _profile(path):
    with rasterio.open(path) as src:
        return src.profile.copy()


def test_helper_is_shared_and_does_not_need_torch():
    from geoai import _raster_profile, _torch_io, onnx

    helper = _raster_profile._use_geotiff_driver
    assert _torch_io._use_geotiff_driver is helper
    assert onnx._use_geotiff_driver is helper
    code = "import sys, geoai._raster_profile; assert 'torch' not in sys.modules"
    subprocess.run([sys.executable, "-c", code], check=True)


@pytest.mark.parametrize(
    "module, name",
    [
        ("geoai.auto", "AutoGeoImageProcessor"),
        ("geoai.auto", "AutoGeoModel"),
        ("geoai.dinov3", "DINOv3GeoProcessor"),
    ],
)
def test_save_geotiff_methods(module, name, source, tmp_path):
    cls = getattr(pytest.importorskip(module), name)
    path, data = source
    out = str(tmp_path / "saved.tif")
    values = data[0].astype("float32") + 0.5
    cls.__new__(cls).save_geotiff(values, out, {"profile": _profile(path)})
    np.testing.assert_array_equal(_read(out)[0], values)


def test_moondream_detection_mask(source, tmp_path):
    moondream = pytest.importorskip("geoai.moondream")
    model = moondream.MoondreamGeo.__new__(moondream.MoondreamGeo)
    box = {"x_min": 0.25, "y_min": 0.25, "x_max": 0.5, "y_max": 0.5}
    model.detect = lambda *args, **kwargs: {"objects": [box]}
    out = str(tmp_path / "mask.tif")
    mask, _ = model.create_detection_mask(source[0], "building", out)
    assert mask.any()
    np.testing.assert_array_equal(_read(out)[0], mask)


def test_prithvi_save_results(source, tmp_path):
    prithvi = pytest.importorskip("geoai.prithvi")
    processor = prithvi.PrithviProcessor.__new__(prithvi.PrithviProcessor)
    processor.mean, processor.std = [0.0] * 3, [1.0] * 3
    path, data = source
    _, meta, _ = processor.read_geotiff(path)
    image = torch.from_numpy(data.astype("float32"))[:, None]
    processor.save_results(image, torch.ones_like(image), [meta], str(tmp_path))
    np.testing.assert_array_equal(_read(tmp_path / "reconstructed_t0.tif"), data)
    assert (_read(tmp_path / "mask_t0.tif") == 1).all()


def test_landcover_save_raster(source, tmp_path):
    from geoai.landcover_utils import _load_raster, _save_raster

    path, data = source
    out = str(tmp_path / "normalized.tif")
    _save_raster(out, *_load_raster(path))
    np.testing.assert_array_equal(_read(out), data)


def test_sr_save_geotiff(source, tmp_path):
    pytest.importorskip("omegaconf")
    from geoai.tools.sr import load_image_tensor, save_geotiff

    path, data = source
    _, profile = load_image_tensor(path, "cpu", [1, 2, 3])
    out = str(tmp_path / "sr.tif")
    save_geotiff(data.repeat(2, axis=1).repeat(2, axis=2), profile, out, scale=2)
    np.testing.assert_array_equal(_read(out)[:, ::2, ::2], data)


def test_regression_tiles_and_inference(source, tmp_path):
    from geoai.timm_regress import create_regression_tiles, predict_raster

    path, data = source
    images, targets = create_regression_tiles(
        path, path, str(tmp_path / "tiles"), tile_size=32
    )
    np.testing.assert_array_equal(_read(images[0]), data[:, :32, :32])
    np.testing.assert_array_equal(_read(targets[0])[0], data[0, :32, :32])

    class Constant(torch.nn.Module):
        def forward(self, x):
            return torch.full((x.shape[0], *x.shape[2:]), 2.0)

    out = str(tmp_path / "regression.tif")
    predict_raster(Constant(), path, out, tile_size=64, overlap=16, device="cpu")
    np.testing.assert_allclose(_read(out), 2.0, rtol=1e-6)


def test_classify_image(source, tmp_path):
    from geoai.classify import classify_image

    path, data = source

    class Threshold(torch.nn.Module):
        def predict(self, x):
            return torch.stack([torch.full_like(x[:, 0], 1500 / 255), x[:, 0]], dim=1)

    out = str(tmp_path / "classified.tif")
    classify_image(
        path,
        output_path=out,
        chip_size=128,
        overlap=0,
        task=SimpleNamespace(model=Threshold()),
        device=torch.device("cpu"),
    )
    np.testing.assert_array_equal(_read(out)[0], data[0] > 1500)


@pytest.mark.parametrize(
    "extension, driver, expected",
    [(".vrt", "VRT", ".tif"), (".png", "PNG", ".png")],
)
def test_classify_images_directory(mask, extension, driver, expected, tmp_path):
    """Outputs named after the input format are in that format if it is usable."""
    from geoai.classify import classify_images

    class IsTwo(torch.nn.Module):
        def predict(self, x):
            two = (x[:, 0] * 255).round() == 2
            return torch.stack([~two, two], dim=1).float()

    tif, data = mask
    folder = tmp_path / "scenes"
    folder.mkdir()
    rasterio.shutil.copy(tif, str(folder / f"scene{extension}"), driver=driver)
    outputs = classify_images(
        str(folder),
        file_extension=extension,
        task=SimpleNamespace(model=IsTwo()),
        device=torch.device("cpu"),
        chip_size=64,
        overlap=0,
    )
    assert [os.path.basename(p) for p in outputs] == [f"scene_classified{expected}"]
    with rasterio.open(outputs[0]) as src:
        assert src.driver == ("PNG" if expected == ".png" else "GTiff")
        np.testing.assert_array_equal(src.read(1), data == 2)


def test_hf_writers(source, tmp_path, monkeypatch):
    hf = pytest.importorskip("geoai.hf")
    path, _ = source
    mask = np.zeros((128, 128), dtype="uint8")
    mask[10:40, 20:60] = 1

    segments = [{"label": "road", "score": 0.9, "mask": mask}]
    monkeypatch.setattr(hf, "pipeline", lambda **kwargs: lambda *a, **k: segments)
    out = str(tmp_path / "segments.tif")
    hf.image_segmentation(path, out)
    np.testing.assert_array_equal(_read(out)[0], mask)

    masks = {"masks": [mask], "scores": [0.9]}
    monkeypatch.setattr(hf, "pipeline", lambda **kwargs: lambda *a, **k: masks)
    out = str(tmp_path / "masks.tif")
    hf.mask_generation(path, out, str(tmp_path / "masks.csv"))
    np.testing.assert_array_equal(_read(out)[0], mask)


def test_timeseries_writers(source, tmp_path, monkeypatch):
    from geoai.tools import cloudmask, timeseries

    path, data = source
    paths, values = [path, path], data.astype("float32")
    out = str(tmp_path / "out.tif")

    timeseries.create_temporal_composite(paths, out)
    np.testing.assert_array_equal(_read(out), values)
    timeseries.calculate_spectral_index_timeseries(
        paths, out, "NDVI", red_band=1, nir_band=2
    )
    assert _read(out).shape == (2, 128, 128)
    timeseries.detect_change(path, path, out)
    assert (_read(out) == 0).all()
    timeseries.calculate_temporal_statistics(
        paths, out, statistics=["mean"], bands=[1, 2, 3]
    )
    np.testing.assert_array_equal(_read(out), values)

    clouds = np.zeros((128, 128), dtype="uint8")
    clouds[:64] = cloudmask.THICK_CLOUD
    monkeypatch.setattr(cloudmask, "check_omnicloudmask_available", lambda: None)
    monkeypatch.setattr(cloudmask, "predict_cloud_mask", lambda *a, **k: clouds)
    masks = tmp_path / "masks"
    timeseries.create_cloud_free_composite(paths, out, cloud_mask_dir=str(masks))
    np.testing.assert_array_equal(_read(out)[:, 64:], values[:, 64:])
    names = ["0000_source_clearmask.tif", "0001_source_clearmask.tif"]
    assert sorted(p.name for p in masks.glob("*.tif")) == names
    np.testing.assert_array_equal(_read(masks / names[0])[0], clouds == 0)


@pytest.fixture
def mask(tmp_path):
    """A GeoTIFF class mask that every mask writer returns unchanged."""
    data = np.ones((64, 64), dtype="uint8")
    data[:, 20:40], data[:, 40:] = 2, 3
    path = str(tmp_path / "source.tif")
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        height=64,
        width=64,
        count=1,
        dtype="uint8",
        crs="EPSG:32611",
        transform=from_origin(500000, 4000000, 10, 10),
    ) as dst:
        dst.write(data, 1)
    return path, data


@pytest.fixture(params=["instance", "multiclean", "cloudmask"])
def clean_mask(request, monkeypatch):
    """A function that writes the mask of an input raster to an output path."""
    from geoai.tools import cloudmask, multiclean
    from geoai.utils.raster import clean_instance_mask

    if request.param == "instance":
        return lambda src, dst: clean_instance_mask(src, dst, smooth=False)
    if request.param == "multiclean":
        monkeypatch.setattr(multiclean, "check_multiclean_available", lambda: None)
        monkeypatch.setattr(
            multiclean, "clean_segmentation_mask", lambda mask, **kwargs: mask
        )
        return multiclean.clean_raster
    monkeypatch.setattr(cloudmask, "check_omnicloudmask_available", lambda: None)
    monkeypatch.setattr(
        cloudmask, "predict_cloud_mask", lambda image, **kwargs: image[0]
    )
    return lambda src, dst: cloudmask.predict_cloud_mask_from_raster(
        src, dst, red_band=1, green_band=1, nir_band=1
    )


@pytest.mark.parametrize(
    "source_driver, output_name, output_driver",
    [
        ("VRT", "out.tif", "GTiff"),
        ("PNG", "out.tif", "GTiff"),
        ("PNG", "out.TIFF", "GTiff"),
        ("VRT", "out.png", "GTiff"),
        ("PNG", "out.png", "PNG"),
    ],
)
def test_mask_writers(
    clean_mask, mask, source_driver, output_name, output_driver, tmp_path
):
    """A writable source format is kept only if the output is not named as a TIFF."""
    tif, data = mask
    path = str(tmp_path / f"source.{source_driver.lower()}")
    rasterio.shutil.copy(tif, path, driver=source_driver)
    out = str(tmp_path / output_name)
    clean_mask(path, out)
    with rasterio.open(out) as src:
        assert src.driver == output_driver
        np.testing.assert_array_equal(src.read(1), data)


@pytest.mark.parametrize(
    "extension, driver, expected",
    [("vrt", "VRT", "source_cleaned.tif"), ("png", "PNG", "source_cleaned.png")],
)
def test_clean_instance_mask_default_name(mask, extension, driver, expected, tmp_path):
    from geoai.utils.raster import clean_instance_mask

    tif, data = mask
    path = str(tmp_path / f"source.{extension}")
    rasterio.shutil.copy(tif, path, driver=driver)
    out = clean_instance_mask(path, smooth=False)
    assert os.path.basename(out) == expected
    with rasterio.open(out) as src:
        np.testing.assert_array_equal(src.read(1), data)


@pytest.mark.parametrize("tool", ["multiclean", "cloudmask"])
def test_batch_output_names(tool, mask, tmp_path, monkeypatch):
    """Batch names must not collide when an extension changes to .tif."""
    from geoai.tools import cloudmask, multiclean

    tif, data = mask
    vrt, png = str(tmp_path / "source.vrt"), str(tmp_path / "other.png")
    alone = str(tmp_path / "alone.vrt")
    rasterio.shutil.copy(tif, vrt, driver="VRT")
    rasterio.shutil.copy(tif, alone, driver="VRT")
    rasterio.shutil.copy(tif, png, driver="PNG")
    paths, out_dir = [vrt, tif, png, alone], str(tmp_path / "batch")
    if tool == "multiclean":
        monkeypatch.setattr(multiclean, "check_multiclean_available", lambda: None)
        monkeypatch.setattr(
            multiclean, "clean_segmentation_mask", lambda mask, **kwargs: mask
        )
        outputs = multiclean.clean_raster_batch(paths, out_dir, suffix="_x")
    else:
        monkeypatch.setattr(cloudmask, "check_omnicloudmask_available", lambda: None)
        monkeypatch.setattr(
            cloudmask, "predict_cloud_mask", lambda image, **kwargs: image[0]
        )
        outputs = cloudmask.predict_cloud_mask_batch(
            paths, out_dir, green_band=1, nir_band=1, suffix="_x"
        )
    names = [os.path.basename(path) for path in outputs]
    assert names == ["source_x_vrt.tif", "source_x.tif", "other_x.png", "alone_x.tif"]
    for path in outputs:
        with rasterio.open(path) as src:
            np.testing.assert_array_equal(src.read(1), data)


@pytest.mark.parametrize(
    "inputs, expected",
    [
        (["a.jp2", "a.tif", "a_jp2.tif"], ["a_jp2_2.tif", "a.tif", "a_jp2.tif"]),
        (["x/a.vrt", "y/a.vrt", "A.jpg"], ["a.tif", "a_vrt.tif", "A_jpg.tif"]),
        (["a.tif", "b.png"], ["a.tif", "b.png"]),
    ],
)
def test_mask_filenames_are_unique(inputs, expected):
    from geoai._raster_profile import _mask_filenames

    assert _mask_filenames(inputs, "") == expected
