"""Inherited nodata must not hide pixels predicted as that value (issue #1205)."""

import os
import subprocess
import sys

import numpy as np
import pytest
import rasterio
import torch
from rasterio.transform import from_origin

from geoai._raster_profile import _clear_predicted_nodata, _contains_nodata

CPU = torch.device("cpu")
NAN = float("nan")


def _write(path, data, nodata=None):
    """Write a (bands, height, width) array as a GeoTIFF and return its path."""
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        count=data.shape[0],
        height=data.shape[1],
        width=data.shape[2],
        dtype=data.dtype,
        crs="EPSG:32611",
        transform=from_origin(500000, 4000000, 10, 10),
        nodata=nodata,
    ) as dst:
        dst.write(data)
    return str(path)


def _image(path, nodata, value=100, size=32):
    """Write a float image whose left half is ``value`` and right half 200."""
    data = np.full((3, size, size), value, dtype="float32")
    data[:, :, size // 2 :] = 200
    return _write(path, data, nodata)


class Threshold(torch.nn.Module):
    """Predict ``low`` where the first band is small and ``high`` elsewhere."""

    patch_size = 16

    def __init__(self, low, high):
        super().__init__()
        self.low, self.high = low, high

    def forward(self, x):
        right = x[:, 0] > x[:, 0].amin(dim=(1, 2), keepdim=True)
        classes = torch.where(right, self.high, self.low)
        one_hot = torch.nn.functional.one_hot(classes, 3)
        return one_hot.permute(0, 3, 1, 2).float() * 10


class Detector(torch.nn.Module):
    """Detect one object of class 2 that covers the first ``rows`` rows."""

    def __init__(self, rows):
        super().__init__()
        self.rows = rows

    def forward(self, images):
        _, h, w = images[0].shape
        mask = torch.zeros((1, 1, h, w))
        mask[:, :, : self.rows] = 1
        return [
            {
                "scores": torch.tensor([0.9]),
                "boxes": torch.tensor([[0.0, 0.0, float(w), float(self.rows)]]),
                "labels": torch.tensor([2]),
                "masks": mask,
            }
            for _ in images
        ]


def _semantic(src, out, low, high, monkeypatch, tmp_path):
    from geoai.train import semantic_inference_on_geotiff

    semantic_inference_on_geotiff(
        Threshold(low, high),
        src,
        out,
        window_size=32,
        overlap=0,
        num_classes=3,
        device=CPU,
        probability_path=str(tmp_path / "prob.tif"),
        quiet=True,
    )


def _timm(src, out, low, high, monkeypatch, tmp_path):
    from geoai import timm_segment

    class Stub(Threshold):
        def load_state_dict(self, *args, **kwargs):
            return None

    weights = str(tmp_path / "model.pth")
    torch.save({}, weights)
    monkeypatch.setattr(
        timm_segment.smp, "create_model", lambda *a, **k: Stub(low, high)
    )
    timm_segment.timm_semantic_segmentation(
        src,
        out,
        weights,
        num_classes=3,
        window_size=32,
        overlap=0,
        device="cpu",
        quiet=True,
        probability_path=str(tmp_path / "prob.tif"),
    )


def _dinov3(src, out, low, high, monkeypatch, tmp_path):
    from geoai import dinov3_finetune

    monkeypatch.setattr(
        dinov3_finetune.DINOv3Segmenter,
        "load_from_checkpoint",
        lambda *args, **kwargs: Threshold(low, high),
        raising=False,
    )
    dinov3_finetune.dinov3_segment_geotiff(
        src,
        out,
        "model.ckpt",
        num_classes=3,
        window_size=16,
        overlap=0,
        batch_size=3,
        device="cpu",
        quiet=True,
    )


SEMANTIC = [_semantic, _timm]


@pytest.mark.parametrize("run", SEMANTIC)
@pytest.mark.parametrize(
    "low, high, nodata, expected",
    [
        (0, 1, 0, None),  # class 0 is predicted
        (0, 1, 1, None),  # a class other than 0
        (1, 2, 0, 0),  # no pixel is predicted as 0
        (0, 1, 255, 255),
        (0, 1, NAN, None),  # not representable in uint8
        (0, 1, None, None),
    ],
)
def test_semantic_writers(
    run, low, high, nodata, expected, monkeypatch, tmp_path
):
    src = _image(tmp_path / "in.tif", nodata)
    out = str(tmp_path / "out.tif")
    run(src, out, low, high, monkeypatch, tmp_path)
    with rasterio.open(out) as ds:
        assert ds.nodata == expected
        masked = ds.read(1, masked=True)
    classes = np.full((32, 32), low)
    classes[:, 16:] = high
    np.testing.assert_array_equal(masked.data, classes)
    assert masked.count() == classes.size
    # Continuous outputs keep the tag they had before
    if nodata is not None and not np.isnan(nodata):
        with rasterio.open(tmp_path / "prob.tif") as ds:
            assert ds.nodata == nodata


# Windows of 16 pixels are uniform, so the stub always predicts ``low`` for them
@pytest.mark.parametrize(
    "low, nodata, expected",
    [(0, 0, None), (2, 2, None), (1, 0, 0), (0, NAN, None), (0, None, None)],
)
def test_dinov3_blockwise_writer(low, nodata, expected, monkeypatch, tmp_path):
    src = _image(tmp_path / "in.tif", nodata)
    out = str(tmp_path / "out.tif")
    _dinov3(src, out, low, 1, monkeypatch, tmp_path)
    with rasterio.open(out) as ds:
        assert ds.nodata == expected
        masked = ds.read(1, masked=True)
    assert (masked.data == low).all()
    assert masked.count() == masked.size


@pytest.mark.parametrize("class_zero_window", [0, 1, 2, 3])
def test_dinov3_collision_in_any_window(class_zero_window, monkeypatch, tmp_path):
    """A collision in one window is found in a full batch and in the last one."""
    from geoai import dinov3_finetune

    data = np.full((3, 32, 32), 200, dtype="uint8")
    row, col = divmod(class_zero_window, 2)
    data[:, row * 16 : row * 16 + 16, col * 16 : col * 16 + 16] = 50
    src = _write(tmp_path / "in.tif", data, nodata=0)

    class Dark(torch.nn.Module):
        patch_size = 16

        def forward(self, x):
            bright = (x[:, 0] > 0.5).float()
            return torch.stack([1 - bright, bright], dim=1)

    monkeypatch.setattr(
        dinov3_finetune.DINOv3Segmenter,
        "load_from_checkpoint",
        lambda *args, **kwargs: Dark(),
        raising=False,
    )
    out = str(tmp_path / "out.tif")
    dinov3_finetune.dinov3_segment_geotiff(
        src,
        out,
        "model.ckpt",
        window_size=16,
        overlap=0,
        batch_size=3,
        device="cpu",
        quiet=True,
    )
    with rasterio.open(out) as ds:
        assert ds.nodata is None
        np.testing.assert_array_equal(ds.read(1), (data[0] == 200).astype("uint8"))
        assert ds.read(1, masked=True).count() == 32 * 32


@pytest.mark.parametrize(
    "rows, nodata, expected",
    [(16, 0, None), (32, 0, 0), (16, 1, None), (16, 7, 7), (16, NAN, None)],
)
def test_binary_mask_writer(rows, nodata, expected, tmp_path):
    from geoai.train import inference_on_geotiff

    src = _image(tmp_path / "in.tif", nodata)
    out = str(tmp_path / "out.tif")
    inference_on_geotiff(
        Detector(rows), src, out, window_size=32, overlap=8, device=CPU
    )
    with rasterio.open(out) as ds:
        assert ds.nodata == expected
        masked = ds.read(1, masked=True)
    # The blend weight of the outermost pixels is 0, so they are never predicted
    assert masked[1:-1, 1:-1].count() == 30 * 30
    assert (masked.data[1 : rows - 1, 1:-1] == 1).all()


@pytest.mark.parametrize(
    "rows, nodata, instance, label",
    [
        (16, 0, None, None),
        (32, 0, 0, 0),
        (16, 1, None, 1),  # instance ID 1, class 2
        (16, 2, 2, None),
        (16, NAN, None, None),
    ],
)
def test_instance_writers_are_checked_separately(
    rows, nodata, instance, label, tmp_path
):
    from geoai.train import instance_segmentation_inference_on_geotiff

    src = _image(tmp_path / "in.tif", nodata)
    paths, _, _ = instance_segmentation_inference_on_geotiff(
        Detector(rows),
        src,
        str(tmp_path / "out.tif"),
        window_size=32,
        overlap=8,
        device=CPU,
    )
    for key, expected in (("instance", instance), ("class_label", label)):
        with rasterio.open(paths[key]) as ds:
            assert ds.nodata == expected
            assert ds.read(1, masked=True).count() == 32 * 32
    # The score raster is continuous and keeps the tag
    with rasterio.open(paths["score"]) as ds:
        np.testing.assert_equal(ds.nodata, nodata)


@pytest.mark.parametrize(
    "rows, nodata, expected",
    # Class 2 is only in band 1 and instance ID 1 only in band 2
    [(16, 0, None), (32, 0, 0), (32, 2, None), (32, 1, None), (32, 9, 9)],
)
def test_multiclass_detection_checks_both_bands(rows, nodata, expected, tmp_path):
    from geoai.train import multiclass_detection_inference_on_geotiff

    src = _image(tmp_path / "in.tif", nodata)
    out = str(tmp_path / "out.tif")
    multiclass_detection_inference_on_geotiff(
        Detector(rows), src, out, window_size=32, overlap=8, device=CPU
    )
    with rasterio.open(out) as ds:
        assert ds.nodata == expected
        assert ds.read(masked=True).count() == 2 * 32 * 32


@pytest.mark.parametrize(
    "x_max, nodata, expected",
    [(0.5, 0, None), (1.0, 0, 0), (1.0, 255, None), (0.5, 9, 9), (0.5, NAN, None)],
)
def test_moondream_mask(x_max, nodata, expected, tmp_path):
    moondream = pytest.importorskip("geoai.moondream")
    model = moondream.MoondreamGeo.__new__(moondream.MoondreamGeo)
    box = {"x_min": 0.0, "y_min": 0.0, "x_max": x_max, "y_max": 1.0}
    model.detect = lambda *args, **kwargs: {"objects": [box]}
    src = _image(tmp_path / "in.tif", nodata)
    out = str(tmp_path / "out.tif")
    mask, _ = model.create_detection_mask(src, "building", out)
    with rasterio.open(out) as ds:
        assert ds.nodata == expected
        masked = ds.read(1, masked=True)
    np.testing.assert_array_equal(masked.data, mask)
    assert masked.count() == mask.size


@pytest.mark.parametrize(
    "background, class_nodata, nodata, expected",
    [
        (0, None, 0, None),
        (1, None, 0, 0),
        (0, 0, 0, 0),  # the labels themselves declare 0 as missing
        (0, 255, 0, None),
        (0, None, NAN, None),
        (0, None, None, None),
    ],
)
def test_flipnslide_labels_agree(
    background, class_nodata, nodata, expected, tmp_path
):
    from geoai.utils.training import export_flipnslide_tiles

    src = _image(tmp_path / "in.tif", nodata)
    # Only the first tile contains the background class
    labels = np.full((1, 32, 32), 2, dtype="uint8")
    labels[:, :4, :4] = background
    labels_path = _write(tmp_path / "labels.tif", labels, class_nodata)
    out = tmp_path / "tiles"
    export_flipnslide_tiles(src, str(out), labels_path, tile_size=16, quiet=True)
    names = sorted(os.listdir(out / "labels"))
    assert len(names) > 1
    for name in names:
        with rasterio.open(out / "labels" / name) as ds:
            assert ds.nodata == expected
        with rasterio.open(out / "images" / name) as ds:
            np.testing.assert_equal(ds.nodata, nodata)


def test_helper_handles_nan_and_none():
    ints, floats = np.array([0, 1], "uint8"), np.array([0.0, np.nan], "float32")
    assert not _contains_nodata(ints, None)
    assert not _contains_nodata(ints, np.nan)
    assert _contains_nodata(floats, np.nan)
    assert not _contains_nodata(np.zeros(2), np.nan)
    assert not _contains_nodata(ints, -9999)

    meta = {"nodata": 1.0}
    _clear_predicted_nodata(meta, np.zeros(2, "uint8"), ints)
    assert meta["nodata"] is None
    meta = {}
    _clear_predicted_nodata(meta, ints)
    assert meta == {}


def test_helper_module_does_not_import_torch():
    code = "import sys, geoai._raster_profile; assert 'torch' not in sys.modules"
    subprocess.run([sys.executable, "-c", code], check=True)
