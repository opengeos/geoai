"""Regression tests for issue #1039 Batch 2 ML & vision fixes."""

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import geopandas as gpd
import numpy as np
import pytest
import rasterio
import torch
from rasterio.transform import from_bounds
from shapely.geometry import Point, box


class TestONNXFixes:
    def test_prepare_input_applies_metadata_mean_and_std(self):
        from geoai.onnx import ONNXGeoModel

        model = ONNXGeoModel.__new__(ONNXGeoModel)
        model.metadata = {
            "image_mean": [0.5, 0.5, 0.5],
            "image_std": [0.25, 0.25, 0.25],
            "do_normalize": True,
        }
        model._model_height = 8
        model._model_width = 8

        img = np.full((3, 8, 8), 255, dtype=np.uint8)
        tensor = model._prepare_input(img)
        # (1.0 - 0.5) / 0.25 == 2.0
        np.testing.assert_allclose(tensor, 2.0, atol=1e-5)

    def test_object_detection_decoding_and_tiled_aggregation(self):
        from geoai.onnx import ONNXGeoModel

        model = ONNXGeoModel.__new__(ONNXGeoModel)
        model.task = "object-detection"
        model.metadata = {"num_labels": 2}
        model.tile_size = 16
        model.overlap = 2
        model._model_height = 16
        model._model_width = 16

        # Logits: class 0=0.0, class 1=5.0, no-object=-5.0 -> softmax class 1 ~ 0.993
        logits = np.array([[[0.0, 5.0, -5.0]]], dtype=np.float32)
        pred_boxes = np.array([[[0.5, 0.5, 0.5, 0.5]]], dtype=np.float32)

        res = model._process_outputs([logits, pred_boxes], (16, 16), box_threshold=0.5)
        assert len(res["boxes"]) == 1
        assert int(res["labels"][0]) == 1
        assert float(res["scores"][0]) > 0.95
        # cxcywh=(0.5,0.5,0.5,0.5) on 16x16 -> xyxy=(4, 4, 12, 12)
        np.testing.assert_allclose(res["boxes"][0], [4.0, 4.0, 12.0, 12.0], atol=1e-4)

        # Tiled detection should offset boxes into global coordinates and return boxes/scores/labels
        model.input_name = "pixel_values"
        model.output_names = ["logits", "pred_boxes"]
        model.session = MagicMock()
        model.session.run.return_value = [logits, pred_boxes]

        big_img = np.zeros((3, 32, 32), dtype=np.uint8)
        tiled_res = model._predict_tiled(big_img, None, box_threshold=0.5)
        assert "boxes" in tiled_res
        assert len(tiled_res["boxes"]) >= 1
        assert tiled_res["boxes"][:, 2].max() > 16.0

    def test_mask_to_vector_preserves_multiclass_ids(self):
        from geoai.onnx import ONNXGeoModel

        mask = np.zeros((16, 16), dtype=np.uint8)
        mask[1:6, 1:6] = 2
        mask[9:14, 9:14] = 5
        meta = {
            "crs": "EPSG:3857",
            "transform": from_bounds(0, 0, 16, 16, 16, 16),
        }
        gdf = ONNXGeoModel.mask_to_vector(
            mask, meta, min_object_area=1, simplify_tolerance=0.0
        )
        assert gdf is not None
        assert set(gdf["class"].tolist()) == {2, 5}


class TestInferenceAndLandcoverFixes:
    def test_default_preprocess_handles_nan_before_max_scale(self):
        from geoai.inference import _default_preprocess

        tile = np.full((3, 8, 8), 255.0, dtype=np.float32)
        tile[0, 0, 0] = np.nan
        out = _default_preprocess(tile)
        assert not np.isnan(out).any()
        assert float(out.max()) == pytest.approx(1.0, abs=1e-5)

    def test_landcover_ce_loss_all_ignored_batch_is_zero_not_nan(self):
        from geoai.landcover_train import LandcoverCrossEntropyLoss

        loss_fn = LandcoverCrossEntropyLoss(ignore_index=255)
        logits = torch.randn(2, 4, 8, 8, requires_grad=True)
        targets = torch.full((2, 8, 8), 255, dtype=torch.long)
        loss = loss_fn(logits, targets)
        assert torch.isfinite(loss)
        assert float(loss) == 0.0
        loss.backward()
        assert logits.grad is not None


class TestVisionAndFoundationModelFixes:
    def test_dinov3_preprocess_single_band_does_not_crash(self):
        from geoai.dinov3 import DINOv3GeoProcessor

        proc = DINOv3GeoProcessor.__new__(DINOv3GeoProcessor)
        proc.patch_size = 16
        data = np.linspace(0, 100, 32 * 32, dtype=np.float32).reshape(1, 32, 32)
        img = proc.preprocess_image_for_dinov3(data, target_size=32)
        assert img.size == (32, 32)

    def test_prithvi_preserves_custom_checkpoint_path_when_config_missing(
        self, tmp_path
    ):
        from geoai.prithvi import PrithviProcessor

        cfg_path = tmp_path / "config.json"
        cfg_path.write_text(
            json.dumps(
                {
                    "pretrained_cfg": {
                        "bands": ["B02"],
                        "mean": [0.0],
                        "std": [1.0],
                        "img_size": 224,
                        "patch_size": [1, 16, 16],
                        "mask_ratio": 0.5,
                    }
                }
            ),
            encoding="utf-8",
        )
        custom_ckpt = str(tmp_path / "my_custom.pt")
        with (
            patch.object(
                PrithviProcessor,
                "download_model",
                return_value=(str(cfg_path), str(tmp_path / "downloaded.pt")),
            ),
            patch.object(PrithviProcessor, "_load_model", return_value=MagicMock()),
        ):
            proc = PrithviProcessor(
                checkpoint_path=custom_ckpt, device=torch.device("cpu")
            )
            assert proc.checkpoint_path == custom_ckpt
            assert proc.config_path == str(cfg_path)

    def test_hf_get_model_input_channels_reads_config_without_downloading_weights(self):
        from geoai import hf

        fake_cfg = SimpleNamespace(num_channels=6)
        with (
            patch.object(hf.AutoConfig, "from_pretrained", return_value=fake_cfg),
            patch.object(
                hf.AutoModelForMaskedImageModeling,
                "from_pretrained",
                side_effect=AssertionError("Should not download model weights"),
            ),
        ):
            assert hf.get_model_input_channels("fake/model") == 6

    def test_tessera_sample_points_floor_tile_lookup(self):
        import sys
        import types
        from geoai import tessera

        # Tile covering lon [0.0, 0.1], lat [0.0, 0.1] has center (0.05, 0.05)
        emb = np.full((10, 10, 128), 7.0, dtype=np.float32)
        transform = from_bounds(0.0, 0.0, 0.1, 0.1, 10, 10)
        fake_tiles = [(2024, 0.05, 0.05, emb, "EPSG:4326", transform)]

        class _FakeGeoTessera:
            def __init__(self, **kwargs):
                self.registry = SimpleNamespace(
                    load_blocks_for_region=lambda bounds, year: [(0.05, 0.05)]
                )

            def fetch_embeddings(self, tiles_to_fetch):
                return fake_tiles

        fake_mod = types.ModuleType("geotessera")
        fake_mod.GeoTessera = _FakeGeoTessera

        # Point at lon=0.07, lat=0.08 previously rounded to tile center 0.15 -> NaN!
        pts = gpd.GeoDataFrame(geometry=[Point(0.07, 0.08)], crs="EPSG:4326")
        with (
            patch.object(tessera, "_check_geotessera"),
            patch.dict(sys.modules, {"geotessera": fake_mod}),
        ):
            out = tessera.tessera_sample_points(pts, year=2024)

        assert float(out["tessera_0"].iloc[0]) == pytest.approx(7.0, abs=1e-5)

    def test_rfdetr_batch_reprojects_mixed_crs_gdfs(self, tmp_path):
        from geoai import rfdetr

        img1 = tmp_path / "a.tif"
        img2 = tmp_path / "b.tif"
        img1.write_bytes(b"1")
        img2.write_bytes(b"2")

        gdf1 = gpd.GeoDataFrame(
            {"class_id": [1], "class_name": ["car"], "confidence": [0.9]},
            geometry=[box(0, 0, 10, 10)],
            crs="EPSG:3857",
        )
        gdf2 = gpd.GeoDataFrame(
            {"class_id": [1], "class_name": ["car"], "confidence": [0.8]},
            geometry=[box(0.0, 0.0, 0.001, 0.001)],
            crs="EPSG:4326",
        )
        with (
            patch.object(rfdetr, "check_rfdetr_available"),
            patch.object(rfdetr, "_create_rfdetr_model", return_value=MagicMock()),
            patch.object(rfdetr, "rfdetr_detect", side_effect=[gdf1, gdf2]),
        ):
            combined = rfdetr.rfdetr_detect_batch([str(img1), str(img2)])

        assert len(combined) == 2
        assert combined.crs == gdf1.crs
        # Second geometry must have been reprojected from degrees (~0.001) to meters (~111m)
        assert combined.geometry.iloc[1].bounds[2] > 50.0


def test_sam_save_prediction_handles_hf_list_and_4d_masks(tmp_path):
    from unittest.mock import patch
    import torch
    from geoai.sam import SamGeo

    sam = SamGeo.__new__(SamGeo)
    sam.source = str(tmp_path / "src.tif")
    # HF post_process_masks returns list of (num_prompts, num_candidates, H, W)
    m = torch.zeros((1, 3, 6, 6), dtype=torch.bool)
    m[0, 1, 1:4, 1:4] = True
    sam.masks = [m]
    sam.scores = torch.tensor([[[0.2, 0.95, 0.5]]])

    captured = {}

    def _fake_array_to_image(array, output, source, dtype=None, **kwargs):
        captured["array"] = array
        captured["output"] = output

    with patch("geoai.sam.array_to_image", side_effect=_fake_array_to_image):
        sam.save_prediction(str(tmp_path / "out.tif"), mask_multiplier=255)

    assert captured["array"].shape == (6, 6)
    assert int(captured["array"][2, 2]) == 255
    assert int(captured["array"][0, 0]) == 0
