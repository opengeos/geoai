#!/usr/bin/env python
"""Unit tests for Issue #1039 Batch 6: streaming inference, ONNX export, AMP/resume, normalization."""

import json
import os
import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin
import torch
import torch.nn as nn


def _write_geotiff(
    path,
    data,
    crs="EPSG:32617",
    origin=(500000.0, 4000000.0),
    pixel_size=1.0,
    nodata=None,
):
    """Write a CHW or HW numpy array as a GeoTIFF."""
    arr = np.asarray(data)
    if arr.ndim == 2:
        arr = arr[np.newaxis, ...]
    bands, height, width = arr.shape
    profile = {
        "driver": "GTiff",
        "height": height,
        "width": width,
        "count": bands,
        "dtype": arr.dtype,
        "crs": crs,
        "transform": from_origin(origin[0], origin[1], pixel_size, pixel_size),
    }
    if nodata is not None:
        profile["nodata"] = nodata
    with rasterio.open(path, "w", **profile) as dst:
        dst.write(arr)
    return str(path)


class _LinearConvModel(nn.Module):
    """Deterministic lightweight conv model for streaming and ONNX tests."""

    def __init__(self, in_channels=3, out_channels=2):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1)
        with torch.no_grad():
            nn.init.constant_(self.conv.weight, 0.05)
            for c in range(out_channels):
                self.conv.bias[c] = float(c) * 0.25

    def forward(self, x):
        return self.conv(x)


class _AsymmetricRegressionModel(nn.Module):
    """Orientation-sensitive model whose TTA views differ, giving non-zero variance."""

    def __init__(self, in_channels=3):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, 1, kernel_size=3, padding=1, bias=False)
        with torch.no_grad():
            w = torch.zeros_like(self.conv.weight)
            w[:, :, 0, 0] = 2.0
            w[:, :, 2, 2] = -1.0
            self.conv.weight.copy_(w)

    def forward(self, x):
        return self.conv(x)


# ===========================================================================
# 1. Row-Strip Streaming Out-of-Core Tiled Inference Engine
# ===========================================================================


class TestStreamingTiledInference:
    """Tests for TiledRasterPredictor, stream_predict_geotiff, and rank_uncertain_tiles."""

    def test_lazy_exports_from_geoai(self):
        import geoai

        assert hasattr(geoai, "TiledRasterPredictor")
        assert hasattr(geoai, "stream_predict_geotiff")
        assert hasattr(geoai, "rank_uncertain_tiles")
        assert hasattr(geoai, "export_pytorch_to_onnx")
        assert hasattr(geoai, "compute_raster_normalization_stats")
        assert hasattr(geoai, "save_normalization_stats")
        assert hasattr(geoai, "load_normalization_stats")
        assert hasattr(geoai, "apply_normalization")

    def test_overlap_blending_matches_predict_geotiff_reference(self, tmp_path: Path):
        from geoai.inference import predict_geotiff, stream_predict_geotiff

        rng = np.random.default_rng(42)
        img = rng.integers(0, 255, size=(3, 80, 96), dtype=np.uint8)
        in_tif = _write_geotiff(tmp_path / "input.tif", img)
        ref_tif = str(tmp_path / "ref.tif")
        stream_tif = str(tmp_path / "stream.tif")

        model = _LinearConvModel(in_channels=3, out_channels=2)
        predict_geotiff(
            model=model,
            input_raster=in_tif,
            output_raster=ref_tif,
            tile_size=32,
            overlap=8,
            batch_size=2,
            num_classes=2,
            blend_mode="cosine",
            device="cpu",
            verbose=False,
        )
        stream_predict_geotiff(
            model=model,
            input_raster=in_tif,
            output_raster=stream_tif,
            tile_size=32,
            overlap=8,
            batch_size=2,
            num_classes=2,
            blend_mode="cosine",
            device="cpu",
            verbose=False,
        )

        with rasterio.open(ref_tif) as src_ref, rasterio.open(stream_tif) as src_s:
            assert src_s.profile.get("tiled") is True
            assert src_s.shape == src_ref.shape
            assert src_s.count == src_ref.count
            np.testing.assert_allclose(src_s.read(), src_ref.read(), atol=1e-5)

    def test_tta_4x_and_8x_probability_space_and_amp_cpu(self, tmp_path: Path):
        from geoai.inference import stream_predict_geotiff

        rng = np.random.default_rng(7)
        img = rng.integers(10, 240, size=(3, 48, 48), dtype=np.uint8)
        in_tif = _write_geotiff(tmp_path / "in.tif", img)
        out_4x = str(tmp_path / "out_4x.tif")
        out_8x = str(tmp_path / "out_8x.tif")

        model = _LinearConvModel(in_channels=3, out_channels=3)
        stream_predict_geotiff(
            model=model,
            input_raster=in_tif,
            output_raster=out_4x,
            tile_size=32,
            overlap=8,
            num_classes=3,
            task="multiclass",
            tta=4,
            use_amp=True,
            device="cpu",
            verbose=False,
        )
        stream_predict_geotiff(
            model=model,
            input_raster=in_tif,
            output_raster=out_8x,
            tile_size=32,
            overlap=8,
            num_classes=3,
            task="multiclass",
            tta=True,
            use_amp=True,
            device="cpu",
            verbose=False,
        )

        for path in (out_4x, out_8x):
            with rasterio.open(path) as src:
                probs = src.read()
                assert probs.shape == (3, 48, 48)
                assert np.all(probs >= 0.0) and np.all(probs <= 1.0)
                np.testing.assert_allclose(probs.sum(axis=0), 1.0, atol=1e-4)

    def test_nodata_masking_and_propagation(self, tmp_path: Path):
        from geoai.inference import stream_predict_geotiff

        img = np.full((3, 64, 64), 100.0, dtype=np.float32)
        # Make top-left 32x32 completely nodata, plus a nodata stripe
        img[:, :32, :32] = -9999.0
        img[:, 40:48, 40:48] = np.nan

        in_tif = _write_geotiff(tmp_path / "nd.tif", img, nodata=-9999.0)
        out_tif = str(tmp_path / "out.tif")
        unc_tif = str(tmp_path / "unc.tif")

        calls = {"count": 0}

        class CountingModel(nn.Module):
            def __init__(self):
                super().__init__()
                self.inner = _LinearConvModel(in_channels=3, out_channels=2)

            def forward(self, x):
                calls["count"] += x.shape[0]
                return self.inner(x)

        stream_predict_geotiff(
            model=CountingModel(),
            input_raster=in_tif,
            output_raster=out_tif,
            uncertainty_path=unc_tif,
            tile_size=32,
            overlap=0,
            batch_size=2,
            num_classes=2,
            output_nodata=-9999.0,
            uncertainty_nodata=-9999.0,
            device="cpu",
            verbose=False,
        )

        # 4 non-overlapping tiles, top-left is 100% nodata and skipped
        assert calls["count"] == 3

        with rasterio.open(out_tif) as src_o, rasterio.open(unc_tif) as src_u:
            out_arr = src_o.read()
            unc_arr = src_u.read(1)
            assert np.all(out_arr[:, :32, :32] == -9999.0)
            assert np.all(out_arr[:, 40:48, 40:48] == -9999.0)
            assert np.all(unc_arr[:32, :32] == -9999.0)
            assert np.all(unc_arr[40:48, 40:48] == -9999.0)
            # Valid bottom-right corner has finite predictions and entropy
            assert np.all(np.isfinite(out_arr[:, 50:, 50:]))
            assert np.all(out_arr[:, 50:, 50:] != -9999.0)
            assert np.all(unc_arr[50:, 50:] >= 0.0)

    def test_checkpoint_and_resume_matches_clean_run(self, tmp_path: Path):
        from geoai.inference import TiledRasterPredictor

        rng = np.random.default_rng(123)
        img = rng.integers(0, 255, size=(3, 72, 64), dtype=np.uint8)
        in_tif = _write_geotiff(tmp_path / "img.tif", img)
        clean_tif = str(tmp_path / "clean.tif")
        resumed_tif = str(tmp_path / "resumed.tif")
        ckpt_json = str(tmp_path / "ckpt.json")

        base_model = _LinearConvModel(in_channels=3, out_channels=2)
        TiledRasterPredictor(
            model=base_model,
            tile_size=32,
            overlap=8,
            batch_size=2,
            num_classes=2,
            device="cpu",
            verbose=False,
        ).predict(in_tif, clean_tif)

        # Simulate crash on the 2nd strip (strip 0 has 3 cols -> 2 batches of 2 and 1)
        class CrashOnceModel(nn.Module):
            def __init__(self, inner, fail_after_batches):
                super().__init__()
                self.inner = inner
                self.fail_after = fail_after_batches
                self.batches_seen = 0
                self.crashed = False

            def forward(self, x):
                self.batches_seen += 1
                if not self.crashed and self.batches_seen > self.fail_after:
                    self.crashed = True
                    raise RuntimeError("Simulated mid-run failure")
                return self.inner(x)

        # Strip 0 has 3 tiles -> 2 batches (size 2 + size 1). Fail on batch 3 (strip 1).
        flaky = CrashOnceModel(base_model, fail_after_batches=2)
        predictor = TiledRasterPredictor(
            model=flaky,
            tile_size=32,
            overlap=8,
            batch_size=2,
            num_classes=2,
            device="cpu",
            verbose=False,
        )

        with pytest.raises(RuntimeError, match="Simulated mid-run failure"):
            predictor.predict(
                in_tif, resumed_tif, checkpoint_path=ckpt_json, resume=True
            )

        assert os.path.isfile(ckpt_json)
        with open(ckpt_json, "r", encoding="utf-8") as fh:
            ckpt = json.load(fh)
        assert ckpt["completed_strips"] == [0]

        # Resume and verify strip 0 is not recomputed and final pixels match bit-for-bit
        batches_before_resume = flaky.batches_seen
        predictor.predict(in_tif, resumed_tif, checkpoint_path=ckpt_json, resume=True)
        batches_on_resume = flaky.batches_seen - batches_before_resume
        # Total strips = 3 -> 6 batches total; resume runs strips 1 and 2 -> 4 batches
        assert batches_on_resume == 4

        with rasterio.open(clean_tif) as sc, rasterio.open(resumed_tif) as sr:
            np.testing.assert_allclose(sr.read(), sc.read(), atol=1e-6)

        # A subsequent resume call with all strips completed should be a no-op
        batches_before_noop = flaky.batches_seen
        predictor.predict(in_tif, resumed_tif, checkpoint_path=ckpt_json, resume=True)
        assert flaky.batches_seen == batches_before_noop

    def test_uncertainty_shannon_binary_regression_and_ranking(self, tmp_path: Path):
        from geoai.inference import rank_uncertain_tiles, stream_predict_geotiff

        # 1. Multi-class Shannon entropy: left half uniform logits (max entropy),
        #    right half confident logits (near-zero entropy).
        img = np.zeros((3, 64, 64), dtype=np.float32)
        img[:, :, 32:] = 1.0
        in_tif = _write_geotiff(tmp_path / "cls.tif", img)

        class SplitConfidenceModel(nn.Module):
            def forward(self, x):
                b, _, h, w = x.shape
                # Where x[:,0] == 0 -> logits [0, 0, 0] (entropy = ln 3)
                # Where x[:,0] == 1 -> logits [20, 0, 0] (entropy ~ 0)
                out = torch.zeros((b, 3, h, w), dtype=torch.float32, device=x.device)
                out[:, 0] = x[:, 0] * 20.0
                return out

        unc_mc = str(tmp_path / "unc_mc.tif")
        stream_predict_geotiff(
            model=SplitConfidenceModel(),
            input_raster=in_tif,
            output_raster=str(tmp_path / "out_mc.tif"),
            uncertainty_path=unc_mc,
            tile_size=32,
            overlap=0,
            num_classes=3,
            task="multiclass",
            device="cpu",
            verbose=False,
        )
        with rasterio.open(unc_mc) as src:
            ent = src.read(1)
            np.testing.assert_allclose(ent[:, :32], np.log(3.0), atol=1e-4)
            assert float(np.max(ent[:, 32:])) < 1e-4

        # Rank tiles on unc_mc: left tiles must rank above right tiles
        geojson_path = str(tmp_path / "ranked.geojson")
        ranked = rank_uncertain_tiles(
            unc_mc, tile_size=32, top_k=4, metric="mean", output_path=geojson_path
        )
        assert len(ranked) == 4
        assert ranked[0]["rank"] == 1
        assert ranked[0]["score"] > ranked[2]["score"]
        assert ranked[0]["valid_fraction"] == pytest.approx(1.0)
        assert os.path.isfile(geojson_path)

        gdf = rank_uncertain_tiles(
            unc_mc, tile_size=32, top_k=2, metric="p90", as_geodataframe=True
        )
        assert len(gdf) == 2
        assert list(gdf["rank"]) == [1, 2]

        # 2. Binary entropy: logit 0 -> ln(2)
        class ZeroLogitBinary(nn.Module):
            def forward(self, x):
                return torch.zeros(
                    (x.shape[0], 1, x.shape[2], x.shape[3]), device=x.device
                )

        unc_bin = str(tmp_path / "unc_bin.tif")
        stream_predict_geotiff(
            model=ZeroLogitBinary(),
            input_raster=in_tif,
            output_raster=str(tmp_path / "out_bin.tif"),
            uncertainty_path=unc_bin,
            tile_size=32,
            overlap=0,
            num_classes=1,
            task="binary",
            device="cpu",
            verbose=False,
        )
        with rasterio.open(unc_bin) as src:
            np.testing.assert_allclose(src.read(1), np.log(2.0), atol=1e-4)

        # 3. Regression TTA variance
        rng = np.random.default_rng(9)
        reg_img = rng.uniform(0.0, 1.0, size=(3, 32, 32)).astype(np.float32)
        reg_in = _write_geotiff(tmp_path / "reg.tif", reg_img)
        unc_reg = str(tmp_path / "unc_reg.tif")
        stream_predict_geotiff(
            model=_AsymmetricRegressionModel(in_channels=3),
            input_raster=reg_in,
            output_raster=str(tmp_path / "out_reg.tif"),
            uncertainty_path=unc_reg,
            tile_size=32,
            overlap=0,
            num_classes=1,
            task="regression",
            tta=4,
            device="cpu",
            verbose=False,
        )
        with rasterio.open(unc_reg) as src:
            var_map = src.read(1)
            assert float(np.mean(var_map)) > 0.0


# ===========================================================================
# 2. Native PyTorch-to-ONNX Export & ONNXGeoModel Enhancements
# ===========================================================================


class TestPyTorchToOnnxAndModel:
    """Tests for export_pytorch_to_onnx and ONNXGeoModel NMS / box_format."""

    def test_export_nn_module_sidecar_and_parity(self, tmp_path: Path):
        pytest.importorskip("onnx")
        ort = pytest.importorskip("onnxruntime")
        from geoai.onnx import export_pytorch_to_onnx

        model = _LinearConvModel(in_channels=4, out_channels=3)
        onnx_path = str(tmp_path / "tiny_seg.onnx")
        norm = {
            "mean": [0.1, 0.2, 0.3, 0.4],
            "std": [0.5, 0.5, 0.5, 0.5],
            "scale": 1.0 / 10000.0,
            "method": "zscore",
        }
        report = export_pytorch_to_onnx(
            model,
            onnx_path,
            input_shape=(1, 4, 32, 32),
            task="segmentation",
            normalization=norm,
            opset_version=17,
            dynamic_axes=True,
            verify_parity=True,
            parity_atol=1e-3,
        )

        assert os.path.isfile(report["onnx_path"])
        assert os.path.isfile(report["metadata_path"])
        assert report["parity_ok"] is True
        assert report["max_abs_diff"] is not None
        assert report["max_abs_diff"] < 1e-4

        with open(report["metadata_path"], "r", encoding="utf-8") as fh:
            meta = json.load(fh)
        assert meta["task"] == "segmentation"
        assert meta["input_shape"] == [1, 4, 32, 32]
        assert meta["in_channels"] == 4
        assert meta["num_classes"] == 3
        assert meta["opset_version"] == 17
        assert meta["normalization"]["mean"] == norm["mean"]
        assert meta["normalization"]["std"] == norm["std"]
        assert meta["normalization"]["scale"] == pytest.approx(norm["scale"])
        assert meta["normalization"]["method"] == "zscore"

        # Verify dynamic spatial axes work with a different HxW
        sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
        in_name = sess.get_inputs()[0].name
        dyn_in = np.random.randn(2, 4, 48, 64).astype(np.float32)
        dyn_out = sess.run(None, {in_name: dyn_in})[0]
        assert dyn_out.shape == (2, 3, 48, 64)

    def test_export_from_saved_checkpoint_with_sidecar_norm(self, tmp_path: Path):
        pytest.importorskip("onnx")
        pytest.importorskip("segmentation_models_pytorch")
        import segmentation_models_pytorch as smp
        from geoai.onnx import export_pytorch_to_onnx

        smp_model = smp.Unet(
            encoder_name="resnet18",
            encoder_weights=None,
            in_channels=3,
            classes=2,
        )
        ckpt_path = tmp_path / "unet_ckpt.pth"
        torch.save(
            {
                "model_state_dict": smp_model.state_dict(),
                "architecture": "unet",
                "encoder_name": "resnet18",
                "num_channels": 3,
                "num_classes": 2,
            },
            ckpt_path,
        )
        (tmp_path / "normalization.json").write_text(
            json.dumps(
                {
                    "method": "welford",
                    "mean": [100.0, 110.0, 120.0],
                    "std": [20.0, 25.0, 30.0],
                }
            ),
            encoding="utf-8",
        )

        out_onnx = str(tmp_path / "from_ckpt.onnx")
        report = export_pytorch_to_onnx(
            str(ckpt_path),
            out_onnx,
            input_shape=(1, 3, 32, 32),
            task="segmentation",
            verify_parity=True,
        )
        assert report["parity_ok"] is True
        with open(report["metadata_path"], "r", encoding="utf-8") as fh:
            meta = json.load(fh)
        assert meta["architecture"] == "unet"
        assert meta["encoder_name"] == "resnet18"
        assert meta["normalization"]["mean"] == [100.0, 110.0, 120.0]

    def test_export_mocked_metadata_and_missing_quantize_dep(self, tmp_path: Path):
        """Lightweight test exercising sidecar, parity, and fp16 ImportError without requiring onnx."""
        from geoai import onnx as geoai_onnx

        model = _LinearConvModel(in_channels=3, out_channels=2)
        onnx_path = str(tmp_path / "mocked.onnx")

        fake_onnx = MagicMock()
        fake_ort = MagicMock()
        fake_session = MagicMock()
        fake_input = MagicMock()
        fake_input.name = "pixel_values"
        fake_session.get_inputs.return_value = [fake_input]

        def _fake_export(m, dummy, out_p, **kw):
            Path(out_p).write_bytes(b"fake-onnx")
            with torch.no_grad():
                pt_out = m(dummy).numpy()
            fake_session.run.return_value = [pt_out]

        fake_ort.InferenceSession.return_value = fake_session

        with (
            patch.dict(sys.modules, {"onnx": fake_onnx, "onnxruntime": fake_ort}),
            patch("torch.onnx.export", side_effect=_fake_export),
        ):
            report = geoai_onnx.export_pytorch_to_onnx(
                model,
                onnx_path,
                input_shape=(1, 3, 16, 16),
                task="object-detection",
                box_format="xyxy_px",
                verify_parity=True,
            )

        assert report["parity_ok"] is True
        assert report["max_abs_diff"] == pytest.approx(0.0)
        meta = json.loads(Path(report["metadata_path"]).read_text(encoding="utf-8"))
        assert meta["box_format"] == "xyxy_px"
        assert meta["task"] == "object-detection"

        # Missing onnxconverter_common for fp16 raises clear ImportError
        with (
            patch.dict(
                sys.modules,
                {
                    "onnx": fake_onnx,
                    "onnxruntime": fake_ort,
                    "onnxconverter_common": None,
                },
            ),
            patch("torch.onnx.export", side_effect=_fake_export),
        ):
            with pytest.raises(ImportError, match="onnxconverter-common"):
                geoai_onnx.export_pytorch_to_onnx(
                    model,
                    str(tmp_path / "fp16.onnx"),
                    input_shape=(1, 3, 16, 16),
                    quantize="fp16",
                    verify_parity=False,
                )

    def test_onnx_geomodel_nms_threshold_and_box_format_metadata(self):
        from geoai.onnx import ONNXGeoModel

        # Construct lightweight ONNXGeoModel instance without an actual ONNX file
        model = object.__new__(ONNXGeoModel)
        model.task = "object-detection"
        model.tile_size = 64
        model.overlap = 16
        model.nms_iou_threshold = 0.5
        model.metadata = {"box_format": "xyxy_px"}

        # Test explicit xyxy_px: boxes <= 1.5 are NOT mistakenly treated as normalized cxcywh
        logits = np.array([[[5.0, -5.0]]], dtype=np.float32)  # prob > 0.99 for cls 0
        raw_boxes = np.array([[[0.2, 0.3, 1.2, 1.4]]], dtype=np.float32)
        res_px = model._process_outputs(
            [logits, raw_boxes], original_size=(100, 100), box_threshold=0.3
        )
        np.testing.assert_allclose(res_px["boxes"][0], [0.2, 0.3, 1.2, 1.4], atol=1e-5)

        # Test explicit cxcywh_norm
        model.metadata = {"box_format": "cxcywh_norm"}
        norm_boxes = np.array([[[0.5, 0.5, 0.2, 0.4]]], dtype=np.float32)
        res_cx = model._process_outputs(
            [logits, norm_boxes], original_size=(100, 200), box_threshold=0.3
        )
        # cx=100, cy=50, w=40, h=40 -> [80, 30, 120, 70]
        np.testing.assert_allclose(
            res_cx["boxes"][0], [80.0, 30.0, 120.0, 70.0], atol=1e-4
        )

        # Test configurable nms_iou_threshold on tiled detection merging:
        # effective = 64 - 2*16 = 32 -> (32, 64) produces exactly 1x2 = 2 tiles.
        # Tile 0 starts at x=0 -> [20, 5, 40, 25].
        # Tile 1 starts at x=16 -> [22, 5, 42, 25]. IoU = 360 / 440 = 0.818.
        tile_outputs = [
            {
                "boxes": np.array([[20.0, 5.0, 40.0, 25.0]], dtype=np.float32),
                "scores": np.array([0.95], dtype=np.float32),
                "labels": np.array([1], dtype=np.int64),
            },
            {
                "boxes": np.array([[6.0, 5.0, 26.0, 25.0]], dtype=np.float32),
                "scores": np.array([0.85], dtype=np.float32),
                "labels": np.array([1], dtype=np.int64),
            },
        ]
        img = np.zeros((3, 32, 64), dtype=np.uint8)
        idx_state = {"i": 0}

        def _side_eff(*args, **kwargs):
            out = tile_outputs[idx_state["i"] % len(tile_outputs)]
            idx_state["i"] += 1
            return out

        with patch.object(model, "_predict_single", side_effect=_side_eff):
            res_strict = model._predict_tiled(
                img, None, box_threshold=0.3, nms_iou_threshold=0.5
            )
        idx_state["i"] = 0
        with patch.object(model, "_predict_single", side_effect=_side_eff):
            res_loose = model._predict_tiled(
                img, None, box_threshold=0.3, nms_iou_threshold=0.95
            )

        assert len(res_strict["boxes"]) == 1
        assert len(res_loose["boxes"]) == 2


# ===========================================================================
# 3. AMP / Gradient Accumulation / Resumable Training in geoai/train.py
# ===========================================================================


class TestTrainAmpGradAccumResume:
    """Tests for use_amp, grad_accum_steps, and resume_from in geoai.train."""

    def test_train_semantic_one_epoch_grad_accum_and_amp_cpu(self):
        from torch.utils.data import DataLoader, TensorDataset
        from geoai.train import train_semantic_one_epoch

        model = _LinearConvModel(in_channels=3, out_channels=2)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
        x = torch.randn(8, 3, 16, 16)
        y = torch.randint(0, 2, (8, 16, 16))
        loader = DataLoader(TensorDataset(x, y), batch_size=2, shuffle=False)
        criterion = nn.CrossEntropyLoss()

        step_calls = {"count": 0}
        orig_step = optimizer.step

        def _counting_step(*args, **kwargs):
            step_calls["count"] += 1
            return orig_step(*args, **kwargs)

        optimizer.step = _counting_step

        # 4 batches with grad_accum_steps=2 -> exactly 2 optimizer steps
        avg_loss = train_semantic_one_epoch(
            model=model,
            optimizer=optimizer,
            data_loader=loader,
            device=torch.device("cpu"),
            epoch=0,
            criterion=criterion,
            verbose=False,
            use_amp=True,
            grad_accum_steps=2,
        )
        assert np.isfinite(avg_loss)
        assert step_calls["count"] == 2

        with pytest.raises(ValueError, match="grad_accum_steps"):
            train_semantic_one_epoch(
                model=model,
                optimizer=optimizer,
                data_loader=loader,
                device=torch.device("cpu"),
                epoch=0,
                criterion=criterion,
                verbose=False,
                grad_accum_steps=0,
            )

    def test_train_segmentation_model_amp_grad_accum_and_resume_from(
        self, tmp_path: Path
    ):
        from geoai import train as train_mod

        img_dir = tmp_path / "images"
        lbl_dir = tmp_path / "labels"
        out_dir = tmp_path / "out"
        img_dir.mkdir()
        lbl_dir.mkdir()

        rng = np.random.default_rng(11)
        for i in range(6):
            img = rng.integers(0, 255, size=(3, 32, 32), dtype=np.uint8)
            lbl = rng.integers(0, 2, size=(32, 32), dtype=np.uint8)
            _write_geotiff(img_dir / f"tile_{i}.tif", img)
            _write_geotiff(lbl_dir / f"tile_{i}.tif", lbl)

        with patch.object(
            train_mod,
            "get_smp_model",
            side_effect=lambda **kw: _LinearConvModel(
                in_channels=kw["in_channels"], out_channels=kw["classes"]
            ),
        ):
            # Run 1 epoch with AMP (CPU bfloat16) + grad_accum_steps=2
            train_mod.train_segmentation_model(
                images_dir=str(img_dir),
                labels_dir=str(lbl_dir),
                output_dir=str(out_dir),
                encoder_weights=None,
                num_channels=3,
                num_classes=2,
                batch_size=2,
                num_epochs=1,
                val_split=1 / 3,
                num_workers=0,
                device=torch.device("cpu"),
                verbose=False,
                use_amp=True,
                grad_accum_steps=2,
            )

            last_ckpt = out_dir / "last_checkpoint.pth"
            assert last_ckpt.is_file()
            ckpt_data = torch.load(last_ckpt, map_location="cpu", weights_only=True)
            assert ckpt_data["epoch"] == 0
            assert "optimizer_state_dict" in ckpt_data
            assert "scheduler_state_dict" in ckpt_data
            assert "scaler_state_dict" in ckpt_data
            assert "best_iou" in ckpt_data

            # Resume from epoch 1 to epoch 2 using resume_from
            train_mod.train_segmentation_model(
                images_dir=str(img_dir),
                labels_dir=str(lbl_dir),
                output_dir=str(out_dir),
                encoder_weights=None,
                num_channels=3,
                num_classes=2,
                batch_size=2,
                num_epochs=2,
                val_split=1 / 3,
                num_workers=0,
                device=torch.device("cpu"),
                verbose=False,
                use_amp=True,
                grad_accum_steps=2,
                resume_from=str(last_ckpt),
            )

            history = torch.load(
                out_dir / "training_history.pth", map_location="cpu", weights_only=True
            )
            assert len(history["train_losses"]) == 2
            ckpt_after = torch.load(last_ckpt, map_location="cpu", weights_only=True)
            assert ckpt_after["epoch"] == 1


# ===========================================================================
# 4. Unified Multi-Sensor Normalization & Trainer Integration
# ===========================================================================


class TestUnifiedNormalization:
    """Tests for geoai.utils.normalization and trainer wiring."""

    def test_welford_matches_numpy_exact_with_nodata_and_nan(self, tmp_path: Path):
        from geoai.utils.normalization import (
            apply_normalization,
            compute_raster_normalization_stats,
            load_normalization_stats,
            save_normalization_stats,
        )

        rng = np.random.default_rng(2026)
        r1 = rng.normal(loc=1000.0, scale=250.0, size=(4, 32, 32)).astype(np.float32)
        r2 = rng.normal(loc=1200.0, scale=300.0, size=(4, 24, 24)).astype(np.float32)
        # Inject nodata and NaN
        r1[:, :4, :4] = -9999.0
        r2[1, 0:5, 0:5] = np.nan
        r2[2, 5:10, 5:10] = -9999.0

        p1 = _write_geotiff(tmp_path / "r1.tif", r1, nodata=-9999.0)
        p2 = _write_geotiff(tmp_path / "r2.tif", r2, nodata=-9999.0)

        stats = compute_raster_normalization_stats([p1, p2], method="welford")
        assert stats["method"] == "welford"
        assert stats["num_bands"] == 4

        for b in range(4):
            combined = np.concatenate([r1[b].ravel(), r2[b].ravel()])
            valid = combined[np.isfinite(combined) & (combined != -9999.0)].astype(
                np.float64
            )
            np.testing.assert_allclose(stats["mean"][b], np.mean(valid), rtol=1e-7)
            np.testing.assert_allclose(stats["std"][b], np.std(valid), rtol=1e-7)
            assert stats["count"][b] == valid.size

        # JSON round-trip
        json_path = tmp_path / "normalization.json"
        save_normalization_stats(stats, json_path)
        loaded = load_normalization_stats(json_path)
        assert loaded == stats

        # Apply to CHW and HWC arrays identically
        chw = rng.uniform(500.0, 1500.0, size=(4, 16, 20)).astype(np.float32)
        hwc = np.transpose(chw, (1, 2, 0))
        norm_chw = apply_normalization(chw, loaded)
        norm_hwc = apply_normalization(hwc, loaded)
        assert norm_chw.shape == chw.shape
        assert norm_hwc.shape == hwc.shape
        np.testing.assert_allclose(
            norm_chw, np.transpose(norm_hwc, (2, 0, 1)), atol=1e-6
        )

    def test_percentile_stats_and_clipping(self, tmp_path: Path):
        from geoai.utils.normalization import (
            apply_normalization,
            compute_raster_normalization_stats,
        )

        # Ramp 0..1000 per band
        b0 = np.linspace(0.0, 1000.0, 1000, dtype=np.float32).reshape(25, 40)
        b1 = np.linspace(500.0, 2500.0, 1000, dtype=np.float32).reshape(25, 40)
        p = _write_geotiff(tmp_path / "ramp.tif", np.stack([b0, b1], axis=0))

        stats = compute_raster_normalization_stats(
            p, method="percentile", percentiles=(5.0, 95.0)
        )
        assert stats["method"] == "percentile"
        np.testing.assert_allclose(stats["p_low"], [50.0, 600.0], atol=1.5)
        np.testing.assert_allclose(stats["p_high"], [950.0, 2400.0], atol=1.5)

        sample = np.stack([b0, b1], axis=0)
        clipped = apply_normalization(sample, stats, clip=True)
        unclipped = apply_normalization(sample, stats, clip=False)
        assert float(clipped.min()) >= 0.0 and float(clipped.max()) <= 1.0
        assert float(unclipped.min()) < 0.0 and float(unclipped.max()) > 1.0

    def test_trainer_datasets_and_landcover_apply_normalization_stats(
        self, tmp_path: Path
    ):
        from geoai.landcover_train import train_segmentation_landcover
        from geoai.recognize import ImageDataset
        from geoai.timm_regress import PixelRegressionDataset
        from geoai.timm_segment import SegmentationDataset

        # Create a 3-band 16-bit style raster with values around 1000..2000
        img_dir = tmp_path / "images"
        lbl_dir = tmp_path / "labels"
        img_dir.mkdir()
        lbl_dir.mkdir()

        raw_img = np.stack(
            [
                np.full((16, 16), 1000.0, dtype=np.float32),
                np.full((16, 16), 2000.0, dtype=np.float32),
                np.full((16, 16), 3000.0, dtype=np.float32),
            ],
            axis=0,
        )
        raw_lbl = np.ones((16, 16), dtype=np.uint8)

        img_paths = []
        lbl_paths = []
        for i in range(4):
            ip = _write_geotiff(img_dir / f"t{i}.tif", raw_img)
            lp = _write_geotiff(lbl_dir / f"t{i}.tif", raw_lbl)
            img_paths.append(ip)
            lbl_paths.append(lp)

        stats = {
            "method": "welford",
            "mean": [1000.0, 2000.0, 3000.0],
            "std": [100.0, 200.0, 300.0],
        }

        # 1. SegmentationDataset (timm_segment)
        seg_ds = SegmentationDataset(
            img_paths, lbl_paths, num_channels=3, normalization_stats=stats
        )
        seg_img, _ = seg_ds[0]
        np.testing.assert_allclose(seg_img.numpy(), 0.0, atol=1e-5)

        # 2. PixelRegressionDataset (timm_regress)
        reg_ds = PixelRegressionDataset(img_paths, lbl_paths, normalization_stats=stats)
        reg_img, _ = reg_ds[0]
        np.testing.assert_allclose(reg_img.numpy(), 0.0, atol=1e-5)

        # 3. ImageDataset (recognize)
        cls_ds = ImageDataset(
            img_paths,
            [0, 1, 0, 1],
            image_size=16,
            in_channels=3,
            normalization_stats=stats,
        )
        cls_img, _ = cls_ds[0]
        np.testing.assert_allclose(cls_img.numpy(), 0.0, atol=1e-5)

        # 4. train_segmentation_landcover saves normalization.json sidecar
        lc_out = tmp_path / "lc_out"
        with (
            patch(
                "segmentation_models_pytorch.Unet",
                side_effect=lambda **kw: _LinearConvModel(
                    in_channels=kw["in_channels"], out_channels=kw["classes"]
                ),
            ),
            patch("torch.cuda.is_available", return_value=False),
            patch("torch.cuda.device_count", return_value=0),
        ):
            train_segmentation_landcover(
                images_dir=str(img_dir),
                labels_dir=str(lbl_dir),
                output_dir=str(lc_out),
                architecture="unet",
                encoder_weights=None,
                num_channels=3,
                num_classes=2,
                batch_size=2,
                num_epochs=0,
                num_workers=0,
                verbose=False,
                normalization_stats=stats,
                save_normalization=True,
            )

        saved_norm = lc_out / "normalization.json"
        assert saved_norm.is_file()
        assert json.loads(saved_norm.read_text(encoding="utf-8")) == stats
