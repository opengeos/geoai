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
        img = rng.integers(10, 240, size=(3, 32, 32), dtype=np.uint8)
        in_tif = _write_geotiff(tmp_path / "in.tif", img)
        out_4x = str(tmp_path / "out_4x.tif")
        out_8x = str(tmp_path / "out_8x.tif")
        out_amp = str(tmp_path / "out_amp.tif")

        class _OrientedClassifier(nn.Module):
            """Orientation-sensitive 3-class model with call counting."""

            def __init__(self):
                super().__init__()
                self.conv = nn.Conv2d(3, 3, kernel_size=3, padding=1)
                self.calls = 0
                self.autocast_states: list[bool] = []
                with torch.no_grad():
                    w = torch.zeros_like(self.conv.weight)
                    w[0, :, 0, 0] = 1.5
                    w[0, :, 2, 1] = -0.8
                    w[1, :, 0, 2] = 1.2
                    w[1, :, 2, 0] = -1.1
                    w[2, :, 1, 0] = 0.9
                    w[2, :, 2, 2] = -0.7
                    self.conv.weight.copy_(w)
                    self.conv.bias.copy_(torch.tensor([0.1, -0.2, 0.3]))

            def forward(self, x):
                self.calls += 1
                self.autocast_states.append(bool(torch.is_autocast_enabled("cpu")))
                return self.conv(x)

        # Build independent reference for 4x rotations and 8x D4 dihedral views
        def _ref_tta(model_ref: nn.Module, raw_u8: np.ndarray, n_views: int):
            x = torch.from_numpy((raw_u8.astype(np.float32) / 255.0)[np.newaxis, ...])
            views = [
                x,
                torch.rot90(x, k=1, dims=[-2, -1]),
                torch.rot90(x, k=2, dims=[-2, -1]),
                torch.rot90(x, k=3, dims=[-2, -1]),
            ]
            if n_views == 8:
                xf = torch.flip(x, dims=[-1])
                views.extend(
                    [
                        xf,
                        torch.rot90(xf, k=1, dims=[-2, -1]),
                        torch.rot90(xf, k=2, dims=[-2, -1]),
                        torch.rot90(xf, k=3, dims=[-2, -1]),
                    ]
                )
            probs_restored = []
            with torch.no_grad():
                for idx_v, v in enumerate(views):
                    p = torch.softmax(model_ref(v), dim=1)
                    if idx_v < 4:
                        inv = torch.rot90(p, k=(4 - idx_v) % 4, dims=[-2, -1])
                    else:
                        rot_k = idx_v - 4
                        inv = torch.flip(
                            torch.rot90(p, k=(4 - rot_k) % 4, dims=[-2, -1]),
                            dims=[-1],
                        )
                    probs_restored.append(inv)
            return torch.stack(probs_restored, dim=0).mean(dim=0)[0].numpy()

        model_4x = _OrientedClassifier()
        stream_predict_geotiff(
            model=model_4x,
            input_raster=in_tif,
            output_raster=out_4x,
            tile_size=32,
            overlap=0,
            num_classes=3,
            task="multiclass",
            tta=4,
            use_amp=False,
            device="cpu",
            verbose=False,
        )
        assert model_4x.calls == 4
        assert model_4x.autocast_states == [False] * 4
        ref_4x = _ref_tta(_OrientedClassifier(), img, 4)

        model_8x = _OrientedClassifier()
        stream_predict_geotiff(
            model=model_8x,
            input_raster=in_tif,
            output_raster=out_8x,
            tile_size=32,
            overlap=0,
            num_classes=3,
            task="multiclass",
            tta=True,
            use_amp=False,
            device="cpu",
            verbose=False,
        )
        assert model_8x.calls == 8
        assert model_8x.autocast_states == [False] * 8
        ref_8x = _ref_tta(_OrientedClassifier(), img, 8)

        # Verify 4x and 8x outputs match independent restored-and-averaged references
        with rasterio.open(out_4x) as src4, rasterio.open(out_8x) as src8:
            p4 = src4.read()
            p8 = src8.read()
            np.testing.assert_allclose(p4, ref_4x, atol=1e-5)
            np.testing.assert_allclose(p8, ref_8x, atol=1e-5)
            assert not np.allclose(p4, p8, atol=1e-4)

        # Verify CPU AMP autocast path actually enables autocast and preserves valid probabilities
        model_amp = _OrientedClassifier()
        stream_predict_geotiff(
            model=model_amp,
            input_raster=in_tif,
            output_raster=out_amp,
            tile_size=32,
            overlap=0,
            num_classes=3,
            task="multiclass",
            tta=4,
            use_amp=True,
            device="cpu",
            verbose=False,
        )
        assert model_amp.calls == 4
        assert model_amp.autocast_states == [True] * 4
        with rasterio.open(out_amp) as src_amp:
            probs_amp = src_amp.read()
            assert probs_amp.shape == (3, 32, 32)
            assert np.all(probs_amp >= 0.0) and np.all(probs_amp <= 1.0)
            np.testing.assert_allclose(probs_amp.sum(axis=0), 1.0, atol=1e-3)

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
        assert ckpt["next_strip"] == 1
        assert "completed_strips" not in ckpt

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
        try:
            import onnxruntime  # noqa: F401

            has_ort = True
        except ImportError:
            has_ort = False
        if has_ort:
            assert report["parity_ok"] is True
        else:
            assert report["parity_ok"] is None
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

        # 4. train_segmentation_landcover saves normalization.json sidecar with checkpoint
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
                num_epochs=1,
                num_workers=0,
                save_best_only=False,
                plot_curves=False,
                verbose=False,
                normalization_stats=stats,
                save_normalization=True,
            )

        saved_norm = lc_out / "normalization.json"
        assert saved_norm.is_file()
        assert json.loads(saved_norm.read_text(encoding="utf-8")) == stats


# ===========================================================================
# 5. Review Regression Tests (Data Integrity, Precision, and Edge Cases)
# ===========================================================================


class TestReviewRegressions:
    """Regression tests covering review findings across Batch 6 modules."""

    def test_normalization_nan_nodata_precision_minmax_and_unbiased_percentiles(
        self, tmp_path: Path
    ):
        from geoai.utils.normalization import (
            apply_normalization,
            compute_raster_normalization_stats,
        )

        # 1. NaN, Inf, and stats["nodata"] masked before scaling, filled with 0.0 after
        arr = np.array([[[10.0, np.nan, np.inf, -9999.0]]], dtype=np.float32)
        stats_nd = {
            "method": "welford",
            "mean": [10.0],
            "std": [2.0],
            "nodata": -9999.0,
        }
        normed = apply_normalization(arr, stats_nd, channel_first=True)
        np.testing.assert_allclose(normed, [[[0.0, 0.0, 0.0, 0.0]]], atol=1e-6)

        arr2 = np.array([[[14.0, np.nan, -np.inf, -9999.0]]], dtype=np.float32)
        normed2 = apply_normalization(arr2, stats_nd, channel_first=True)
        np.testing.assert_allclose(normed2, [[[2.0, 0.0, 0.0, 0.0]]], atol=1e-6)

        # 2. Implicit min/max key forms ({"min": ..., "max": ...})
        mm_out = apply_normalization(
            np.array([[20.0]], dtype=np.float32), {"min": [10.0], "max": [30.0]}
        )
        np.testing.assert_allclose(mm_out, [[0.5]], atol=1e-6)

        # 3. High-dynamic-range uint32 precision preserved until after scaling
        u32 = np.array([[1_000_000_000, 1_000_000_001]], dtype=np.uint32)
        u32_out = apply_normalization(
            u32, {"method": "welford", "mean": [1_000_000_000.5], "std": [0.5]}
        )
        np.testing.assert_allclose(u32_out, [[-1.0, 1.0]], atol=1e-5)

        # 4. np.float32 NaN nodata does not crash or poison stats
        nan_img = np.full((1, 8, 8), 5.0, dtype=np.float32)
        nan_img[0, 0, 0] = np.nan
        nan_tif = _write_geotiff(
            tmp_path / "nan_nd.tif", nan_img, nodata=np.float32(np.nan)
        )
        s_nan = compute_raster_normalization_stats(
            nan_tif, method="welford", nodata=np.float32(np.nan)
        )
        assert s_nan["count"] == [63]
        assert "nodata" not in s_nan

        # 5. Unbiased percentile sampling on 1000x1000 raster where column 0 is 0
        #    and all other columns are 100 (stride=1000 would lock onto column 0)
        wide = np.full((1, 1000, 1000), 100.0, dtype=np.float32)
        wide[0, :, 0] = 0.0
        wide_tif = _write_geotiff(tmp_path / "wide.tif", wide)
        s_pct = compute_raster_normalization_stats(
            wide_tif,
            method="percentile",
            percentiles=(2.0, 98.0),
            max_samples_per_raster=1000,
        )
        assert s_pct["p_low"][0] == pytest.approx(100.0)
        assert s_pct["p_high"][0] == pytest.approx(100.0)

    def test_streaming_binary_entropy_at_prob_one_and_zero(self, tmp_path: Path):
        from geoai.inference import rank_uncertain_tiles, stream_predict_geotiff

        img = np.ones((1, 16, 16), dtype=np.float32)
        in_tif = _write_geotiff(tmp_path / "b.tif", img)
        out_tif = str(tmp_path / "b_out.tif")
        unc_tif = str(tmp_path / "b_unc.tif")

        class ConstantProbOne(nn.Module):
            def forward(self, x):
                out = torch.ones(
                    (x.shape[0], 1, x.shape[2], x.shape[3]), device=x.device
                )
                out[:, :, :, 8:] = 0.0
                return out

        stream_predict_geotiff(
            model=ConstantProbOne(),
            input_raster=in_tif,
            output_raster=out_tif,
            uncertainty_path=unc_tif,
            tile_size=16,
            overlap=0,
            num_classes=1,
            task="binary",
            from_logits=False,
            device="cpu",
            verbose=False,
        )
        with rasterio.open(unc_tif) as src:
            ent = src.read(1)
            assert np.all(np.isfinite(ent))
            np.testing.assert_allclose(ent, 0.0, atol=1e-6)
        ranked = rank_uncertain_tiles(unc_tif, tile_size=16, top_k=1)
        assert len(ranked) == 1
        assert ranked[0]["score"] == pytest.approx(0.0)

    def test_streaming_checkpoint_validation_invalidation_alias_and_uint32_nodata(
        self, tmp_path: Path
    ):
        from geoai.inference import (
            TiledRasterPredictor,
            _resolve_bigtiff_option,
            rank_uncertain_tiles,
            stream_predict_geotiff,
        )

        # BigTIFF auto selection
        assert _resolve_bigtiff_option("auto", 256, 256, 3, "float32", 256) == "NO"
        assert _resolve_bigtiff_option("auto", 40000, 40000, 1, "float32", 256) == "YES"
        assert _resolve_bigtiff_option("yes", 16, 16, 1, "uint8", 16) == "YES"

        # Aliased output and uncertainty paths rejected
        a_tif = _write_geotiff(
            tmp_path / "a.tif", np.full((3, 32, 32), 10.0, dtype=np.float32)
        )
        b_tif = _write_geotiff(
            tmp_path / "b.tif", np.full((3, 32, 32), 200.0, dtype=np.float32)
        )
        shared_out = str(tmp_path / "shared.tif")
        with pytest.raises(ValueError, match="distinct"):
            stream_predict_geotiff(
                model=_LinearConvModel(3, 2),
                input_raster=a_tif,
                output_raster=shared_out,
                uncertainty_path=shared_out,
                tile_size=32,
                overlap=0,
                num_classes=2,
                device="cpu",
                verbose=False,
            )

        # Completed checkpoint for raster A must NOT be reused for raster B
        ckpt_json = str(tmp_path / "job.json")
        out_tif = str(tmp_path / "pred.tif")
        model = _LinearConvModel(3, 2)
        stream_predict_geotiff(
            model=model,
            input_raster=a_tif,
            output_raster=out_tif,
            checkpoint_path=ckpt_json,
            resume=True,
            tile_size=32,
            overlap=0,
            num_classes=2,
            device="cpu",
            verbose=False,
        )
        with rasterio.open(out_tif) as sa:
            pred_a = sa.read()

        stream_predict_geotiff(
            model=model,
            input_raster=b_tif,
            output_raster=out_tif,
            checkpoint_path=ckpt_json,
            resume=True,
            tile_size=32,
            overlap=0,
            num_classes=2,
            device="cpu",
            verbose=False,
        )
        with rasterio.open(out_tif) as sb:
            pred_b = sb.read()
        assert not np.allclose(pred_a, pred_b)

        # uint32 output_nodata = 16_777_217 must be written exact (not rounded via float32)
        nd_in = np.full((1, 32, 32), 5.0, dtype=np.float32)
        nd_in[:, :8, :8] = -9999.0
        nd_tif = _write_geotiff(tmp_path / "u32_in.tif", nd_in, nodata=-9999.0)
        u32_out = str(tmp_path / "u32_out.tif")

        class OnesModel(nn.Module):
            def forward(self, x):
                return torch.ones(
                    (x.shape[0], 1, x.shape[2], x.shape[3]), device=x.device
                )

        sentinel = 16_777_217
        stream_predict_geotiff(
            model=OnesModel(),
            input_raster=nd_tif,
            output_raster=u32_out,
            tile_size=32,
            overlap=0,
            num_classes=1,
            output_dtype="uint32",
            output_nodata=sentinel,
            device="cpu",
            verbose=False,
        )
        with rasterio.open(u32_out) as su:
            arr_u32 = su.read(1)
            assert arr_u32.dtype == np.uint32
            assert np.all(arr_u32[:8, :8] == sentinel)
            assert np.all(arr_u32[8:, 8:] == 1)

        # Edge-clamped overlap=0 replay when carry file is missing matches clean run
        rng = np.random.default_rng(77)
        tall = rng.integers(0, 255, size=(3, 72, 32), dtype=np.uint8)
        tall_tif = _write_geotiff(tmp_path / "tall.tif", tall)
        clean_tall = str(tmp_path / "tall_clean.tif")
        resumed_tall = str(tmp_path / "tall_resumed.tif")
        tall_ckpt = str(tmp_path / "tall.ckpt.json")
        orient_model = _AsymmetricRegressionModel(in_channels=3)
        TiledRasterPredictor(
            model=orient_model,
            tile_size=32,
            overlap=0,
            batch_size=1,
            num_classes=1,
            task="regression",
            device="cpu",
            verbose=False,
        ).predict(tall_tif, clean_tall)

        # Simulate crash right after strip 1 (strips: [0,32), [32,64), [40,72))
        class CrashOnStrip2(nn.Module):
            def __init__(self, inner):
                super().__init__()
                self.inner = inner
                self.calls = 0
                self.crashed = False

            def forward(self, x):
                self.calls += 1
                if not self.crashed and self.calls == 3:
                    self.crashed = True
                    raise RuntimeError("stop at strip 2")
                return self.inner(x)

        flaky_tall = CrashOnStrip2(orient_model)
        pred_tall = TiledRasterPredictor(
            model=flaky_tall,
            tile_size=32,
            overlap=0,
            batch_size=1,
            num_classes=1,
            task="regression",
            device="cpu",
            verbose=False,
        )
        with pytest.raises(RuntimeError, match="stop at strip 2"):
            pred_tall.predict(
                tall_tif, resumed_tall, checkpoint_path=tall_ckpt, resume=True
            )
        # Delete carry file to force overlap replay on strip 1 even though overlap == 0
        carry_file = Path(f"{tall_ckpt}.carry.npz")
        if carry_file.is_file():
            carry_file.unlink()
        pred_tall.predict(
            tall_tif, resumed_tall, checkpoint_path=tall_ckpt, resume=True
        )
        with rasterio.open(clean_tall) as sc, rasterio.open(resumed_tall) as sr:
            np.testing.assert_allclose(sr.read(), sc.read(), atol=1e-6)

        # Sheared affine transform in rank_uncertain_tiles uses all 4 corners
        from affine import Affine

        sheared_tif = str(tmp_path / "sheared.tif")
        sheared_transform = Affine(1.0, 1.0, 0.0, 0.0, -1.0, 0.0)
        with rasterio.open(
            sheared_tif,
            "w",
            driver="GTiff",
            height=32,
            width=32,
            count=1,
            dtype="float32",
            crs="EPSG:32617",
            transform=sheared_transform,
        ) as dst:
            dst.write(np.full((1, 32, 32), 0.5, dtype=np.float32))
        ranked_sh = rank_uncertain_tiles(sheared_tif, tile_size=32, top_k=1)
        assert ranked_sh[0]["bounds"] == (0.0, -32.0, 64.0, 0.0)
        gdf_sh = rank_uncertain_tiles(
            sheared_tif, tile_size=32, top_k=1, as_geodataframe=True
        )
        assert gdf_sh.geometry.iloc[0].area == pytest.approx(32.0 * 32.0)

    def test_onnx_export_preserves_existing_pair_on_failure(self, tmp_path: Path):
        from geoai import onnx as geoai_onnx

        onnx_path = tmp_path / "published.onnx"
        meta_path = tmp_path / "published.onnx.json"
        onnx_path.write_bytes(b"original-3ch-onnx")
        meta_path.write_text('{"in_channels": 3}', encoding="utf-8")

        fake_onnx = MagicMock()

        def _fake_export(m, dummy, out_p, **kw):
            Path(out_p).write_bytes(b"new-4ch-onnx")

        with (
            patch.dict(
                sys.modules,
                {"onnx": fake_onnx, "onnxconverter_common": None},
            ),
            patch("torch.onnx.export", side_effect=_fake_export),
        ):
            with pytest.raises(ImportError, match="onnxconverter-common"):
                geoai_onnx.export_pytorch_to_onnx(
                    _LinearConvModel(in_channels=4, out_channels=2),
                    str(onnx_path),
                    input_shape=(1, 4, 16, 16),
                    quantize="fp16",
                    verify_parity=False,
                )

        assert onnx_path.read_bytes() == b"original-3ch-onnx"
        assert json.loads(meta_path.read_text(encoding="utf-8")) == {"in_channels": 3}

    def test_recognize_png_geotiff_scale_parity_and_hub_norm_roundtrip(
        self, tmp_path: Path
    ):
        from PIL import Image
        from geoai.recognize import (
            ImageDataset,
            predict_images_from_hub,
            push_classifier_to_hub,
        )

        rgb = np.full((16, 16, 3), 100, dtype=np.uint8)
        png_path = str(tmp_path / "sample.png")
        Image.fromarray(rgb).save(png_path)
        tif_path = _write_geotiff(tmp_path / "sample.tif", np.transpose(rgb, (2, 0, 1)))

        stats = {
            "method": "welford",
            "mean": [100.0, 100.0, 100.0],
            "std": [10.0, 10.0, 10.0],
        }
        ds = ImageDataset(
            [png_path, tif_path],
            [0, 0],
            image_size=16,
            in_channels=3,
            normalization_stats=stats,
        )
        png_tensor, _ = ds[0]
        tif_tensor, _ = ds[1]
        np.testing.assert_allclose(png_tensor.numpy(), 0.0, atol=1e-5)
        np.testing.assert_allclose(tif_tensor.numpy(), 0.0, atol=1e-5)

        # Hub publish & restore preserves normalization_stats
        ckpt_dir = tmp_path / "cls_ckpt"
        ckpt_dir.mkdir()
        ckpt_file = ckpt_dir / "best.ckpt"
        ckpt_file.write_bytes(b"placeholder")
        (ckpt_dir / "normalization.json").write_text(
            json.dumps(stats), encoding="utf-8"
        )

        uploaded_dir = tmp_path / "hub_store"
        uploaded_dir.mkdir()

        class _FakeHfApi:
            def __init__(self, token=None):
                pass

            def upload_folder(self, folder_path, repo_id, commit_message, token):
                import shutil

                for name in os.listdir(folder_path):
                    shutil.copy2(
                        os.path.join(folder_path, name),
                        os.path.join(uploaded_dir, name),
                    )

        fake_hub = MagicMock()
        fake_hub.HfApi = _FakeHfApi
        fake_hub.create_repo = MagicMock()
        fake_hub.hf_hub_download = lambda repo_id, filename, token=None: str(
            uploaded_dir / filename
        )

        tiny_model = nn.Sequential(
            nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(3, 2)
        )
        fake_lightning_cls = MagicMock()
        fake_lightning_cls.model = tiny_model

        captured_norm = {}

        def _fake_predict_images(**kw):
            captured_norm["stats"] = kw.get("normalization_stats")
            return {
                "predictions": np.array([0]),
                "probabilities": np.array([[0.9, 0.1]]),
            }

        fake_timm = MagicMock()
        fake_timm.create_model.return_value = tiny_model

        with (
            patch.dict(sys.modules, {"huggingface_hub": fake_hub, "timm": fake_timm}),
            patch(
                "geoai.timm_train.TimmClassifier.load_from_checkpoint",
                return_value=fake_lightning_cls,
            ),
            patch("geoai.recognize.predict_images", side_effect=_fake_predict_images),
        ):
            push_classifier_to_hub(
                str(ckpt_file),
                repo_id="user/demo-cls",
                model_name="resnet18",
                num_classes=2,
                in_channels=3,
                class_names=["a", "b"],
            )
            assert (uploaded_dir / "normalization.json").is_file()
            cfg = json.loads((uploaded_dir / "config.json").read_text(encoding="utf-8"))
            assert cfg["normalization_stats"] == stats

            predict_images_from_hub([tif_path], repo_id="user/demo-cls", image_size=16)
            assert captured_norm["stats"] == stats

    def test_timm_regress_inf_handling_and_failed_sidecar_preservation(
        self, tmp_path: Path
    ):
        from geoai.timm_regress import (
            PixelRegressionDataset,
            predict_raster,
            train_pixel_regressor,
        )

        img = np.full((3, 16, 16), 10.0, dtype=np.float32)
        img[:, 0, 0] = np.inf
        img[:, 0, 1] = -np.inf
        tgt = np.ones((16, 16), dtype=np.float32)
        in_tif = _write_geotiff(tmp_path / "inf.tif", img)
        tgt_tif = _write_geotiff(tmp_path / "tgt.tif", tgt)

        stats = {
            "method": "welford",
            "mean": [10.0, 10.0, 10.0],
            "std": [0.5, 0.5, 0.5],
        }
        ds = PixelRegressionDataset([in_tif], [tgt_tif], normalization_stats=stats)
        x_t, _ = ds[0]
        assert torch.all(torch.isfinite(x_t))
        np.testing.assert_allclose(x_t.numpy(), 0.0, atol=1e-5)

        # predict_raster with path-based stats resolves once and keeps inf finite/nodata
        stats_file = tmp_path / "reg_norm.json"
        stats_file.write_text(json.dumps(stats), encoding="utf-8")
        out_reg = str(tmp_path / "reg_pred.tif")

        class SumChannelModel(nn.Module):
            def forward(self, x):
                return x.sum(dim=1)

        with patch(
            "geoai.utils.normalization.load_normalization_stats",
            wraps=__import__(
                "geoai.utils.normalization", fromlist=["load_normalization_stats"]
            ).load_normalization_stats,
        ) as spy_load:
            predict_raster(
                model=SumChannelModel(),
                input_raster=in_tif,
                output_raster=out_reg,
                tile_size=8,
                overlap=0,
                batch_size=2,
                device="cpu",
                use_model_preprocessing=False,
                normalization_stats=str(stats_file),
            )
            assert spy_load.call_count == 1

        with rasterio.open(out_reg) as src:
            out_arr = src.read(1)
            assert out_arr[0, 0] == pytest.approx(-9999.0)
            assert out_arr[0, 1] == pytest.approx(-9999.0)
            assert np.all(np.isfinite(out_arr[2:, 2:]))
            np.testing.assert_allclose(out_arr[2:, 2:], 0.0, atol=1e-5)

        # Failed rerun with invalid architecture must preserve existing sidecar
        pytest.importorskip("lightning")
        pytest.importorskip("segmentation_models_pytorch")
        out_dir = tmp_path / "reg_out"
        model_dir = out_dir / "models"
        model_dir.mkdir(parents=True)
        existing_sidecar = model_dir / "normalization.json"
        existing_sidecar.write_text('{"mean": [1.0], "std": [1.0]}', encoding="utf-8")
        with pytest.raises(ValueError, match="nonexistent_arch_xyz"):
            train_pixel_regressor(
                train_image_paths=[in_tif],
                train_target_paths=[tgt_tif],
                architecture="nonexistent_arch_xyz",
                encoder_weights=None,
                output_dir=str(out_dir),
                normalization_stats=stats,
            )
        assert json.loads(existing_sidecar.read_text(encoding="utf-8")) == {
            "mean": [1.0],
            "std": [1.0],
        }

    def test_timm_segment_dataset_validation_channel_selection_and_landcover_sidecar(
        self, tmp_path: Path
    ):
        from geoai.landcover_train import train_segmentation_landcover
        from geoai.timm_segment import (
            SegmentationDataset,
            predict_segmentation,
            train_timm_segmentation,
        )

        # 4-band raster with 3-band stats selected via num_channels=3
        img4 = np.stack(
            [
                np.full((16, 16), 100.0, dtype=np.float32),
                np.full((16, 16), 200.0, dtype=np.float32),
                np.full((16, 16), 300.0, dtype=np.float32),
                np.full((16, 16), 999.0, dtype=np.float32),
            ],
            axis=0,
        )
        lbl = np.ones((16, 16), dtype=np.uint8)
        p4 = _write_geotiff(tmp_path / "img4.tif", img4)
        pl = _write_geotiff(tmp_path / "lbl.tif", lbl)
        stats3 = {
            "method": "welford",
            "mean": [100.0, 200.0, 300.0],
            "std": [10.0, 20.0, 30.0],
        }

        preds = predict_segmentation(
            model=_LinearConvModel(in_channels=3, out_channels=2),
            image_paths=[p4],
            batch_size=1,
            num_workers=0,
            device="cpu",
            normalization_stats=stats3,
            num_channels=3,
        )
        assert preds.shape == (1, 16, 16)

        # train_timm_segmentation rejects stats that plain SegmentationDataset did not use
        plain_ds = SegmentationDataset([p4], [pl], num_channels=3)
        seg_out = tmp_path / "seg_out"
        seg_models = seg_out / "models"
        seg_models.mkdir(parents=True)
        old_sidecar = seg_models / "normalization.json"
        old_sidecar.write_text('{"mean": [0.0], "std": [1.0]}', encoding="utf-8")

        with pytest.raises(ValueError, match="without normalization_stats"):
            train_timm_segmentation(
                train_dataset=plain_ds,
                output_dir=str(seg_out),
                normalization_stats=stats3,
            )
        assert json.loads(old_sidecar.read_text(encoding="utf-8")) == {
            "mean": [0.0],
            "std": [1.0],
        }

        # Failed landcover rerun with empty directories preserves existing sidecar
        empty_imgs = tmp_path / "empty_imgs"
        empty_lbls = tmp_path / "empty_lbls"
        empty_imgs.mkdir()
        empty_lbls.mkdir()
        lc_existing = tmp_path / "lc_existing"
        lc_existing.mkdir()
        lc_sidecar = lc_existing / "normalization.json"
        lc_sidecar.write_text('{"mean": [5.0], "std": [2.0]}', encoding="utf-8")
        with pytest.raises(FileNotFoundError):
            train_segmentation_landcover(
                images_dir=str(empty_imgs),
                labels_dir=str(empty_lbls),
                output_dir=str(lc_existing),
                normalization_stats=stats3,
                num_epochs=1,
                num_workers=0,
                verbose=False,
            )
        assert json.loads(lc_sidecar.read_text(encoding="utf-8")) == {
            "mean": [5.0],
            "std": [2.0],
        }

    def test_onnx_and_train_second_batch_regressions(self, tmp_path: Path):
        from geoai import onnx as geoai_onnx
        from geoai.onnx import ONNXGeoModel
        from geoai.train import train_one_epoch

        # 1. _normalize_export_metadata_norm preserves singular min/max aliases
        norm_mm = geoai_onnx._normalize_export_metadata_norm(
            {"method": "minmax", "min": [10.0], "max": [30.0]}
        )
        assert norm_mm["mins"] == [10.0]
        assert norm_mm["maxs"] == [30.0]

        # 2. Live nn.Module is not switched to eval() in place during export
        live_model = _LinearConvModel(in_channels=3, out_channels=2)
        live_model.train()
        assert live_model.training is True

        fake_onnx = MagicMock()
        fake_ort = MagicMock()
        fake_session = MagicMock()
        fake_in = MagicMock()
        fake_in.name = "pixel_values"
        fake_session.get_inputs.return_value = [fake_in]

        def _fake_export(m, dummy, out_p, **kw):
            Path(out_p).write_bytes(b"fake")

        # Return mismatched broadcastable shape (1, 1, 16, 16) vs (1, 2, 16, 16)
        fake_session.run.return_value = [np.zeros((1, 1, 16, 16), dtype=np.float32)]
        fake_ort.InferenceSession.return_value = fake_session
        with (
            patch.dict(sys.modules, {"onnx": fake_onnx, "onnxruntime": fake_ort}),
            patch("torch.onnx.export", side_effect=_fake_export),
        ):
            rep = geoai_onnx.export_pytorch_to_onnx(
                live_model,
                str(tmp_path / "shape_mismatch.onnx"),
                input_shape=(1, 3, 16, 16),
                verify_parity=True,
            )
        assert live_model.training is True
        assert rep["parity_ok"] is False
        assert rep["max_abs_diff"] is None

        # 3. Matching empty outputs in parity check succeed with diff 0.0
        class EmptyDetModel(nn.Module):
            def forward(self, x):
                return (
                    torch.zeros((1, 0, 3), dtype=torch.float32),
                    torch.zeros((1, 0, 4), dtype=torch.float32),
                )

        fake_session.run.return_value = [
            np.zeros((1, 0, 3), dtype=np.float32),
            np.zeros((1, 0, 4), dtype=np.float32),
        ]
        with (
            patch.dict(sys.modules, {"onnx": fake_onnx, "onnxruntime": fake_ort}),
            patch("torch.onnx.export", side_effect=_fake_export),
        ):
            rep_empty = geoai_onnx.export_pytorch_to_onnx(
                EmptyDetModel(),
                str(tmp_path / "empty_det.onnx"),
                input_shape=(1, 3, 16, 16),
                task="object-detection",
                num_classes=2,
                verify_parity=True,
            )
        assert rep_empty["parity_ok"] is True
        assert rep_empty["max_abs_diff"] == pytest.approx(0.0)
        empty_meta = json.loads(
            Path(rep_empty["metadata_path"]).read_text(encoding="utf-8")
        )
        assert empty_meta["has_background_class"] is True
        assert empty_meta["num_labels"] == 2

        # 4. ONNXGeoModel: background class decoder, xyxy_px scaling, raster norm, NaN NMS
        gm = object.__new__(ONNXGeoModel)
        gm.task = "object-detection"
        gm.tile_size = 64
        gm.overlap = 16
        gm.nms_iou_threshold = 0.5
        gm._model_height = 256
        gm._model_width = 256
        gm.metadata = {
            "has_background_class": True,
            "num_labels": 2,
            "box_format": "xyxy_px",
        }
        # Trailing logit 10.0 is no-object -> foreground probs < 0.01 -> filtered out
        bg_logits = np.array([[[2.0, 1.0, 10.0]]], dtype=np.float32)
        bg_boxes = np.array([[[64.0, 64.0, 128.0, 128.0]]], dtype=np.float32)
        res_bg = gm._process_outputs(
            [bg_logits, bg_boxes],
            original_size=(128, 128),
            box_threshold=0.3,
            model_input_size=(256, 256),
        )
        assert len(res_bg["boxes"]) == 0

        # Foreground detection scales [64, 64, 128, 128] in 256x256 -> [32, 32, 64, 64] in 128x128
        fg_logits = np.array([[[10.0, 1.0, 0.0]]], dtype=np.float32)
        res_fg = gm._process_outputs(
            [fg_logits, bg_boxes],
            original_size=(128, 128),
            box_threshold=0.3,
            model_input_size=(256, 256),
        )
        np.testing.assert_allclose(
            res_fg["boxes"][0], [32.0, 32.0, 64.0, 64.0], atol=1e-5
        )

        # NaN NMS threshold rejected before tiling
        with pytest.raises(ValueError, match="nms_iou_threshold"):
            gm._predict_tiled(
                np.zeros((3, 64, 64), dtype=np.uint8),
                None,
                nms_iou_threshold=float("nan"),
            )

        # Shared raster percentile & welford normalization in _prepare_input
        gm._model_height = None
        gm._model_width = None
        gm.metadata = {
            "normalization": {
                "method": "percentile",
                "p_low": [50.0, 50.0, 50.0],
                "p_high": [150.0, 150.0, 150.0],
            }
        }
        raw_100 = np.full((3, 8, 8), 100.0, dtype=np.float32)
        prep_pct = gm._prepare_input(raw_100)
        np.testing.assert_allclose(prep_pct, 0.5, atol=1e-5)

        gm.metadata = {
            "normalization": {
                "method": "welford",
                "mean": [100.0, 100.0, 100.0],
                "std": [10.0, 10.0, 10.0],
            }
        }
        prep_wf = gm._prepare_input(raw_100)
        np.testing.assert_allclose(prep_wf, 0.0, atol=1e-5)

        # 5. Partial detection gradient accumulation window normalizes by accum_count
        class _ToyDet(nn.Module):
            def __init__(self):
                super().__init__()
                self.w = nn.Parameter(torch.tensor([1.0]))

            def forward(self, images, targets):
                return {"loss": self.w.sum() * 0.1}

        m_ref = _ToyDet()
        opt_ref = torch.optim.SGD(m_ref.parameters(), lr=1.0)
        m_acc = _ToyDet()
        opt_acc = torch.optim.SGD(m_acc.parameters(), lr=1.0)
        one_batch = [([torch.zeros(3, 4, 4)], [{"boxes": torch.zeros(0, 4)}])]
        train_one_epoch(
            m_ref,
            opt_ref,
            one_batch,
            torch.device("cpu"),
            epoch=0,
            verbose=False,
            grad_accum_steps=1,
        )
        train_one_epoch(
            m_acc,
            opt_acc,
            one_batch,
            torch.device("cpu"),
            epoch=0,
            verbose=False,
            grad_accum_steps=4,
        )
        np.testing.assert_allclose(
            m_acc.w.detach().numpy(), m_ref.w.detach().numpy(), atol=1e-6
        )

    def test_round2_integrity_precision_and_callback_pickling(self, tmp_path: Path):
        import pickle

        from geoai import onnx as geoai_onnx
        from geoai.inference import TiledRasterPredictor, stream_predict_geotiff
        from geoai.recognize import (
            ImageDataset,
            _NormalizationModelCheckpoint as RecCkpt,
            predict_images_from_hub,
            push_classifier_to_hub,
        )
        from geoai.timm_regress import _NormalizationModelCheckpoint as RegCkpt
        from geoai.timm_segment import (
            SegmentationDataset,
            _NormalizationModelCheckpoint as SegCkpt,
        )
        from geoai.utils.normalization import (
            apply_normalization,
            compute_raster_normalization_stats,
        )

        # 1. Module-scope checkpoint callbacks are picklable for ddp_spawn
        for cls in (RecCkpt, RegCkpt, SegCkpt):
            cb = cls(
                dirpath=str(tmp_path), normalization_stats={"mean": [0.0], "std": [1.0]}
            )
            restored = pickle.loads(pickle.dumps(cb))
            assert restored._normalization_stats == {"mean": [0.0], "std": [1.0]}

        # 2. Non-finite binary model prediction writes uncertainty_nodata, not 0.0
        in_ok = _write_geotiff(
            tmp_path / "nan_pred_in.tif", np.ones((1, 16, 16), dtype=np.float32)
        )
        unc_nan = str(tmp_path / "nan_pred_unc.tif")

        class NanProbModel(nn.Module):
            def forward(self, x):
                out = torch.full(
                    (x.shape[0], 1, x.shape[2], x.shape[3]),
                    float("nan"),
                    device=x.device,
                )
                out[:, :, :, 8:] = 1.0
                return out

        stream_predict_geotiff(
            model=NanProbModel(),
            input_raster=in_ok,
            output_raster=str(tmp_path / "nan_pred_out.tif"),
            uncertainty_path=unc_nan,
            tile_size=16,
            overlap=0,
            num_classes=1,
            task="binary",
            from_logits=False,
            uncertainty_nodata=-9999.0,
            device="cpu",
            verbose=False,
        )
        with rasterio.open(unc_nan) as src:
            u = src.read(1)
            np.testing.assert_allclose(u[:, :8], -9999.0)
            np.testing.assert_allclose(u[:, 8:], 0.0, atol=1e-6)

        # 3. Colliding checkpoint_path with input_raster or output_raster is rejected
        with pytest.raises(ValueError, match="distinct"):
            stream_predict_geotiff(
                model=_LinearConvModel(1, 1),
                input_raster=in_ok,
                output_raster=str(tmp_path / "c_out.tif"),
                checkpoint_path=in_ok,
                tile_size=16,
                overlap=0,
                num_classes=1,
                device="cpu",
                verbose=False,
            )

        # 4. uint32 precision and NoData mask preserved through custom preprocess_fn
        u32_arr = np.full((1, 16, 16), 1_000_000_000, dtype=np.uint32)
        u32_arr[0, :, 8:] = 1_000_000_001
        u32_arr[0, 0, 0] = 0  # nodata=0
        u32_tif = _write_geotiff(tmp_path / "u32_prec.tif", u32_arr, nodata=0)
        u32_stats = {
            "method": "welford",
            "mean": [1_000_000_000.5],
            "std": [0.5],
        }
        seen_inputs = []

        class CaptureModel(nn.Module):
            def forward(self, x):
                seen_inputs.append(x.detach().cpu().numpy().copy())
                return x

        stream_predict_geotiff(
            model=CaptureModel(),
            input_raster=u32_tif,
            output_raster=str(tmp_path / "u32_prec_out.tif"),
            tile_size=16,
            overlap=0,
            num_classes=1,
            task="regression",
            preprocess_fn=lambda tile: apply_normalization(
                tile, u32_stats, channel_first=True
            ),
            device="cpu",
            verbose=False,
        )
        assert len(seen_inputs) == 1
        inp = seen_inputs[0][0, 0]
        assert inp[0, 0] == pytest.approx(0.0)
        assert inp[2, 2] == pytest.approx(-1.0)
        assert inp[2, 10] == pytest.approx(1.0)

        # 5. Corrupt carry NPZ (missing buf_row0) falls back to overlap replay
        rng = np.random.default_rng(5)
        tall_tif = _write_geotiff(
            tmp_path / "corrupt_carry.tif",
            rng.integers(0, 255, size=(3, 80, 32), dtype=np.uint8),
        )
        clean_c = str(tmp_path / "corrupt_clean.tif")
        res_c = str(tmp_path / "corrupt_res.tif")
        ckpt_c = str(tmp_path / "corrupt.ckpt.json")
        m_lin = _LinearConvModel(3, 2)
        TiledRasterPredictor(
            model=m_lin,
            tile_size=32,
            overlap=8,
            num_classes=2,
            device="cpu",
            verbose=False,
        ).predict(tall_tif, clean_c)

        # Write a corrupt carry NPZ missing buf_row0 after strips 0 and 1 commit.
        # Strip 0 [0,32) does not overlap strip 2 [48,80), so resume replays only
        # strip 1 + runs strip 2 (2 calls) rather than restarting from strip 0 (3 calls).
        class FailStrip2(nn.Module):
            def __init__(self, inner):
                super().__init__()
                self.inner = inner
                self.calls = 0

            def forward(self, x):
                self.calls += 1
                if self.calls == 3:
                    raise RuntimeError("boom")
                return self.inner(x)

        fail_m = FailStrip2(m_lin)
        p_fail = TiledRasterPredictor(
            model=fail_m,
            tile_size=32,
            overlap=8,
            batch_size=1,
            num_classes=2,
            device="cpu",
            verbose=False,
        )
        with pytest.raises(RuntimeError, match="boom"):
            p_fail.predict(tall_tif, res_c, checkpoint_path=ckpt_c, resume=True)
        np.savez(f"{ckpt_c}.carry.npz", wrong_key=np.array([1]))
        calls_before_resume = fail_m.calls
        p_fail.predict(tall_tif, res_c, checkpoint_path=ckpt_c, resume=True)
        assert fail_m.calls - calls_before_resume == 2
        with rasterio.open(clean_c) as sc, rasterio.open(res_c) as sr:
            np.testing.assert_allclose(sr.read(), sc.read(), atol=1e-6)

        # 6. ONNX export leaves box_format unset when omitted & preserves graph on sidecar dir error
        pub_onnx = tmp_path / "rb.onnx"
        pub_onnx.write_bytes(b"old-graph")
        bad_meta_dir = tmp_path / "rb.onnx.json"
        bad_meta_dir.mkdir()
        (bad_meta_dir / "keep.txt").write_text("non-empty", encoding="utf-8")
        fake_onnx = MagicMock()
        with (
            patch.dict(sys.modules, {"onnx": fake_onnx}),
            patch(
                "torch.onnx.export",
                side_effect=lambda m, d, p, **kw: Path(p).write_bytes(b"new-graph"),
            ),
        ):
            with pytest.raises(IsADirectoryError):
                geoai_onnx.export_pytorch_to_onnx(
                    _LinearConvModel(3, 2),
                    str(pub_onnx),
                    input_shape=(1, 3, 16, 16),
                    task="object-detection",
                    verify_parity=False,
                )
        assert pub_onnx.read_bytes() == b"old-graph"

        ok_det = tmp_path / "det_no_fmt.onnx"
        with (
            patch.dict(sys.modules, {"onnx": fake_onnx}),
            patch(
                "torch.onnx.export",
                side_effect=lambda m, d, p, **kw: Path(p).write_bytes(b"det"),
            ),
        ):
            rep_det = geoai_onnx.export_pytorch_to_onnx(
                _LinearConvModel(3, 2),
                str(ok_det),
                input_shape=(1, 3, 16, 16),
                task="object-detection",
                verify_parity=False,
            )
        assert (
            json.loads(Path(rep_det["metadata_path"]).read_text(encoding="utf-8"))[
                "box_format"
            ]
            is None
        )

        # 7. Hub replacement without stats clears stale normalization.json contract
        hub_dir = tmp_path / "hub_replace"
        hub_dir.mkdir()
        (hub_dir / "normalization.json").write_text(
            json.dumps({"method": "welford", "mean": [100.0] * 3, "std": [10.0] * 3}),
            encoding="utf-8",
        )
        bare_ckpt = tmp_path / "bare_dir" / "model.ckpt"
        bare_ckpt.parent.mkdir()
        bare_ckpt.write_bytes(b"ckpt")

        class _FakeApiDel:
            def __init__(self, token=None):
                pass

            def upload_folder(
                self, folder_path, repo_id, commit_message, token, delete_patterns=None
            ):
                import shutil

                if delete_patterns:
                    for pat in delete_patterns:
                        stale = hub_dir / pat
                        if stale.exists():
                            stale.unlink()
                for name in os.listdir(folder_path):
                    shutil.copy2(os.path.join(folder_path, name), hub_dir / name)

        fake_hub = MagicMock()
        fake_hub.HfApi = _FakeApiDel
        fake_hub.create_repo = MagicMock()
        fake_hub.hf_hub_download = lambda repo_id, filename, token=None: str(
            hub_dir / filename
        )
        tiny_m = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(3, 2))
        fake_lit = MagicMock()
        fake_lit.model = tiny_m
        fake_timm = MagicMock()
        fake_timm.create_model.return_value = tiny_m
        captured = {}

        with (
            patch.dict(sys.modules, {"huggingface_hub": fake_hub, "timm": fake_timm}),
            patch(
                "geoai.timm_train.TimmClassifier.load_from_checkpoint",
                return_value=fake_lit,
            ),
            patch(
                "geoai.recognize.predict_images",
                side_effect=lambda **kw: captured.update(kw)
                or {
                    "predictions": np.array([0]),
                    "probabilities": np.array([[1.0, 0.0]]),
                },
            ),
        ):
            push_classifier_to_hub(
                str(bare_ckpt), repo_id="u/r", model_name="resnet18", num_classes=2
            )
            assert not (hub_dir / "normalization.json").exists()
            predict_images_from_hub([tall_tif], repo_id="u/r", image_size=16)
            assert captured["normalization_stats"] is None

        # 8. Source NoData preserved in stats & multi-sentinel datasets
        nd_a = np.full((3, 16, 16), 10.0, dtype=np.float32)
        nd_a[:, 0, 0] = -9999.0
        p_a = _write_geotiff(tmp_path / "nd_a.tif", nd_a, nodata=-9999.0)
        lbl_a = _write_geotiff(
            tmp_path / "lbl_a.tif", np.ones((16, 16), dtype=np.uint8)
        )
        st_a = compute_raster_normalization_stats(p_a, method="welford")
        assert st_a.get("nodata") == pytest.approx(-9999.0)

        # Different sentinels across rasters: global nodata omitted, dataset still masks per raster
        nd_b = np.full((3, 16, 16), 20.0, dtype=np.float32)
        nd_b[:, 0, 0] = -32768.0
        p_b = _write_geotiff(tmp_path / "nd_b.tif", nd_b, nodata=-32768.0)
        st_ab = compute_raster_normalization_stats([p_a, p_b], method="welford")
        assert "nodata" not in st_ab
        seg_ds = SegmentationDataset(
            [p_a, p_b], [lbl_a, lbl_a], normalization_stats=st_ab
        )
        x_a, _ = seg_ds[0]
        x_b, _ = seg_ds[1]
        np.testing.assert_allclose(x_a[:, 0, 0].numpy(), 0.0, atol=1e-6)
        np.testing.assert_allclose(x_b[:, 0, 0].numpy(), 0.0, atol=1e-6)
        cls_ds = ImageDataset(
            [p_a, p_b], [0, 1], image_size=16, normalization_stats=st_ab
        )
        cx_a, _ = cls_ds[0]
        cx_b, _ = cls_ds[1]
        np.testing.assert_allclose(cx_a[:, 0, 0].numpy(), 0.0, atol=1e-6)
        np.testing.assert_allclose(cx_b[:, 0, 0].numpy(), 0.0, atol=1e-6)

    def test_round3_final_regressions(self, tmp_path: Path):
        from geoai import onnx as geoai_onnx
        from geoai.inference import TiledRasterPredictor, stream_predict_geotiff
        from geoai.onnx import ONNXGeoModel
        from geoai.recognize import ImageDataset, push_classifier_to_hub
        from geoai.train import train_one_epoch

        # 1. Non-finite regression prediction without TTA writes uncertainty_nodata
        reg_in = _write_geotiff(
            tmp_path / "r3_reg.tif", np.ones((1, 16, 16), dtype=np.float32)
        )
        reg_unc = str(tmp_path / "r3_reg_unc.tif")

        class NanRegModel(nn.Module):
            def forward(self, x):
                out = torch.ones((x.shape[0], 1, x.shape[2], x.shape[3]))
                out[:, :, :, :8] = float("nan")
                return out

        stream_predict_geotiff(
            model=NanRegModel(),
            input_raster=reg_in,
            output_raster=str(tmp_path / "r3_reg_out.tif"),
            uncertainty_path=reg_unc,
            tile_size=16,
            overlap=0,
            num_classes=1,
            task="regression",
            uncertainty_nodata=-9999.0,
            device="cpu",
            verbose=False,
        )
        with rasterio.open(reg_unc) as src:
            u = src.read(1)
            np.testing.assert_allclose(u[:, :8], -9999.0)
            np.testing.assert_allclose(u[:, 8:], 0.0, atol=1e-6)

        # 2. Invalid checkpoint next_strip (string) falls back to fresh run
        ckpt_bad = tmp_path / "bad_prog.json"
        out_fresh = str(tmp_path / "bad_prog_out.tif")
        stream_predict_geotiff(
            model=_LinearConvModel(1, 1),
            input_raster=reg_in,
            output_raster=out_fresh,
            checkpoint_path=str(ckpt_bad),
            tile_size=16,
            overlap=0,
            num_classes=1,
            task="regression",
            device="cpu",
            verbose=False,
        )
        bad_payload = json.loads(ckpt_bad.read_text(encoding="utf-8"))
        bad_payload["next_strip"] = "invalid"
        ckpt_bad.write_text(json.dumps(bad_payload), encoding="utf-8")
        stream_predict_geotiff(
            model=_LinearConvModel(1, 1),
            input_raster=reg_in,
            output_raster=out_fresh,
            checkpoint_path=str(ckpt_bad),
            resume=True,
            tile_size=16,
            overlap=0,
            num_classes=1,
            task="regression",
            device="cpu",
            verbose=False,
        )
        assert json.loads(ckpt_bad.read_text(encoding="utf-8"))["next_strip"] == 1

        # 3. Carry archive with keep_h=0 when pending overlap is 8 triggers replay
        #    while skipping committed non-overlapping strip 0.
        rng = np.random.default_rng(19)
        ov_tif = _write_geotiff(
            tmp_path / "ov_kh0.tif",
            rng.integers(0, 255, size=(3, 80, 32), dtype=np.uint8),
        )
        ov_clean = str(tmp_path / "ov_clean.tif")
        ov_res = str(tmp_path / "ov_res.tif")
        ov_ckpt = str(tmp_path / "ov.ckpt.json")
        m_lin = _LinearConvModel(3, 2)
        TiledRasterPredictor(
            model=m_lin,
            tile_size=32,
            overlap=8,
            num_classes=2,
            device="cpu",
            verbose=False,
        ).predict(ov_tif, ov_clean)

        class CrashStrip2(nn.Module):
            def __init__(self, inner):
                super().__init__()
                self.inner = inner
                self.calls = 0

            def forward(self, x):
                self.calls += 1
                if self.calls == 3:
                    raise RuntimeError("stop2")
                return self.inner(x)

        ov_m = CrashStrip2(m_lin)
        p_ov = TiledRasterPredictor(
            model=ov_m,
            tile_size=32,
            overlap=8,
            batch_size=1,
            num_classes=2,
            device="cpu",
            verbose=False,
        )
        with pytest.raises(RuntimeError, match="stop2"):
            p_ov.predict(ov_tif, ov_res, checkpoint_path=ov_ckpt, resume=True)
        np.savez(
            f"{ov_ckpt}.carry.npz",
            buf_row0=np.array(48, dtype=np.int64),
            keep_h=np.array(0, dtype=np.int64),
            output_sum=np.zeros((2, 0, 32), dtype=np.float32),
            weight_sum=np.zeros((1, 0, 32), dtype=np.float32),
            nodata_buf=np.zeros((0, 32), dtype=bool),
        )
        ov_calls_before = ov_m.calls
        p_ov.predict(ov_tif, ov_res, checkpoint_path=ov_ckpt, resume=True)
        assert ov_m.calls - ov_calls_before == 2
        with rasterio.open(ov_clean) as sc, rasterio.open(ov_res) as sr:
            np.testing.assert_allclose(sr.read(), sc.read(), atol=1e-6)

        # 4. ONNX: dict detector output ordering, foreground count, bool parity, NaN in 2nd output
        class DictDetModel(nn.Module):
            def forward(self, x):
                return {
                    "pred_boxes": torch.full((x.shape[0], 10, 4), 2.5),
                    "logits": torch.full((x.shape[0], 10, 3), 1.25),
                }

        fake_onnx = MagicMock()
        fake_ort = MagicMock()
        fake_sess = MagicMock()
        fake_in = MagicMock()
        fake_in.name = "pixel_values"
        fake_sess.get_inputs.return_value = [fake_in]
        fake_ort.InferenceSession.return_value = fake_sess

        exported_orders: list[tuple[tuple[int, ...], float, tuple[int, ...], float]] = (
            []
        )

        def _fake_export_det(wrapped_m, dummy_in, out_p, **kw):
            out_tuple = wrapped_m(dummy_in)
            assert isinstance(out_tuple, tuple) and len(out_tuple) == 2
            exported_orders.append(
                (
                    tuple(out_tuple[0].shape),
                    float(out_tuple[0].mean().item()),
                    tuple(out_tuple[1].shape),
                    float(out_tuple[1].mean().item()),
                )
            )
            Path(out_p).write_bytes(b"det")

        # Finite control: verifies exported tuple order (logits, pred_boxes) and parity_ok=True
        fake_sess.run.return_value = [
            np.full((1, 10, 3), 1.25, dtype=np.float32),
            np.full((1, 10, 4), 2.5, dtype=np.float32),
        ]
        with (
            patch.dict(sys.modules, {"onnx": fake_onnx, "onnxruntime": fake_ort}),
            patch("torch.onnx.export", side_effect=_fake_export_det),
        ):
            rep_det_ok = geoai_onnx.export_pytorch_to_onnx(
                DictDetModel(),
                str(tmp_path / "dict_det_ok.onnx"),
                input_shape=(1, 3, 16, 16),
                task="object-detection",
                has_background_class=True,
                verify_parity=True,
            )
        assert rep_det_ok["parity_ok"] is True
        assert exported_orders[-1] == ((1, 10, 3), 1.25, (1, 10, 4), 2.5)

        # NaN in 2nd output (pred_boxes) must fail parity
        fake_sess.run.return_value = [
            np.full((1, 10, 3), 1.25, dtype=np.float32),
            np.full((1, 10, 4), np.nan, dtype=np.float32),
        ]
        with (
            patch.dict(sys.modules, {"onnx": fake_onnx, "onnxruntime": fake_ort}),
            patch("torch.onnx.export", side_effect=_fake_export_det),
        ):
            rep_det = geoai_onnx.export_pytorch_to_onnx(
                DictDetModel(),
                str(tmp_path / "dict_det.onnx"),
                input_shape=(1, 3, 16, 16),
                task="object-detection",
                has_background_class=True,
                verify_parity=True,
            )
        assert rep_det["parity_ok"] is False
        det_meta = json.loads(
            Path(rep_det["metadata_path"]).read_text(encoding="utf-8")
        )
        assert det_meta["num_classes"] == 2
        assert det_meta["num_labels"] == 2

        class BoolModel(nn.Module):
            def forward(self, x):
                return x > 0

        fake_sess.run.side_effect = lambda _out, feeds: [feeds["pixel_values"] > 0]
        with (
            patch.dict(sys.modules, {"onnx": fake_onnx, "onnxruntime": fake_ort}),
            patch(
                "torch.onnx.export",
                side_effect=lambda m, d, p, **kw: Path(p).write_bytes(b"bool"),
            ),
        ):
            rep_bool = geoai_onnx.export_pytorch_to_onnx(
                BoolModel(),
                str(tmp_path / "bool.onnx"),
                input_shape=(1, 1, 8, 8),
                verify_parity=True,
            )
        assert rep_bool["parity_ok"] is True
        assert rep_bool["max_abs_diff"] == pytest.approx(0.0)

        # 5. ONNXGeoModel._prepare_input honors minmax bounds when scale=1.0 is also set
        gm = object.__new__(ONNXGeoModel)
        gm._model_height = None
        gm._model_width = None
        gm.metadata = {
            "rescale_factor": 1.0,
            "normalization": {
                "method": "minmax",
                "mins": [50.0, 50.0, 50.0],
                "maxs": [150.0, 150.0, 150.0],
                "scale": 1.0,
            },
        }
        out_mm = gm._prepare_input(np.full((3, 8, 8), 100, dtype=np.uint8))
        np.testing.assert_allclose(out_mm, 0.5, atol=1e-5)

        # 6. Per-checkpoint explicit None contract beats stale directory normalization.json
        cdir = tmp_path / "per_ckpt_dir"
        cdir.mkdir()
        (cdir / "normalization.json").write_text(
            json.dumps({"method": "welford", "mean": [50.0] * 3, "std": [5.0] * 3}),
            encoding="utf-8",
        )
        new_ckpt = cdir / "new.ckpt"
        new_ckpt.write_bytes(b"new")
        (cdir / "new.ckpt.normalization.json").write_text(
            json.dumps({"normalization_stats": None}), encoding="utf-8"
        )
        hub_out = tmp_path / "hub_per_ckpt"
        hub_out.mkdir()

        class _CaptureApi:
            def __init__(self, token=None):
                pass

            def upload_folder(
                self, folder_path, repo_id, commit_message, token, delete_patterns=None
            ):
                import shutil

                for name in os.listdir(folder_path):
                    shutil.copy2(os.path.join(folder_path, name), hub_out / name)

        fake_hub = MagicMock()
        fake_hub.HfApi = _CaptureApi
        fake_hub.create_repo = MagicMock()
        tiny_m = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(3, 2))
        fake_lit = MagicMock()
        fake_lit.model = tiny_m
        with (
            patch.dict(sys.modules, {"huggingface_hub": fake_hub}),
            patch(
                "geoai.timm_train.TimmClassifier.load_from_checkpoint",
                return_value=fake_lit,
            ),
        ):
            push_classifier_to_hub(
                str(new_ckpt), repo_id="u/r2", model_name="resnet18", num_classes=2
            )
        cfg2 = json.loads((hub_out / "config.json").read_text(encoding="utf-8"))
        assert cfg2["normalization_stats"] is None
        assert not (hub_out / "normalization.json").exists()

        # 7. ImageDataset resize preserves uint32 precision and excludes NoData from interpolation
        u32_small = np.array(
            [
                [
                    [1_000_000_000, 1_000_000_001],
                    [1_000_000_000, 1_000_000_001],
                ]
            ],
            dtype=np.uint32,
        )
        u32_small_tif = _write_geotiff(tmp_path / "u32_2x2.tif", u32_small)
        ds_u32 = ImageDataset(
            [u32_small_tif],
            [0],
            image_size=4,
            in_channels=1,
            normalization_stats={
                "method": "welford",
                "mean": [1_000_000_000.5],
                "std": [0.5],
            },
        )
        t_u32, _ = ds_u32[0]
        assert float(t_u32[0, 0, 0]) == pytest.approx(-1.0, abs=1e-4)
        assert float(t_u32[0, 0, -1]) == pytest.approx(1.0, abs=1e-4)

        nd_2x2 = np.array([[[-9999.0, 100.0], [100.0, 100.0]]], dtype=np.float32)
        nd_2x2_tif = _write_geotiff(tmp_path / "nd_2x2.tif", nd_2x2, nodata=-9999.0)
        ds_nd = ImageDataset(
            [nd_2x2_tif],
            [0],
            image_size=4,
            in_channels=1,
            normalization_stats={"method": "welford", "mean": [100.0], "std": [10.0]},
        )
        t_nd, _ = ds_nd[0]
        np.testing.assert_allclose(t_nd.numpy(), 0.0, atol=1e-5)

        # 8. train_one_epoch with grad_accum_steps=2 and a skipped NaN batch rescales properly
        class _SkipSecondBatchDet(nn.Module):
            def __init__(self):
                super().__init__()
                self.w = nn.Parameter(torch.tensor([1.0]))
                self.step = 0

            def forward(self, images, targets):
                self.step += 1
                if self.step == 2:
                    return {"loss": torch.tensor(float("nan"))}
                return {"loss": self.w.sum() * 0.1}

        m_skip = _SkipSecondBatchDet()
        opt_skip = torch.optim.SGD(m_skip.parameters(), lr=1.0)
        two_batches = [
            ([torch.zeros(3, 4, 4)], [{"boxes": torch.zeros(0, 4)}]),
            ([torch.zeros(3, 4, 4)], [{"boxes": torch.zeros(0, 4)}]),
        ]
        train_one_epoch(
            m_skip,
            opt_skip,
            two_batches,
            torch.device("cpu"),
            epoch=0,
            verbose=False,
            grad_accum_steps=2,
        )
        np.testing.assert_allclose(m_skip.w.detach().numpy(), [0.9], atol=1e-6)

    def test_round4_review_regressions(self, tmp_path: Path):
        """Regression tests covering Round-4 review fixes across inference, ONNX, and training."""
        from types import SimpleNamespace
        from unittest.mock import MagicMock, patch

        import geoai.onnx as geoai_onnx
        from geoai.inference import (
            TiledRasterPredictor,
            rank_uncertain_tiles,
            stream_predict_geotiff,
        )
        from geoai.timm_segment import timm_semantic_segmentation
        from geoai.train import _atomic_torch_save, train_one_epoch

        # 1. Binary TTA +inf logit must become NaN and map to uncertainty_nodata
        class _PosInfBinaryModel(nn.Module):
            def forward(self, x):
                out = torch.zeros((x.shape[0], 1, x.shape[2], x.shape[3]))
                out[:, :, 0, 0] = float("inf")
                return out

        in_inf = _write_geotiff(
            tmp_path / "inf_in.tif", np.ones((3, 16, 16), dtype=np.float32)
        )
        out_inf = str(tmp_path / "inf_out.tif")
        unc_inf = str(tmp_path / "inf_unc.tif")
        stream_predict_geotiff(
            model=_PosInfBinaryModel(),
            input_raster=in_inf,
            output_raster=out_inf,
            uncertainty_path=unc_inf,
            tile_size=16,
            overlap=0,
            num_classes=1,
            task="binary",
            tta=4,
            device="cpu",
            verbose=False,
        )
        with rasterio.open(unc_inf) as su:
            u = su.read(1)
            assert u[0, 0] == pytest.approx(-9999.0)
            assert u[8, 8] == pytest.approx(np.log(2.0), abs=1e-4)

        # 2. Overlapping large finite float32 predictions (including tta=4) do not overflow
        class _HugeFiniteModel(nn.Module):
            def forward(self, x):
                return torch.full(
                    (x.shape[0], 1, x.shape[2], x.shape[3]), 2e38, dtype=torch.float32
                )

        in_huge = _write_geotiff(
            tmp_path / "huge_in.tif", np.ones((3, 32, 32), dtype=np.float32)
        )
        out_huge = str(tmp_path / "huge_out.tif")
        stream_predict_geotiff(
            model=_HugeFiniteModel(),
            input_raster=in_huge,
            output_raster=out_huge,
            tile_size=24,
            overlap=8,
            num_classes=1,
            task="regression",
            tta=4,
            blend_mode="none",
            device="cpu",
            verbose=False,
        )
        with rasterio.open(out_huge) as sh:
            arr_h = sh.read(1)
            assert np.all(np.isfinite(arr_h))
            np.testing.assert_allclose(arr_h, 2e38, rtol=1e-5)

        # 3. Checkpoint invalidates independently on weight change and preprocess closure change
        fp_tif = _write_geotiff(
            tmp_path / "fp_in.tif", np.ones((3, 48, 32), dtype=np.float32)
        )
        fp_out = str(tmp_path / "fp_out.tif")
        fp_ckpt = str(tmp_path / "fp.ckpt.json")
        m_a = _LinearConvModel(3, 1)
        m_b = _LinearConvModel(3, 1)
        with torch.no_grad():
            m_b.conv.weight.add_(1.0)

        def _make_scale_fn(factor: float):
            def _fn(tile):
                return tile.astype(np.float32) * factor

            return _fn

        TiledRasterPredictor(
            model=m_a,
            tile_size=32,
            overlap=0,
            num_classes=1,
            preprocess_fn=_make_scale_fn(1.0),
            device="cpu",
            verbose=False,
        ).predict(fp_tif, fp_out, checkpoint_path=fp_ckpt, resume=False)
        with open(fp_ckpt, "r", encoding="utf-8") as fh:
            ckpt_a = json.load(fh)
        assert ckpt_a["model_fingerprint"]
        assert ckpt_a["preprocess_fingerprint"]
        with rasterio.open(fp_out) as s1:
            out_1 = s1.read()

        # Retry 1: same class and preprocess, only weights changed -> must recompute
        TiledRasterPredictor(
            model=m_b,
            tile_size=32,
            overlap=0,
            num_classes=1,
            preprocess_fn=_make_scale_fn(1.0),
            device="cpu",
            verbose=False,
        ).predict(fp_tif, fp_out, checkpoint_path=fp_ckpt, resume=True)
        with rasterio.open(fp_out) as s2:
            out_2 = s2.read()
        assert not np.allclose(out_2, out_1)

        # Retry 2: same model weights, only preprocess closure factor changed -> must recompute
        TiledRasterPredictor(
            model=m_b,
            tile_size=32,
            overlap=0,
            num_classes=1,
            preprocess_fn=_make_scale_fn(2.0),
            device="cpu",
            verbose=False,
        ).predict(fp_tif, fp_out, checkpoint_path=fp_ckpt, resume=True)
        with rasterio.open(fp_out) as s3:
            out_3 = s3.read()
        assert not np.allclose(out_3, out_2)

        # 4. rank_uncertain_tiles matches float32 nodata (0.1) & preserves CRS on empty result
        nd_f32 = np.full((1, 16, 16), 0.1, dtype=np.float32)
        nd_f32[0, :8, :8] = 0.5
        nd_f32_tif = _write_geotiff(
            tmp_path / "rank_f32.tif", nd_f32, nodata=0.1, crs="EPSG:4326"
        )
        ranked = rank_uncertain_tiles(
            nd_f32_tif, tile_size=8, stride=8, as_geodataframe=True
        )
        assert len(ranked) == 1
        assert float(ranked.iloc[0]["score"]) == pytest.approx(0.5, abs=1e-6)
        empty_gdf = rank_uncertain_tiles(
            nd_f32_tif, tile_size=8, stride=8, top_k=0, as_geodataframe=True
        )
        assert len(empty_gdf) == 0
        assert empty_gdf.crs is not None

        # 5. ONNX: percentile-before-zscore, squeezed 3D regression num_classes=1, int64 > 2**53 parity,
        #    recursive external_data rewrite + checker, multi-band + scale + NoData in _prepare_input
        norm_both = geoai_onnx._normalize_export_metadata_norm(
            {"mean": [1.0], "std": [2.0], "p_low": [0.0], "p_high": [10.0]}
        )
        assert norm_both["method"] == "percentile"

        class _Reg3DModel(nn.Module):
            def forward(self, x):
                return x[:, 0, :, :]

        class _Int64Model(nn.Module):
            def forward(self, x):
                return torch.full((1, 2), (1 << 53), dtype=torch.int64)

        fake_onnx = MagicMock()
        fake_ort = MagicMock()
        fake_sess = MagicMock()
        fake_in = MagicMock()
        fake_in.name = "pixel_values"
        fake_sess.get_inputs.return_value = [fake_in]
        fake_ort.InferenceSession.return_value = fake_sess
        fake_sess.run.return_value = [np.zeros((1, 16, 16), dtype=np.float32)]
        with (
            patch.dict(sys.modules, {"onnx": fake_onnx, "onnxruntime": fake_ort}),
            patch(
                "torch.onnx.export",
                side_effect=lambda m, d, p, **kw: Path(p).write_bytes(b"reg3d"),
            ),
        ):
            rep_reg = geoai_onnx.export_pytorch_to_onnx(
                _Reg3DModel(),
                str(tmp_path / "reg3d.onnx"),
                input_shape=(1, 3, 16, 16),
                task="regression",
                verify_parity=False,
            )
        reg_meta = json.loads(
            Path(rep_reg["metadata_path"]).read_text(encoding="utf-8")
        )
        assert reg_meta["num_classes"] == 1

        fake_sess.run.return_value = [np.full((1, 2), (1 << 53) + 1, dtype=np.int64)]
        with (
            patch.dict(sys.modules, {"onnx": fake_onnx, "onnxruntime": fake_ort}),
            patch(
                "torch.onnx.export",
                side_effect=lambda m, d, p, **kw: Path(p).write_bytes(b"int64"),
            ),
        ):
            rep_i64 = geoai_onnx.export_pytorch_to_onnx(
                _Int64Model(),
                str(tmp_path / "i64.onnx"),
                input_shape=(1, 3, 4, 4),
                verify_parity=True,
                parity_atol=1e-4,
            )
        assert rep_i64["parity_ok"] is False
        assert rep_i64["max_abs_diff"] == pytest.approx(1.0)

        # Recursive external_data rewrite on Constant node attr.t + nested subgraph
        ext_entry_const = SimpleNamespace(key="location", value="weights.data")
        ext_entry_sub = SimpleNamespace(key="location", value="weights.data")
        sub_init = SimpleNamespace(external_data=[ext_entry_sub])
        sub_graph = SimpleNamespace(initializer=[sub_init], node=[])
        const_attr = SimpleNamespace(
            t=SimpleNamespace(external_data=[ext_entry_const]),
            tensors=[],
            g=sub_graph,
            graphs=[],
        )
        fake_proto = SimpleNamespace(
            graph=SimpleNamespace(
                initializer=[],
                node=[SimpleNamespace(attribute=[const_attr])],
            )
        )
        fake_onnx.load.return_value = fake_proto
        fake_onnx.checker.check_model.reset_mock()

        def _export_with_ext(m, d, p, **kw):
            Path(p).write_bytes(b"graph")
            (Path(p).parent / "weights.data").write_bytes(b"w")

        with (
            patch.dict(sys.modules, {"onnx": fake_onnx, "onnxruntime": fake_ort}),
            patch("torch.onnx.export", side_effect=_export_with_ext),
        ):
            geoai_onnx.export_pytorch_to_onnx(
                _Reg3DModel(),
                str(tmp_path / "ext_rec.onnx"),
                input_shape=(1, 3, 8, 8),
                verify_parity=False,
            )
        assert ext_entry_const.value == "ext_rec.onnx.ext_weights.data"
        assert ext_entry_sub.value == "ext_rec.onnx.ext_weights.data"
        assert fake_onnx.checker.check_model.call_count >= 2

        # ONNXGeoModel._prepare_input: 4-band zscore+scale, 4-band without norm, GeoTIFF NoData
        stub = object.__new__(geoai_onnx.ONNXGeoModel)
        stub._model_height = 4
        stub._model_width = 4
        stub.input_shape = [1, 4, 4, 4]
        stub.metadata = {
            "in_channels": 4,
            "normalization": {
                "method": "zscore",
                "mean": [0.1, 0.2, 0.3, 0.4],
                "std": [0.1, 0.1, 0.1, 0.1],
                "scale": 1.0 / 10000.0,
            },
        }
        arr4 = np.full((4, 2, 2), 2000.0, dtype=np.float32)
        arr4[:, 0, 0] = -9999.0
        nd4 = np.zeros((4, 2, 2), dtype=bool)
        nd4[:, 0, 0] = True
        prep4 = stub._prepare_input(arr4, nodata_mask=nd4)
        assert prep4.shape == (1, 4, 4, 4)
        # Valid band 0: (2000/10000 - 0.1)/0.1 = 1.0; validity-weighted resize keeps valid pixels at 1.0
        assert float(prep4[0, 0, -1, -1]) == pytest.approx(1.0, abs=1e-4)
        assert float(prep4[0, 0, 0, 0]) == pytest.approx(0.0, abs=1e-4)

        stub_no_norm = object.__new__(geoai_onnx.ONNXGeoModel)
        stub_no_norm._model_height = 2
        stub_no_norm._model_width = 2
        stub_no_norm.input_shape = [1, 4, 2, 2]
        stub_no_norm.metadata = {"in_channels": 4}
        prep4_raw = stub_no_norm._prepare_input(
            np.ones((4, 2, 2), dtype=np.float32) * 5.0
        )
        assert prep4_raw.shape == (1, 4, 2, 2)
        np.testing.assert_allclose(prep4_raw, 5.0, atol=1e-6)

        # 6. timm_semantic_segmentation honors per-checkpoint normalization contract
        seg_tif = _write_geotiff(
            tmp_path / "seg_norm.tif",
            np.full((4, 8, 8), 2000.0, dtype=np.float32),
        )
        seg_ckpt = tmp_path / "seg_model.pth"
        seen_inputs: list[np.ndarray] = []

        class _CaptureSegModel(nn.Module):
            def forward(self, x):
                seen_inputs.append(x.detach().cpu().numpy().copy())
                return torch.zeros((x.shape[0], 2, x.shape[2], x.shape[3]))

        torch.save(_CaptureSegModel().state_dict(), seg_ckpt)
        (tmp_path / "seg_model.pth.normalization.json").write_text(
            json.dumps(
                {
                    "normalization_stats": {
                        "method": "welford",
                        "mean": [1000.0, 1000.0, 1000.0, 1000.0],
                        "std": [500.0, 500.0, 500.0, 500.0],
                    }
                }
            ),
            encoding="utf-8",
        )
        with patch("timm.create_model", return_value=_CaptureSegModel()):
            timm_semantic_segmentation(
                input_path=seg_tif,
                output_path=str(tmp_path / "seg_out.tif"),
                model_path=str(seg_ckpt),
                num_channels=4,
                num_classes=2,
                window_size=16,
                overlap=0,
                device="cpu",
                quiet=True,
                use_timm_model=True,
            )
        assert len(seen_inputs) == 1
        # Valid 8x8 region normalized to (2000-1000)/500 = 2.0; padded region stays 0.0
        np.testing.assert_allclose(seen_inputs[0][0, :, :8, :8], 2.0, atol=1e-5)
        np.testing.assert_allclose(seen_inputs[0][0, :, 8:, :], 0.0, atol=1e-5)

        # 7. train_one_epoch supports IterableDataset without __len__, and _atomic_torch_save preserves old file on error
        class _NoLenLoader:
            def __iter__(self):
                for _ in range(3):
                    yield (
                        [torch.zeros(3, 4, 4)],
                        [{"boxes": torch.zeros(0, 4)}],
                    )

        class _SimpleDet(nn.Module):
            def __init__(self):
                super().__init__()
                self.w = nn.Parameter(torch.tensor([1.0]))

            def forward(self, images, targets):
                return {"loss": self.w.sum() * 0.1}

        m_iter = _SimpleDet()
        opt_iter = torch.optim.SGD(m_iter.parameters(), lr=1.0)
        avg_l = train_one_epoch(
            m_iter,
            opt_iter,
            _NoLenLoader(),
            torch.device("cpu"),
            epoch=0,
            verbose=False,
            grad_accum_steps=2,
        )
        assert np.isfinite(avg_l)
        # 2 optimizer steps: 2 batches + 1 flushed remainder batch -> w = 1.0 - 0.1 - 0.1 = 0.8
        np.testing.assert_allclose(m_iter.w.detach().numpy(), [0.8], atol=1e-6)

        ckpt_atomic = tmp_path / "last_checkpoint.pth"
        torch.save({"epoch": 1}, ckpt_atomic)

        def _partial_fail_save(_obj, path, *args, **kwargs):
            Path(path).write_bytes(b"corrupt-partial")
            raise OSError("disk full")

        with (
            patch("torch.save", side_effect=_partial_fail_save),
            pytest.raises(OSError, match="disk full"),
        ):
            _atomic_torch_save({"epoch": 2}, str(ckpt_atomic))
        assert torch.load(ckpt_atomic, weights_only=True)["epoch"] == 1

        # 8. Round-5 regressions: sparse buffer fingerprint, lazy module without checkpoint,
        #    zero-weight NaN exclusion, ESRGAN nb inference, auto-sidecar scale ignored,
        #    and train_semantic_epoch with underestimated len(data_loader).
        from geoai.inference import _fingerprint_model
        from geoai.train import train_semantic_one_epoch

        class _SparseBufModel(nn.Module):
            def __init__(self):
                super().__init__()
                idx = torch.tensor([[0, 1], [1, 0]], dtype=torch.long)
                vals = torch.tensor([1.0, 2.0], dtype=torch.float32)
                self.register_buffer("sp", torch.sparse_coo_tensor(idx, vals, (2, 2)))

            def forward(self, x):
                return x[:, :1]

        assert len(_fingerprint_model(_SparseBufModel())) == 64

        lazy_m = nn.LazyConv2d(1, kernel_size=1)
        out_lazy = str(tmp_path / "lazy_out.tif")
        stream_predict_geotiff(
            model=lazy_m,
            input_raster=in_inf,
            output_raster=out_lazy,
            tile_size=16,
            overlap=0,
            num_classes=1,
            device="cpu",
            verbose=False,
        )
        assert os.path.isfile(out_lazy)

        # Zero-weight NaN at left tile edge (col 31) must not poison right tile prediction
        class _LeftEdgeNaN(nn.Module):
            def forward(self, x):
                out = torch.ones((x.shape[0], 1, x.shape[2], x.shape[3]))
                for b in range(x.shape[0]):
                    if float(x[b, 0, 0, 0].item()) < 0.5:
                        out[b, :, :, -1] = float("nan")
                return out

        zw_arr = np.zeros((3, 32, 48), dtype=np.float32)
        zw_arr[:, :, 16:] = 1.0
        zw_tif = _write_geotiff(tmp_path / "zw.tif", zw_arr)
        zw_out = str(tmp_path / "zw_out.tif")
        stream_predict_geotiff(
            model=_LeftEdgeNaN(),
            input_raster=zw_tif,
            output_raster=zw_out,
            tile_size=32,
            overlap=8,
            num_classes=1,
            task="regression",
            blend_mode="linear",
            device="cpu",
            verbose=False,
        )
        with rasterio.open(zw_out) as sz:
            z_pred = sz.read(1)
            assert np.all(np.isfinite(z_pred))
            np.testing.assert_allclose(z_pred[:, 31], 1.0, atol=1e-5)

        # train_semantic_epoch handles IterableDataset yielding more batches than len(loader)
        class _OverYieldingLoader:
            def __len__(self):
                return 3

            def __iter__(self):
                for _ in range(4):
                    yield torch.ones((1, 2, 4, 4)), torch.zeros(
                        (1, 4, 4), dtype=torch.long
                    )

        m_sem = nn.Conv2d(2, 2, kernel_size=1)
        opt_sem = torch.optim.SGD(m_sem.parameters(), lr=0.01)
        avg_sem = train_semantic_one_epoch(
            m_sem,
            opt_sem,
            _OverYieldingLoader(),
            torch.device("cpu"),
            epoch=0,
            criterion=nn.CrossEntropyLoss(),
            verbose=False,
            grad_accum_steps=1,
        )
        assert np.isfinite(avg_sem)

        # Auto-loaded training sidecar ignores informational scale while explicit export honors it
        from geoai.esrgan import ESRGANGenerator

        esr_ckpt = tmp_path / "esr_2blk.pth"
        torch.save(ESRGANGenerator(in_nc=1, out_nc=1, nb=2).state_dict(), esr_ckpt)
        (tmp_path / "normalization.json").write_text(
            json.dumps(
                {"method": "welford", "mean": [80.0], "std": [10.0], "scale": 0.01}
            ),
            encoding="utf-8",
        )
        with (
            patch.dict(sys.modules, {"onnx": fake_onnx, "onnxruntime": fake_ort}),
            patch(
                "torch.onnx.export",
                side_effect=lambda m, d, p, **kw: Path(p).write_bytes(b"esr"),
            ),
        ):
            rep_esr = geoai_onnx.export_pytorch_to_onnx(
                str(esr_ckpt),
                str(tmp_path / "esr_2blk.onnx"),
                input_shape=(1, 1, 8, 8),
                task="super_resolution",
                verify_parity=False,
            )
        esr_meta = json.loads(
            Path(rep_esr["metadata_path"]).read_text(encoding="utf-8")
        )
        assert "rescale_factor" not in esr_meta
        assert "scale" not in (esr_meta.get("normalization") or {})
