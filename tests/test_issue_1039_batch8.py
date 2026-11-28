#!/usr/bin/env python
"""Comprehensive unit tests for Issue #1039 Batch 8.

Covers:
1. Unified Geo-Foundation Model Adapters & LoRA FoundationSegmenter
2. Spatial-Embedding Search (GeoEmbeddingIndex)
3. Multi-Temporal Embedding Change Detection (embedding_change_detection)
4. Paired T1/T2 VLM Change Analysis (VLLMGeo.compare)
"""

import base64
import io
import json
import os
import tempfile
import unittest
from unittest.mock import MagicMock, patch

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
import torch
import torch.nn as nn
from PIL import Image
from rasterio.transform import from_bounds
from shapely.geometry import Point, box

# ===========================================================================
# Helpers
# ===========================================================================


class _DummyConvLinearBackbone(nn.Module):
    """Lightweight offline backbone with conv stem and linear projection."""

    def __init__(self, in_channels: int = 3, embed_dim: int = 32, patch_size: int = 8):
        super().__init__()
        self.embed_dim = embed_dim
        self.patch_size = patch_size
        self.stem = nn.Conv2d(
            in_channels, embed_dim, kernel_size=patch_size, stride=patch_size
        )
        self.qkv = nn.Linear(embed_dim, embed_dim)
        self.proj = nn.Linear(embed_dim, embed_dim)

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.stem(x)  # (B, D, H', W')
        b, d, h, w = feat.shape
        tokens = feat.flatten(2).transpose(1, 2)  # (B, N, D)
        tokens = self.proj(torch.relu(self.qkv(tokens)))
        return tokens.transpose(1, 2).reshape(b, d, h, w)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.forward_features(x)


class _DummyDINOv3Backbone(nn.Module):
    """Mock DINOv3 ViT supporting get_intermediate_layers."""

    def __init__(self, embed_dim: int = 24, patch_size: int = 8):
        super().__init__()
        self.embed_dim = embed_dim
        self.patch_size = patch_size
        self.conv = nn.Conv2d(3, embed_dim, kernel_size=patch_size, stride=patch_size)
        self.qkv = nn.Linear(embed_dim, embed_dim)

    def get_intermediate_layers(
        self, x: torch.Tensor, n: int = 1, reshape: bool = True
    ):
        feat = self.conv(x)
        b, d, h, w = feat.shape
        tokens = self.qkv(feat.flatten(2).transpose(1, 2))
        if reshape:
            return [tokens.transpose(1, 2).reshape(b, d, h, w)]
        return [tokens]


class _DummyPrithviEncoder(nn.Module):
    """Mock Prithvi 3D encoder returning (tokens_with_cls, mask, ids_restore)."""

    def __init__(
        self,
        in_chans: int = 6,
        embed_dim: int = 16,
        patch_size: int = 8,
        num_frames: int = 1,
    ):
        super().__init__()
        self.in_chans = in_chans
        self.embed_dim = embed_dim
        self.patch_size = (1, patch_size, patch_size)
        self.num_frames = num_frames
        self.proj = nn.Conv3d(
            in_chans,
            embed_dim,
            kernel_size=(1, patch_size, patch_size),
            stride=(1, patch_size, patch_size),
        )
        self.qkv = nn.Linear(embed_dim, embed_dim)

    def forward(self, x: torch.Tensor, mask_ratio: float = 0.0):
        # x: (B, C, T, H, W)
        feat = self.proj(x)  # (B, D, T, H', W')
        tokens = feat.flatten(2).transpose(1, 2)  # (B, T*H'*W', D)
        tokens = self.qkv(tokens)
        cls_tok = torch.zeros(x.shape[0], 1, self.embed_dim, device=x.device)
        out = torch.cat([cls_tok, tokens], dim=1)
        return out, None, None


class _DummyUniverSatModel(nn.Module):
    """Mock UniverSat multi-modal encoder exposing .encode(batch, ...)."""

    def __init__(self, embed_dim: int = 20, in_channels: int = 4, patch_size: int = 8):
        super().__init__()
        self.embed_dim = embed_dim
        self.patch_size = patch_size
        self.conv = nn.Conv2d(
            in_channels, embed_dim, kernel_size=patch_size, stride=patch_size
        )

    def encode(self, batch, patch_size=40.0, output_grid=None):
        tensor = next(v for k, v in batch.items() if not str(k).endswith("_dates"))
        if tensor.ndim == 5:
            tensor = tensor[:, 0]
        feat = self.conv(tensor)  # (B, D, H', W')
        # Return token sequence (B, N, D) to exercise spatial reshaping
        return feat.flatten(2).transpose(1, 2)


def _write_embedding_geotiff(
    path: str,
    array: np.ndarray,
    bounds=(-122.5, 37.7, -122.4, 37.8),
    crs="EPSG:4326",
    nodata=None,
) -> str:
    """Write a (D, H, W) float32 GeoTIFF for tests."""
    bands, height, width = array.shape
    transform = from_bounds(*bounds, width, height)
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        height=height,
        width=width,
        count=bands,
        dtype=str(array.dtype),
        crs=crs,
        transform=transform,
        nodata=nodata,
    ) as dst:
        dst.write(array)
    return path


def _mock_vllm_response(content: str) -> MagicMock:
    resp = MagicMock()
    resp.raise_for_status.return_value = None
    resp.json.return_value = {"choices": [{"message": {"content": content}}]}
    return resp


# ===========================================================================
# 1. Unified Geo-Foundation Model Adapters & FoundationSegmenter
# ===========================================================================


class TestFoundationBackboneAdapters(unittest.TestCase):
    """Tests for GeoFoundationBackbone, native adapters, and FoundationSegmenter."""

    def test_timm_adapter_with_custom_module(self):
        from geoai.foundation_models import (
            GeoFoundationBackbone,
            TimmBackboneAdapter,
        )

        raw = _DummyConvLinearBackbone(in_channels=3, embed_dim=32, patch_size=8)
        adapter = TimmBackboneAdapter(
            model_name="dummy_backbone", model=raw, in_channels=3
        )
        self.assertIsInstance(adapter, GeoFoundationBackbone)
        self.assertEqual(adapter.embed_dim, 32)
        self.assertEqual(adapter.patch_size, 8)
        self.assertEqual(adapter.in_channels, 3)
        self.assertEqual(adapter.model_name, "dummy_backbone")

        x = torch.randn(2, 3, 32, 32)
        feats = adapter.extract_features(x)
        self.assertEqual(tuple(feats.shape), (2, 32, 4, 4))
        self.assertTrue(torch.allclose(feats, adapter(x)))

        adapter.freeze()
        self.assertEqual(adapter.num_parameters(trainable_only=True), 0)
        adapter.unfreeze()
        self.assertEqual(
            adapter.num_parameters(trainable_only=True),
            adapter.num_parameters(trainable_only=False),
        )

    def test_timm_adapter_offline_real_timm_backbone(self):
        from geoai.foundation_models import load_foundation_model, TimmBackboneAdapter

        adapter = load_foundation_model(
            "resnet18", backend="timm", pretrained=False, in_channels=4
        )
        self.assertIsInstance(adapter, TimmBackboneAdapter)
        self.assertEqual(adapter.in_channels, 4)
        self.assertEqual(adapter.embed_dim, 512)
        x = torch.randn(1, 4, 64, 64)
        out = adapter(x)
        self.assertEqual(out.ndim, 4)
        self.assertEqual(out.shape[0], 1)
        self.assertEqual(out.shape[1], 512)

        prefixed = load_foundation_model("timm:resnet18", pretrained=False)
        self.assertIsInstance(prefixed, TimmBackboneAdapter)

    def test_dinov3_backbone_adapter_mocked(self):
        from geoai.foundation_models import DINOv3BackboneAdapter

        raw = _DummyDINOv3Backbone(embed_dim=24, patch_size=8)
        adapter = DINOv3BackboneAdapter(model_name="dinov3_mock", model=raw)
        self.assertEqual(adapter.embed_dim, 24)
        self.assertEqual(adapter.patch_size, 8)

        x = torch.randn(2, 3, 32, 40)
        feats = adapter.extract_features(x)
        self.assertEqual(tuple(feats.shape), (2, 24, 4, 5))

    def test_prithvi_backbone_adapter_4d_and_5d(self):
        from geoai.foundation_models import PrithviBackboneAdapter

        encoder = _DummyPrithviEncoder(in_chans=6, embed_dim=16, patch_size=8)
        mock_processor = MagicMock()
        mock_processor.model = MagicMock(encoder=encoder)
        mock_processor.model_name = "Prithvi-EO-2.0-mock"

        adapter = PrithviBackboneAdapter(processor=mock_processor)
        self.assertEqual(adapter.embed_dim, 16)
        self.assertEqual(adapter.patch_size, 8)
        self.assertEqual(adapter.in_channels, 6)
        self.assertEqual(adapter.model_name, "Prithvi-EO-2.0-mock")

        x4 = torch.randn(2, 6, 32, 32)
        feats4 = adapter.extract_features(x4)
        self.assertEqual(tuple(feats4.shape), (2, 16, 4, 4))

        x5 = torch.randn(2, 6, 3, 32, 32)
        feats5 = adapter.extract_features(x5)
        self.assertEqual(tuple(feats5.shape), (2, 16, 4, 4))

    def test_universat_backbone_adapter_tensor_and_dict(self):
        from geoai.foundation_models import UniverSatBackboneAdapter

        raw = _DummyUniverSatModel(embed_dim=20, in_channels=4, patch_size=8)
        adapter = UniverSatBackboneAdapter(
            model_name="universat_mock",
            model=raw,
            modality="s2",
            in_channels=4,
            embed_dim=20,
            patch_size=8,
        )
        x = torch.randn(2, 4, 32, 32)
        feats = adapter.extract_features(x)
        self.assertEqual(tuple(feats.shape), (2, 20, 4, 4))

        feats_dict = adapter.extract_features({"s2": x})
        self.assertEqual(tuple(feats_dict.shape), (2, 20, 4, 4))

    def test_terratorch_adapter_missing_package_raises_clear_import_error(self):
        from geoai.foundation_models import TerraTorchBackboneAdapter

        with patch(
            "geoai.foundation_models.check_terratorch_available", return_value=False
        ):
            with self.assertRaises(ImportError) as ctx:
                TerraTorchBackboneAdapter(model_name="prithvi-eo-2.0-300m")
        self.assertIn("terratorch", str(ctx.exception).lower())

    def test_terratorch_adapter_mocked_registry_build(self):
        from geoai.foundation_models import (
            TerraTorchBackboneAdapter,
            load_foundation_model,
        )

        class _FakeTerraTorchModel(nn.Module):
            def __init__(self):
                super().__init__()
                self.out_channels = [16, 32]
                self.c1 = nn.Conv2d(6, 16, kernel_size=4, stride=4)
                self.c2 = nn.Conv2d(16, 32, kernel_size=2, stride=2)

            def forward(self, x):
                f1 = self.c1(x)
                f2 = self.c2(f1)
                return [f1, f2]

        mock_registry = MagicMock()
        mock_registry.build.return_value = _FakeTerraTorchModel()

        with patch(
            "geoai.foundation_models.check_terratorch_available", return_value=True
        ):
            with patch.dict(
                "sys.modules",
                {
                    "terratorch": MagicMock(),
                    "terratorch.models": MagicMock(),
                    "terratorch.models.backbones": MagicMock(),
                    "terratorch.models.backbones.registry": MagicMock(
                        BACKBONE_REGISTRY=mock_registry
                    ),
                },
            ):
                adapter = load_foundation_model(
                    "prithvi-eo-2.0-300m", pretrained=False, wrap=True
                )
        self.assertIsInstance(adapter, TerraTorchBackboneAdapter)
        self.assertEqual(adapter.embed_dim, 32)
        out = adapter(torch.randn(1, 6, 32, 32))
        self.assertEqual(tuple(out.shape), (1, 32, 4, 4))

    def test_foundation_segmenter_heads_lora_and_checkpoint_roundtrip(self):
        from geoai.foundation_models import (
            FoundationSegmenter,
            LoRALinear,
            TimmBackboneAdapter,
        )

        for head_type in ("linear", "conv", "fpn"):
            raw = _DummyConvLinearBackbone(in_channels=3, embed_dim=32, patch_size=8)
            backbone = TimmBackboneAdapter(model_name="dummy", model=raw, in_channels=3)
            seg = FoundationSegmenter(
                backbone=backbone,
                num_classes=5,
                head_type=head_type,
                hidden_dim=16,
                use_lora=True,
                lora_rank=4,
                lora_alpha=8.0,
            )

            # Verify LoRA replaced linear projection layers and froze base params
            self.assertGreaterEqual(seg.num_lora_layers, 2)
            lora_modules = [
                m for m in seg.backbone.modules() if isinstance(m, LoRALinear)
            ]
            self.assertEqual(len(lora_modules), seg.num_lora_layers)

            for name, param in seg.backbone.named_parameters():
                if ".lora_A" in name or ".lora_B" in name:
                    self.assertTrue(param.requires_grad, f"{name} should be trainable")
                else:
                    self.assertFalse(param.requires_grad, f"{name} should be frozen")

            total_backbone_params = sum(p.numel() for p in seg.backbone.parameters())
            trainable_backbone_params = sum(
                p.numel() for p in seg.backbone.parameters() if p.requires_grad
            )
            self.assertGreater(trainable_backbone_params, 0)
            self.assertLess(trainable_backbone_params, total_backbone_params)

            x = torch.randn(2, 3, 40, 48)
            logits = seg(x)
            self.assertEqual(tuple(logits.shape), (2, 5, 40, 48))

        # Test save_lora_weights / load_lora_weights round-trip
        torch.manual_seed(0)
        raw1 = _DummyConvLinearBackbone(in_channels=3, embed_dim=32, patch_size=8)
        seg1 = FoundationSegmenter(
            backbone=TimmBackboneAdapter(model_name="dummy", model=raw1),
            num_classes=3,
            head_type="conv",
            hidden_dim=16,
            use_lora=True,
            lora_rank=4,
        )
        # Mutate LoRA weights so lora_B is non-zero
        with torch.no_grad():
            for name, param in seg1.named_parameters():
                if ".lora_A" in name or ".lora_B" in name:
                    param.fill_(0.25)

        raw2 = _DummyConvLinearBackbone(in_channels=3, embed_dim=32, patch_size=8)
        raw2.load_state_dict(
            {
                k.replace(".original.", "."): v
                for k, v in seg1.backbone.backbone.state_dict().items()
                if ".lora_" not in k
            }
        )
        seg2 = FoundationSegmenter(
            backbone=TimmBackboneAdapter(model_name="dummy", model=raw2),
            num_classes=3,
            head_type="conv",
            hidden_dim=16,
            use_lora=True,
            lora_rank=4,
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            ckpt = os.path.join(tmpdir, "lora_weights.pt")
            seg1.save_lora_weights(ckpt, include_decoder=True)
            self.assertTrue(os.path.exists(ckpt))

            load_info = seg2.load_lora_weights(ckpt, strict=True)
            self.assertEqual(load_info["missing_keys"], [])
            self.assertEqual(load_info["unexpected_keys"], [])

            seg1.eval()
            seg2.eval()
            sample = torch.randn(1, 3, 32, 32)
            with torch.no_grad():
                self.assertTrue(torch.allclose(seg1(sample), seg2(sample), atol=1e-5))


# ===========================================================================
# 2. Spatial-Embedding Search (GeoEmbeddingIndex)
# ===========================================================================


class TestGeoEmbeddingIndex(unittest.TestCase):
    """Tests for GeoEmbeddingIndex spatial + semantic retrieval and persistence."""

    def _build_sample_index(self, backend="numpy"):
        from geoai.embeddings import GeoEmbeddingIndex

        embeddings = np.array(
            [
                [1.0, 0.0, 0.0, 0.0],
                [0.9, 0.1, 0.0, 0.0],
                [0.0, 1.0, 0.0, 0.0],
                [0.0, 0.0, 1.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ],
            dtype=np.float32,
        )
        geometries = [
            Point(-122.4, 37.8),
            Point(-122.3, 37.75),
            Point(-122.2, 37.7),
            Point(-74.0, 40.7),
            Point(-73.9, 40.75),
        ]
        ids = ["sf_forest", "sf_park", "sf_water", "ny_urban", "ny_port"]
        metadata = pd.DataFrame(
            {
                "region": ["sf", "sf", "sf", "ny", "ny"],
                "landcover": ["forest", "forest", "water", "urban", "water"],
                "year": [2022, 2024, 2024, 2023, 2024],
            }
        )
        return GeoEmbeddingIndex(
            embeddings=embeddings,
            geometries=geometries,
            ids=ids,
            metadata=metadata,
            crs="EPSG:4326",
            normalize=True,
            backend=backend,
        )

    def test_add_cosine_and_l2_search(self):
        idx = self._build_sample_index(backend="numpy")
        self.assertEqual(len(idx), 5)
        self.assertEqual(idx.dim, 4)

        res_cos = idx.search(np.array([1.0, 0.0, 0.0, 0.0]), top_k=3, metric="cosine")
        self.assertIsInstance(res_cos, gpd.GeoDataFrame)
        self.assertEqual(len(res_cos), 3)
        self.assertEqual(list(res_cos["id"][:2]), ["sf_forest", "sf_park"])
        self.assertAlmostEqual(float(res_cos["score"].iloc[0]), 1.0, places=5)
        self.assertAlmostEqual(float(res_cos["distance"].iloc[0]), 0.0, places=5)

        res_l2 = idx.search(np.array([0.0, 0.0, 1.0, 0.0]), top_k=2, metric="l2")
        self.assertEqual(res_l2["id"].iloc[0], "ny_urban")
        self.assertAlmostEqual(float(res_l2["distance"].iloc[0]), 0.0, places=5)

    def test_spatial_bbox_polygon_and_metadata_filters(self):
        idx = self._build_sample_index(backend="numpy")

        # Bbox restricted to NY region
        res_ny = idx.search(
            np.array([1.0, 0.0, 0.0, 0.0]),
            top_k=5,
            bbox=(-74.5, 40.0, -73.5, 41.0),
        )
        self.assertEqual(set(res_ny["region"]), {"ny"})
        self.assertEqual(len(res_ny), 2)

        # Polygon filter around SF (passed in EPSG:3857 to test CRS alignment)
        sf_poly_4326 = box(-122.5, 37.65, -122.15, 37.85)
        sf_poly_3857 = (
            gpd.GeoSeries([sf_poly_4326], crs="EPSG:4326").to_crs("EPSG:3857").iloc[0]
        )
        res_sf = idx.search(
            np.array([0.0, 1.0, 0.0, 0.0]),
            top_k=5,
            geometry=sf_poly_3857,
            crs="EPSG:3857",
        )
        self.assertEqual(set(res_sf["region"]), {"sf"})
        self.assertEqual(res_sf["id"].iloc[0], "sf_water")

        # Metadata filters: query string, dict, callable
        res_str = idx.search(
            np.array([1.0, 0.0, 0.0, 0.0]),
            top_k=5,
            filter_expr="landcover == 'forest' and year >= 2024",
        )
        self.assertEqual(list(res_str["id"]), ["sf_park"])

        res_dict = idx.search(
            np.array([0.0, 0.0, 0.0, 1.0]),
            top_k=5,
            filter_expr={"landcover": "water"},
        )
        self.assertEqual(set(res_dict["id"]), {"sf_water", "ny_port"})
        self.assertEqual(res_dict["id"].iloc[0], "ny_port")

        res_fn = idx.search(
            np.array([1.0, 0.0, 0.0, 0.0]),
            top_k=5,
            filter_expr=lambda df: df["year"] == 2022,
        )
        self.assertEqual(list(res_fn["id"]), ["sf_forest"])

    def test_add_with_crs_reprojection(self):
        idx = self._build_sample_index(backend="numpy")
        pt_3857 = (
            gpd.GeoSeries([Point(-122.35, 37.78)], crs="EPSG:4326")
            .to_crs("EPSG:3857")
            .iloc[0]
        )
        idx.add(
            embeddings=np.array([[0.8, 0.6, 0.0, 0.0]], dtype=np.float32),
            geometries=[pt_3857],
            ids=["sf_added_3857"],
            metadata=[{"region": "sf", "landcover": "mixed", "year": 2025}],
            crs="EPSG:3857",
        )
        self.assertEqual(len(idx), 6)
        hits = idx.search(
            np.array([0.8, 0.6, 0.0, 0.0]),
            top_k=1,
            bbox=(-122.5, 37.7, -122.2, 37.9),
        )
        self.assertEqual(hits["id"].iloc[0], "sf_added_3857")

    def test_geoparquet_save_load_roundtrip(self):
        from geoai.embeddings import GeoEmbeddingIndex

        idx = self._build_sample_index(backend="numpy")
        with tempfile.TemporaryDirectory() as tmpdir:
            pq_path = os.path.join(tmpdir, "index.parquet")
            idx.save(pq_path)
            self.assertTrue(os.path.exists(pq_path))

            loaded = GeoEmbeddingIndex.load(pq_path, backend="numpy")
            self.assertEqual(len(loaded), len(idx))
            self.assertEqual(loaded.dim, idx.dim)
            self.assertEqual(loaded.crs, idx.crs)
            self.assertEqual(loaded.crs.to_epsg(), 4326)

            q = np.array([1.0, 0.0, 0.0, 0.0])
            r1 = idx.search(q, top_k=3)
            r2 = loaded.search(q, top_k=3)
            self.assertEqual(list(r1["id"]), list(r2["id"]))
            np.testing.assert_allclose(
                r1["score"].to_numpy(), r2["score"].to_numpy(), atol=1e-5
            )

    def test_from_raster_grid_and_nodata(self):
        from geoai.embeddings import GeoEmbeddingIndex

        arr = np.zeros((4, 8, 8), dtype=np.float32)
        arr[0, :4, :4] = 1.0  # top-left quadrant
        arr[1, :4, 4:] = 1.0  # top-right quadrant
        arr[2, 4:, :4] = 1.0  # bottom-left quadrant
        arr[:, 4:, 4:] = np.nan  # bottom-right quadrant is all NaN

        with tempfile.TemporaryDirectory() as tmpdir:
            tif_path = os.path.join(tmpdir, "emb.tif")
            _write_embedding_geotiff(
                tif_path, arr, bounds=(-122.5, 37.7, -122.4, 37.8), nodata=np.nan
            )
            idx = GeoEmbeddingIndex.from_raster(tif_path, grid_size=4, backend="numpy")
            # 3 valid 4x4 cells, 1 all-NaN cell skipped
            self.assertEqual(len(idx), 3)
            self.assertEqual(idx.dim, 4)

            top = idx.search(np.array([0.0, 1.0, 0.0, 0.0]), top_k=1)
            self.assertEqual(top["id"].iloc[0], "r0_c4")
            self.assertAlmostEqual(float(top["score"].iloc[0]), 1.0, places=5)

    def test_backend_fallback_and_duckdb(self):
        from geoai.embeddings import GeoEmbeddingIndex

        # Force ImportError on faiss to verify graceful fallback to numpy
        with patch.dict("sys.modules", {"faiss": None}):
            idx = self._build_sample_index(backend="faiss")
            self.assertEqual(idx.backend, "numpy")
            res = idx.search(np.array([1.0, 0.0, 0.0, 0.0]), top_k=2)
            self.assertEqual(res["id"].iloc[0], "sf_forest")

        # Exercise DuckDB backend when installed
        idx_duck = self._build_sample_index(backend="duckdb")
        res_cos = idx_duck.search(
            np.array([1.0, 0.0, 0.0, 0.0]), top_k=2, metric="cosine"
        )
        self.assertEqual(res_cos["id"].iloc[0], "sf_forest")
        res_l2 = idx_duck.search(np.array([0.0, 0.0, 1.0, 0.0]), top_k=2, metric="l2")
        self.assertEqual(res_l2["id"].iloc[0], "ny_urban")


# ===========================================================================
# 3. Multi-Temporal Embedding Change Detection
# ===========================================================================


class TestEmbeddingChangeDetection(unittest.TestCase):
    """Tests for geoai.change_detection.embedding_change_detection."""

    def test_metrics_cosine_l2_l1_angular(self):
        from geoai.change_detection import embedding_change_detection

        # (D=2, H=2, W=2):
        # (0,0): identical [1,0] vs [1,0] -> cos=0, l2=0, l1=0, ang=0
        # (0,1): orthogonal [1,0] vs [0,1] -> cos=1, l2=sqrt(2), l1=2, ang=0.5
        # (1,0): opposite [1,0] vs [-1,0] -> cos=2, l2=2, l1=2, ang=1.0
        # (1,1): identical [0,1] vs [0,1] -> 0
        t1 = np.array(
            [
                [[1.0, 1.0], [1.0, 0.0]],
                [[0.0, 0.0], [0.0, 1.0]],
            ],
            dtype=np.float32,
        )
        t2 = np.array(
            [
                [[1.0, 0.0], [-1.0, 0.0]],
                [[0.0, 1.0], [0.0, 1.0]],
            ],
            dtype=np.float32,
        )

        res_cos = embedding_change_detection(t1, t2, metric="cosine", threshold=0.5)
        np.testing.assert_allclose(
            res_cos["change_map"], [[0.0, 1.0], [2.0, 0.0]], atol=1e-5
        )
        np.testing.assert_array_equal(res_cos["binary_mask"], [[0, 1], [1, 0]])
        self.assertAlmostEqual(res_cos["stats"]["changed_fraction"], 0.5)

        res_ang = embedding_change_detection(t1, t2, metric="angular", threshold=0.4)
        np.testing.assert_allclose(
            res_ang["change_map"], [[0.0, 0.5], [1.0, 0.0]], atol=1e-5
        )

        res_l2 = embedding_change_detection(t1, t2, metric="l2", threshold=1.0)
        np.testing.assert_allclose(
            res_l2["change_map"], [[0.0, np.sqrt(2)], [2.0, 0.0]], atol=1e-5
        )

        res_l1 = embedding_change_detection(t1, t2, metric="l1", threshold=1.0)
        np.testing.assert_allclose(
            res_l1["change_map"], [[0.0, 2.0], [2.0, 0.0]], atol=1e-5
        )

    def test_zero_norm_and_nan_nodata_guards(self):
        from geoai.change_detection import embedding_change_detection

        t1 = np.zeros((4, 3, 3), dtype=np.float32)
        t2 = np.zeros((4, 3, 3), dtype=np.float32)

        # (0,0): both zero -> 0 change (no NaN!)
        # (0,1): one zero, one unit -> 1.0 cosine change (no NaN!)
        t2[0, 0, 1] = 1.0
        # (0,2): NaN in T1 -> masked as NaN
        t1[:, 0, 2] = np.nan
        # (1,0): nodata sentinel -9999 in T2 -> masked as NaN
        t1[0, 1, 0] = 1.0
        t2[:, 1, 0] = -9999.0
        # Remaining pixels: valid unit vectors
        t1[0, 1:, 1:] = 1.0
        t2[0, 1:, 1:] = 1.0

        res = embedding_change_detection(t1, t2, metric="cosine", nodata=-9999.0)
        cmap = res["change_map"]
        self.assertAlmostEqual(float(cmap[0, 0]), 0.0, places=5)
        self.assertAlmostEqual(float(cmap[0, 1]), 1.0, places=5)
        self.assertTrue(np.isnan(cmap[0, 2]))
        self.assertTrue(np.isnan(cmap[1, 0]))
        self.assertEqual(res["binary_mask"][0, 2], 0)
        self.assertEqual(res["binary_mask"][1, 0], 0)
        self.assertEqual(res["stats"]["valid_pixels"], 7)

    def test_mismatched_grid_reprojection_otsu_and_exports(self):
        from geoai.change_detection import embedding_change_detection

        # T1: 16x16 in EPSG:4326, all [1, 0, 0, 0]
        t1 = np.zeros((4, 16, 16), dtype=np.float32)
        t1[0, :, :] = 1.0

        # T2: 32x32 higher resolution in same extent, with a changed 16x16 block in center
        t2 = np.zeros((4, 32, 32), dtype=np.float32)
        t2[0, :, :] = 1.0
        t2[0, 8:24, 8:24] = 0.0
        t2[1, 8:24, 8:24] = 1.0  # orthogonal change in center quarter

        with tempfile.TemporaryDirectory() as tmpdir:
            p1 = _write_embedding_geotiff(
                os.path.join(tmpdir, "t1.tif"),
                t1,
                bounds=(-122.5, 37.7, -122.4, 37.8),
                crs="EPSG:4326",
            )
            p2 = _write_embedding_geotiff(
                os.path.join(tmpdir, "t2.tif"),
                t2,
                bounds=(-122.5, 37.7, -122.4, 37.8),
                crs="EPSG:4326",
            )
            out_cont = os.path.join(tmpdir, "change.tif")
            out_mask = os.path.join(tmpdir, "mask.tif")
            out_vec = os.path.join(tmpdir, "changes.geojson")

            res = embedding_change_detection(
                p1,
                p2,
                output_path=out_cont,
                metric="cosine",
                threshold_method="otsu",
                mask_output_path=out_mask,
                vector_output_path=out_vec,
                min_area=0.0,
            )

            # Aligned to T1 shape (16, 16)
            self.assertEqual(res["change_map"].shape, (16, 16))
            self.assertEqual(res["binary_mask"].shape, (16, 16))
            # Center block detected as changed, corners unchanged
            self.assertEqual(res["binary_mask"][8, 8], 1)
            self.assertEqual(res["binary_mask"][0, 0], 0)
            self.assertGreater(res["stats"]["changed_fraction"], 0.15)
            self.assertLess(res["stats"]["changed_fraction"], 0.40)

            self.assertTrue(os.path.exists(out_cont))
            self.assertTrue(os.path.exists(out_mask))
            self.assertTrue(os.path.exists(out_vec))

            with rasterio.open(out_cont) as src:
                self.assertEqual((src.height, src.width), (16, 16))
                self.assertEqual(src.dtypes[0], "float32")
            with rasterio.open(out_mask) as src:
                self.assertEqual(src.dtypes[0], "uint8")

            gdf = gpd.read_file(out_vec)
            self.assertGreaterEqual(len(gdf), 1)
            self.assertIn("mean_change", gdf.columns)


# ===========================================================================
# 4. Paired T1/T2 VLM Change Analysis (VLLMGeo.compare)
# ===========================================================================


class TestVLLMGeoCompare(unittest.TestCase):
    """Tests for VLLMGeo.compare multi-image, side-by-side, JSON, and GeoTIFF modes."""

    def _make_vlm(self):
        from geoai.vllm_geo import VLLMGeo

        return VLLMGeo(model_id="test-vlm", base_url="http://localhost:8000/v1")

    @patch("geoai.vllm_geo.requests.post")
    def test_compare_multi_image_payload(self, mock_post):
        mock_post.return_value = _mock_vllm_response(
            "New buildings appeared in the north-east quadrant."
        )
        vlm = self._make_vlm()
        img1 = Image.new("RGB", (64, 64), color=(10, 120, 10))
        img2 = Image.new("RGB", (32, 32), color=(180, 180, 180))

        result = vlm.compare(img1, img2, output_format="text", resize_to_match=True)
        self.assertEqual(
            result["analysis"], "New buildings appeared in the north-east quadrant."
        )
        self.assertFalse(result["side_by_side"])

        payload = mock_post.call_args.kwargs["json"]
        content = payload["messages"][0]["content"]
        image_parts = [c for c in content if c["type"] == "image_url"]
        text_parts = [c for c in content if c["type"] == "text"]
        self.assertEqual(len(image_parts), 2)
        self.assertEqual(len(text_parts), 1)

        # Verify T1 is first (green) and T2 is second (gray), both 64x64
        uri1 = image_parts[0]["image_url"]["url"]
        decoded_img1 = Image.open(
            io.BytesIO(base64.b64decode(uri1.split(",", 1)[1]))
        ).convert("RGB")
        self.assertEqual(decoded_img1.size, (64, 64))
        r1, g1, b1 = decoded_img1.getpixel((32, 32))
        self.assertLess(r1, 30)
        self.assertGreater(g1, 100)
        self.assertLess(b1, 30)

        uri2 = image_parts[1]["image_url"]["url"]
        decoded_img2 = Image.open(
            io.BytesIO(base64.b64decode(uri2.split(",", 1)[1]))
        ).convert("RGB")
        self.assertEqual(decoded_img2.size, (64, 64))
        r2, g2, b2 = decoded_img2.getpixel((32, 32))
        self.assertGreater(r2, 160)
        self.assertGreater(g2, 160)
        self.assertGreater(b2, 160)

    @patch("geoai.vllm_geo.requests.post")
    def test_compare_side_by_side_composite(self, mock_post):
        mock_post.return_value = _mock_vllm_response("Forest cleared on right.")
        vlm = self._make_vlm()
        img1 = Image.new("RGB", (40, 30), color=(20, 100, 20))
        img2 = Image.new("RGB", (40, 30), color=(120, 90, 40))

        result = vlm.compare(img1, img2, side_by_side=True)
        self.assertTrue(result["side_by_side"])
        self.assertEqual(result["analysis"], "Forest cleared on right.")

        content = mock_post.call_args.kwargs["json"]["messages"][0]["content"]
        image_parts = [c for c in content if c["type"] == "image_url"]
        self.assertEqual(len(image_parts), 1)

        uri = image_parts[0]["image_url"]["url"]
        composite = Image.open(io.BytesIO(base64.b64decode(uri.split(",", 1)[1])))
        # Width = 40 + 4 divider + 40 = 84; Height = 30 + 24 header = 54
        self.assertEqual(composite.size, (84, 54))

    @patch("geoai.vllm_geo.requests.post")
    def test_compare_json_markdown_fences_and_fallback(self, mock_post):
        fenced = (
            "```json\n"
            + json.dumps(
                {
                    "summary": "Urban expansion observed",
                    "changes_detected": True,
                    "change_types": ["construction", "road_network"],
                    "severity": "moderate",
                    "confidence": 0.92,
                }
            )
            + "\n```"
        )
        mock_post.return_value = _mock_vllm_response(fenced)
        vlm = self._make_vlm()
        img1 = Image.new("RGB", (32, 32))
        img2 = Image.new("RGB", (32, 32))

        res = vlm.compare(img1, img2, output_format="json")
        self.assertTrue(res["parsed"])
        self.assertIsInstance(res["analysis"], dict)
        self.assertTrue(res["changes_detected"])
        self.assertEqual(res["severity"], "moderate")
        self.assertAlmostEqual(res["confidence"], 0.92)
        self.assertEqual(res["change_types"], ["construction", "road_network"])

        # Fallback to raw text when VLM emits non-JSON output
        mock_post.return_value = _mock_vllm_response("Not valid JSON at all.")
        res_bad = vlm.compare(img1, img2, output_format="json")
        self.assertFalse(res_bad["parsed"])
        self.assertEqual(res_bad["analysis"], "Not valid JSON at all.")

    @patch("geoai.vllm_geo.requests.post")
    def test_compare_geotiff_float32_and_shared_bounds(self, mock_post):
        mock_post.return_value = _mock_vllm_response("Flooding detected.")
        vlm = self._make_vlm()

        arr1 = np.random.rand(3, 32, 32).astype(np.float32) * 1000.0
        arr1[0, 0, 0] = np.nan
        arr2 = np.random.rand(3, 32, 32).astype(np.float32) * 1000.0

        with tempfile.TemporaryDirectory() as tmpdir:
            p1 = _write_embedding_geotiff(
                os.path.join(tmpdir, "t1.tif"),
                arr1,
                bounds=(-122.5, 37.7, -122.3, 37.9),
                crs="EPSG:4326",
            )
            p2 = _write_embedding_geotiff(
                os.path.join(tmpdir, "t2.tif"),
                arr2,
                bounds=(-122.4, 37.75, -122.2, 37.95),
                crs="EPSG:4326",
            )
            res = vlm.compare(p1, p2)
            self.assertEqual(str(res["crs"]), "EPSG:4326")
            self.assertEqual(res["bounds"], (-122.4, 37.75, -122.3, 37.9))
            self.assertEqual(res["bounds_t1"], (-122.5, 37.7, -122.3, 37.9))
            self.assertEqual(res["bounds_t2"], (-122.4, 37.75, -122.2, 37.95))

    def test_top_level_lazy_exports(self):
        import geoai

        for sym in (
            "GeoFoundationBackbone",
            "DINOv3BackboneAdapter",
            "PrithviBackboneAdapter",
            "UniverSatBackboneAdapter",
            "TerraTorchBackboneAdapter",
            "TimmBackboneAdapter",
            "LoRALinear",
            "inject_lora",
            "FoundationSegmenter",
            "GeoEmbeddingIndex",
            "embedding_change_detection",
            "vllm_compare",
        ):
            self.assertTrue(
                hasattr(geoai, sym), f"Missing top-level export geoai.{sym}"
            )


class TestBatch8ReviewFixes(unittest.TestCase):
    """Regression tests covering all PR #1044 review findings."""

    def test_fallback_module_mro_with_abc(self):
        from abc import ABC
        from geoai.foundation_models import _FallbackModule

        class _NoTorchBackbone(_FallbackModule, ABC):
            pass

        self.assertTrue(issubclass(_NoTorchBackbone, _FallbackModule))
        self.assertTrue(issubclass(_NoTorchBackbone, ABC))

    def test_infer_embed_dim_preserves_mixed_child_training_modes(self):
        from geoai.foundation_models import _infer_embed_dim

        class _MixedModeNet(nn.Module):
            def __init__(self):
                super().__init__()
                self.conv = nn.Conv2d(3, 12, kernel_size=4, stride=4)
                self.bn = nn.BatchNorm2d(12)

            def forward(self, x):
                return self.bn(self.conv(x))

        net = _MixedModeNet()
        net.eval()
        net.bn.train()
        dim = _infer_embed_dim(net, in_channels=3)
        self.assertEqual(dim, 12)
        self.assertFalse(net.training)
        self.assertFalse(net.conv.training)
        self.assertTrue(net.bn.training)

    def test_dinov3_pretrained_false_skips_native_checkpoint_loader(self):
        from geoai.foundation_models import DINOv3BackboneAdapter

        dummy = _DummyDINOv3Backbone(embed_dim=24, patch_size=8)
        with patch("geoai.dinov3_finetune.DINOv3Segmenter._load_backbone") as mock_load:
            with patch("timm.create_model", return_value=dummy) as mock_timm:
                adapter = DINOv3BackboneAdapter(
                    model_name="dinov3_vitl16", pretrained=False
                )
        mock_load.assert_not_called()
        mock_timm.assert_called_once()
        self.assertIs(adapter.backbone, dummy)

    def test_prithvi_unwraps_processor_and_unshuffles_ids_restore(self):
        from geoai.foundation_models import PrithviBackboneAdapter

        class _ShufflingPrithviEncoder(nn.Module):
            def __init__(self):
                super().__init__()
                self.in_chans = 6
                self.embed_dim = 8
                self.patch_size = (1, 8, 8)
                self.num_frames = 1

            def forward(self, x: torch.Tensor, mask_ratio: float = 0.0):
                b, _c, t, h, w = x.shape
                hp, wp = h // 8, w // 8
                n_tok = t * hp * wp
                # Distinct values per token index: token i has value float(i)
                ordered = (
                    torch.arange(n_tok, dtype=x.dtype, device=x.device)
                    .view(1, n_tok, 1)
                    .expand(b, n_tok, self.embed_dim)
                )
                perm = torch.arange(n_tok - 1, -1, -1, device=x.device)
                shuffled = ordered[:, perm, :]
                ids_restore = torch.argsort(perm).unsqueeze(0).expand(b, -1)
                cls_tok = torch.full((b, 1, self.embed_dim), -99.0, device=x.device)
                return torch.cat([cls_tok, shuffled], dim=1), None, ids_restore

        encoder = _ShufflingPrithviEncoder()
        mock_processor = MagicMock()
        mock_processor.model = MagicMock(encoder=encoder)
        mock_processor.model_name = "Prithvi-EO-2.0-300M-TL"

        with patch("geoai.prithvi.load_prithvi_model", return_value=mock_processor):
            adapter = PrithviBackboneAdapter(pretrained=True)

        self.assertIs(adapter.backbone, encoder)
        feats = adapter.extract_features(torch.zeros(1, 6, 16, 16))
        self.assertEqual(tuple(feats.shape), (1, 8, 2, 2))
        expected = torch.tensor([[0.0, 1.0], [2.0, 3.0]])
        self.assertTrue(torch.allclose(feats[0, 0], expected))

        # Verify 5D multi-temporal unshuffling averages matching spatial cells
        feats_5d = adapter.extract_features(torch.zeros(1, 6, 2, 16, 16))
        self.assertEqual(tuple(feats_5d.shape), (1, 8, 2, 2))
        expected_5d = (
            torch.tensor([[0.0, 1.0], [2.0, 3.0]])
            + torch.tensor([[4.0, 5.0], [6.0, 7.0]])
        ) / 2.0
        self.assertTrue(torch.allclose(feats_5d[0, 0], expected_5d))

    def test_universat_tuple_output_and_explicit_output_grid(self):
        from geoai.foundation_models import UniverSatBackboneAdapter

        class _NativeTupleUniverSat(nn.Module):
            def __init__(self):
                super().__init__()
                self.embed_dim = 12

            def encode(self, batch, patch_size=40.0, output_grid=None):
                tensor = next(iter(batch.values()))
                b = tensor.shape[0]
                g = output_grid or 2
                tokens = torch.ones(b, g * g, self.embed_dim)
                return tokens, {"meta": "extras"}

        adapter = UniverSatBackboneAdapter(
            model=_NativeTupleUniverSat(),
            patch_size=16,
            output_grid=4,
            in_channels=3,
        )
        feats = adapter.extract_features(torch.zeros(2, 3, 32, 32))
        self.assertEqual(tuple(feats.shape), (2, 12, 4, 4))

    def test_inject_lora_exact_suffix_and_skips_mha_out_proj(self):
        from geoai.foundation_models import LoRALinear, inject_lora

        class _AttnBlock(nn.Module):
            def __init__(self):
                super().__init__()
                self.q_proj = nn.Linear(16, 16)
                self.proj = nn.Linear(16, 16)
                self.xfc1 = nn.Linear(16, 16)
                self.mha = nn.MultiheadAttention(16, 2, batch_first=True)

            def forward(self, x):
                y, _ = self.mha(x, x, x)
                return self.proj(self.q_proj(y)) + self.xfc1(y)

        mod1 = _AttnBlock()
        count1 = inject_lora(mod1, rank=2, target_modules=["proj", "fc1"])
        self.assertEqual(count1, 1)
        self.assertIsInstance(mod1.proj, LoRALinear)
        self.assertIsInstance(mod1.q_proj, nn.Linear)
        self.assertIsInstance(mod1.xfc1, nn.Linear)

        mod2 = _AttnBlock()
        inject_lora(mod2, rank=2)
        # MultiheadAttention.out_proj must remain intact so forward works
        self.assertNotIsInstance(mod2.mha.out_proj, LoRALinear)
        out = mod2(torch.randn(2, 4, 16))
        self.assertEqual(tuple(out.shape), (2, 4, 16))

    def test_lora_load_alpha_restrict_writes_shape_and_rollback(self):
        from geoai.foundation_models import FoundationSegmenter, TimmBackboneAdapter

        torch.manual_seed(42)
        raw1 = _DummyConvLinearBackbone(in_channels=3, embed_dim=32, patch_size=8)
        seg1 = FoundationSegmenter(
            backbone=TimmBackboneAdapter(model_name="dummy", model=raw1),
            num_classes=3,
            head_type="linear",
            use_lora=True,
            lora_rank=4,
            lora_alpha=8.0,
        )
        with torch.no_grad():
            for n, p in seg1.named_parameters():
                if ".lora_A" in n or ".lora_B" in n:
                    p.fill_(0.2)

        raw2 = _DummyConvLinearBackbone(in_channels=3, embed_dim=32, patch_size=8)
        raw2.load_state_dict(
            {
                k.replace(".original.", "."): v
                for k, v in seg1.backbone.backbone.state_dict().items()
                if ".lora_" not in k
            }
        )
        seg2 = FoundationSegmenter(
            backbone=TimmBackboneAdapter(model_name="dummy", model=raw2),
            num_classes=3,
            head_type="linear",
            use_lora=True,
            lora_rank=4,
            lora_alpha=4.0,
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            ckpt = os.path.join(tmpdir, "lora_alpha8.pt")
            seg1.save_lora_weights(ckpt, include_decoder=True)

            # 1) Restores lora_alpha=8.0 so predictions match seg1
            seg2.load_lora_weights(ckpt, strict=True)
            self.assertEqual(seg2.lora_alpha, 8.0)
            sample = torch.randn(1, 3, 32, 32)
            with torch.no_grad():
                self.assertTrue(torch.allclose(seg1(sample), seg2(sample), atol=1e-5))

            # 2) Frozen backbone key inside lora_state_dict is rejected & never written
            poisoned = torch.load(ckpt, weights_only=True)
            stem_key = "backbone.backbone.stem.weight"
            orig_stem = seg2.state_dict()[stem_key].clone()
            poisoned["lora_state_dict"][stem_key] = torch.zeros_like(orig_stem)
            poisoned_path = os.path.join(tmpdir, "poisoned.pt")
            torch.save(poisoned, poisoned_path)

            with self.assertRaises(RuntimeError):
                seg2.load_lora_weights(poisoned_path, strict=True)
            info = seg2.load_lora_weights(poisoned_path, strict=False)
            self.assertIn(stem_key, info["unexpected_keys"])
            self.assertTrue(torch.equal(seg2.state_dict()[stem_key], orig_stem))

            # 3) Rank-1 checkpoint cannot broadcast-copy into rank-4 model
            raw_r1 = _DummyConvLinearBackbone(in_channels=3, embed_dim=32, patch_size=8)
            seg_r1 = FoundationSegmenter(
                backbone=TimmBackboneAdapter(model_name="dummy", model=raw_r1),
                num_classes=3,
                head_type="linear",
                use_lora=True,
                lora_rank=1,
            )
            r1_path = os.path.join(tmpdir, "rank1.pt")
            seg_r1.save_lora_weights(r1_path, include_decoder=False)
            with self.assertRaises(RuntimeError):
                seg2.load_lora_weights(r1_path, strict=True)

            # 4) Failed decoder load rolls back LoRA weights, lora_alpha, and decoder state
            pre_lora = {k: v.clone() for k, v in seg2.lora_state_dict().items()}
            pre_alpha = seg2.lora_alpha
            pre_decoder = {k: v.clone() for k, v in seg2.decoder.state_dict().items()}
            bad_dec = torch.load(ckpt, weights_only=True)
            for k in bad_dec["lora_state_dict"]:
                bad_dec["lora_state_dict"][k] = torch.full_like(
                    bad_dec["lora_state_dict"][k], 9.0
                )
            bad_dec["metadata"]["lora_alpha"] = 16.0
            bad_dec["decoder_state_dict"]["bias"] = torch.full_like(
                pre_decoder["bias"], 42.0
            )
            bad_dec["decoder_state_dict"]["weight"] = torch.zeros(7, 32, 1, 1)
            bad_dec_path = os.path.join(tmpdir, "bad_dec.pt")
            torch.save(bad_dec, bad_dec_path)

            with self.assertRaises(RuntimeError):
                seg2.load_lora_weights(bad_dec_path, strict=False)
            self.assertEqual(seg2.lora_alpha, pre_alpha)
            for k, orig_val in pre_lora.items():
                self.assertTrue(torch.equal(seg2.lora_state_dict()[k], orig_val))
            for k, orig_val in pre_decoder.items():
                self.assertTrue(
                    torch.equal(seg2.decoder.state_dict()[k], orig_val),
                    f"Decoder tensor '{k}' was not rolled back",
                )

    def test_geo_embedding_index_review_fixes(self):
        from rasterio.transform import Affine
        from geoai.embeddings import GeoEmbeddingIndex

        # 1) Normalization preserves very small and very large finite vectors
        vecs = np.array([[1e-13, 0.0], [1e20, 0.0], [0.0, 0.0]], dtype=np.float32)
        normed = GeoEmbeddingIndex._l2_normalize(vecs)
        np.testing.assert_allclose(normed[0], [1.0, 0.0], atol=1e-6)
        np.testing.assert_allclose(normed[1], [1.0, 0.0], atol=1e-6)
        np.testing.assert_array_equal(normed[2], [0.0, 0.0])

        # 2) add() inherits UTM CRS when crs=None instead of assuming EPSG:4326
        utm_idx = GeoEmbeddingIndex(crs="EPSG:32610", normalize=False, backend="numpy")
        buf = np.array([[1.0, 0.0]], dtype=np.float32)
        utm_idx.add(buf, [Point(500000.0, 4180000.0)], ids=["item_1"])
        # Mutate caller buffer to ensure index copied ownership
        buf[0, 0] = 999.0
        self.assertAlmostEqual(float(utm_idx._embeddings[0, 0]), 1.0)
        # Adding without crs keeps UTM coords intact and skips occupied item_1
        utm_idx.add(
            np.array([[0.0, 1.0]], dtype=np.float32), [Point(500100.0, 4180100.0)]
        )
        self.assertEqual(len(utm_idx), 2)
        self.assertEqual(len(set(utm_idx._gdf["id"])), 2)
        self.assertAlmostEqual(utm_idx._gdf.geometry.iloc[1].x, 500100.0, places=1)
        # Duplicate explicit ID rejected
        with self.assertRaises(ValueError):
            utm_idx.add(
                np.array([[1.0, 1.0]], dtype=np.float32),
                [Point(500200.0, 4180200.0)],
                ids=["item_1"],
            )

        # 3) Mixed-CRS append to unreferenced index rejected
        unref = GeoEmbeddingIndex(crs=None, backend="numpy")
        unref.add(np.array([[1.0, 0.0]], dtype=np.float32), [Point(1.0, 2.0)])
        with self.assertRaises(ValueError):
            unref.add(
                np.array([[0.0, 1.0]], dtype=np.float32),
                [Point(-122.0, 37.0)],
                crs="EPSG:4326",
            )

        # 4) Nullable Int64 dict filter & callable filter immutability
        meta_idx = GeoEmbeddingIndex(
            embeddings=np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32),
            geometries=[Point(0, 0), Point(1, 1)],
            ids=["a", "b"],
            metadata=pd.DataFrame(
                {"year": pd.Series([2024, pd.NA], dtype="Int64"), "embedding": [1, 2]}
            ),
            backend="numpy",
        )
        res_na = meta_idx.search([1.0, 0.0], filter_expr={"year": 2024})
        self.assertEqual(list(res_na["id"]), ["a"])

        def _mutating_filter(df):
            df.sort_values("id", ascending=False, inplace=True)
            return pd.Series([True, False], index=df.index)

        res_cb = meta_idx.search([1.0, 0.0], filter_expr=_mutating_filter)
        # Index order in meta_idx must be untouched; reindexed mask selects 'b'
        self.assertEqual(list(meta_idx._gdf["id"]), ["a", "b"])
        self.assertEqual(list(res_cb["id"]), ["b"])

        # 5) Export rejects column collision with existing metadata column
        with self.assertRaises(ValueError):
            meta_idx.to_geodataframe(embedding_col="embedding")
        with self.assertRaises(ValueError):
            meta_idx.to_geodataframe(embedding_col="id")
        exported = meta_idx.to_geodataframe(embedding_col="vec")
        self.assertIn("vec", exported.columns)
        self.assertIn("embedding", exported.columns)

        # 6) DuckDB cosine ranking matches NumPy for zero vectors
        duck_idx = GeoEmbeddingIndex(
            embeddings=np.array([[0.0, 0.0], [-1.0, 1.0]], dtype=np.float32),
            geometries=[Point(0, 0), Point(1, 1)],
            ids=["zero", "neg"],
            normalize=False,
            backend="duckdb",
        )
        if duck_idx.backend == "duckdb":
            res_duck = duck_idx.search(
                np.array([1.0, 0.0], dtype=np.float32), top_k=1, metric="cosine"
            )
            self.assertEqual(res_duck["id"].iloc[0], "zero")
            self.assertAlmostEqual(float(res_duck["score"].iloc[0]), 0.0, places=5)

        # 7) from_raster: rotated affine 4-corner polygon, mask honoring, stride rejection
        with tempfile.TemporaryDirectory() as tmpdir:
            rot_path = os.path.join(tmpdir, "rot.tif")
            arr = np.ones((2, 2, 2), dtype=np.float32)
            rot_transform = Affine(1.0, 1.0, 0.0, 1.0, -1.0, 0.0)
            with rasterio.open(
                rot_path,
                "w",
                driver="GTiff",
                height=2,
                width=2,
                count=2,
                dtype="float32",
                transform=rot_transform,
            ) as dst:
                dst.write(arr)
                # Mark pixel (1, 1) invalid via dataset mask (no numeric nodata)
                mask = np.array([[255, 255], [255, 0]], dtype=np.uint8)
                dst.write_mask(mask)

            with self.assertRaises(ValueError):
                GeoEmbeddingIndex.from_raster(rot_path, grid_size=None, stride=2)

            rot_idx = GeoEmbeddingIndex.from_raster(
                rot_path, grid_size=None, backend="numpy"
            )
            # 3 valid pixels (pixel (1,1) masked out)
            self.assertEqual(len(rot_idx), 3)
            # Point (0.5, 0.0) lies inside rotated pixel (0, 0) diamond
            hit = rot_idx.search(
                np.array([1.0, 1.0], dtype=np.float32),
                top_k=5,
                geometry=Point(0.5, 0.0),
            )
            self.assertIn("r0_c0", list(hit["id"]))

    def test_change_detection_and_vllm_geo_review_fixes(self):
        from rasterio.transform import from_bounds as _from_bounds
        from geoai.change_detection import (
            _compute_embedding_change_threshold,
            embedding_change_detection,
        )
        from geoai.vllm_geo import VLLMGeo

        # 1) Exact constant check (not np.allclose)
        vals = np.array([100.0, 100.0005], dtype=np.float32)
        thresh = _compute_embedding_change_threshold(
            vals, threshold=None, threshold_method="percentile", percentile=50.0
        )
        self.assertLess(thresh, 100.0005)
        self.assertGreater(thresh, 100.0)

        # 2) Small nonzero embeddings preserve cosine distance 0.0
        small = np.array([[[1e-7]], [[0.0]]], dtype=np.float32)
        res_small = embedding_change_detection(
            small, small, metric="cosine", threshold=0.5
        )
        self.assertAlmostEqual(float(res_small["change_map"][0, 0]), 0.0, places=5)
        self.assertEqual(int(res_small["binary_mask"][0, 0]), 0)

        # 3) Aligned warp masks entire pixel when any single band is nodata
        with tempfile.TemporaryDirectory() as tmpdir:
            t1_arr = np.ones((2, 2, 2), dtype=np.float32)
            t2_arr = np.ones((2, 4, 4), dtype=np.float32)
            t2_arr[0, :2, :2] = 100.0
            t2_arr[1, :2, :2] = -9999.0  # single band nodata in top-left quarter
            p1 = _write_embedding_geotiff(
                os.path.join(tmpdir, "t1.tif"), t1_arr, nodata=-9999.0
            )
            p2 = _write_embedding_geotiff(
                os.path.join(tmpdir, "t2.tif"), t2_arr, nodata=-9999.0
            )
            res_warp = embedding_change_detection(p1, p2, metric="l2")
            self.assertTrue(np.isnan(res_warp["change_map"][0, 0]))

        # 4) VLLMGeo._extract_shared_geo_metadata keeps bounds and CRS paired
        b1 = rasterio.coords.BoundingBox(0.0, 0.0, 10.0, 10.0)
        b2 = rasterio.coords.BoundingBox(-122.5, 37.7, -122.4, 37.8)
        meta = VLLMGeo._extract_shared_geo_metadata(
            {"crs": None, "bounds": b1},
            {"crs": "EPSG:4326", "bounds": b2},
        )
        self.assertEqual(meta["crs"], "EPSG:4326")
        self.assertEqual(meta["bounds"], tuple(b2))

    def test_round2_review_fixes(self):
        from geoai.change_detection import embedding_change_detection
        from geoai.foundation_models import (
            DINOv3BackboneAdapter,
            FoundationSegmenter,
            LoRALinear,
            PrithviBackboneAdapter,
            TimmBackboneAdapter,
            UniverSatBackboneAdapter,
            inject_lora,
        )

        # 1) Constant L1=100.0 stays unchanged under float32 scalar promotion
        c1 = np.zeros((1, 4, 4), dtype=np.float32)
        c2 = np.full((1, 4, 4), 100.0, dtype=np.float32)
        res_const = embedding_change_detection(c1, c2, metric="l1")
        self.assertGreater(np.float32(res_const["threshold"]), np.float32(100.0))
        self.assertEqual(int(res_const["binary_mask"].sum()), 0)

        # 2) DINOv3 explicit weights_path never substitutes other weights or falls back
        with self.assertRaises(FileNotFoundError):
            DINOv3BackboneAdapter(
                model_name="dinov3_vitl16",
                weights_path="/nonexistent/path/dinov3_custom.pth",
            )
        with tempfile.TemporaryDirectory() as tmpdir:
            bad_ckpt = os.path.join(tmpdir, "bad.pth")
            with open(bad_ckpt, "wb") as f:
                f.write(b"not a checkpoint")
            with patch(
                "geoai.dinov3_finetune.DINOv3Segmenter._load_backbone",
                side_effect=RuntimeError("corrupt checkpoint"),
            ):
                with patch("timm.create_model") as mock_timm:
                    with self.assertRaises(RuntimeError):
                        DINOv3BackboneAdapter(
                            model_name="dinov3_vitl16", weights_path=bad_ckpt
                        )
                    mock_timm.assert_not_called()

        # 3) DINOv3 pretrained=False does not invoke remote torch.hub.load when timm fails
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("DINOV3_LOCATION", None)
            with patch("timm.create_model", side_effect=RuntimeError("unknown model")):
                with patch("torch.hub.load") as mock_hub:
                    with self.assertRaises(RuntimeError):
                        DINOv3BackboneAdapter(
                            model_name="dinov3_vitl16", pretrained=False
                        )
                    mock_hub.assert_not_called()

        # 4) Prithvi multi-frame validation and non-square patch_size=(1, 8, 16)
        class _NonSquarePrithviEncoder(nn.Module):
            def __init__(self, num_frames=2):
                super().__init__()
                self.in_chans = 6
                self.embed_dim = 8
                self.patch_size = (1, 8, 16)
                self.num_frames = num_frames
                self.register_buffer(
                    "pos_embed", torch.zeros(1, num_frames * 4 * 2 + 1, 8)
                )
                self.proj = nn.Conv3d(6, 8, kernel_size=(1, 8, 16), stride=(1, 8, 16))

            def forward(self, x, mask_ratio=0.0):
                tokens = self.proj(x).flatten(2).transpose(1, 2)
                cls_tok = torch.zeros(x.shape[0], 1, self.embed_dim, device=x.device)
                return torch.cat([cls_tok, tokens], dim=1), None, None

        prithvi_2f = PrithviBackboneAdapter(
            model=_NonSquarePrithviEncoder(num_frames=2)
        )
        with self.assertRaises(ValueError):
            prithvi_2f.extract_features(torch.zeros(1, 6, 32, 32))
        out_2f = prithvi_2f.extract_features(torch.zeros(1, 6, 2, 32, 32))
        self.assertEqual(tuple(out_2f.shape), (1, 8, 4, 2))

        prithvi_1f = PrithviBackboneAdapter(
            model=_NonSquarePrithviEncoder(num_frames=1)
        )
        out_1f = prithvi_1f.extract_features(torch.zeros(1, 6, 32, 32))
        self.assertEqual(tuple(out_1f.shape), (1, 8, 4, 2))

        # 5) UniverSat native modality channel inference and output_grid validation
        class _FakeNativeUniverSat(nn.Module):
            def __init__(self):
                super().__init__()
                self.embed_dim = 12

            def encode(self, batch, patch_size=40.0, output_grid=None):
                x = next(iter(batch.values()))
                return torch.zeros(x.shape[0], (output_grid or 2) ** 2, 12), {}

        fake_native = _FakeNativeUniverSat()
        with patch("geoai.universat.load_universat_model", return_value=fake_native):
            with patch(
                "geoai.universat.WAVELENGTHS",
                {
                    "s2": [
                        0.49,
                        0.56,
                        0.665,
                        0.705,
                        0.74,
                        0.783,
                        0.842,
                        0.865,
                        1.61,
                        2.19,
                    ]
                },
            ):
                usat = UniverSatBackboneAdapter(modality="s2", pretrained=False)
                self.assertEqual(usat.in_channels, 10)
                with self.assertRaises(ValueError):
                    usat.extract_features(torch.zeros(1, 3, 32, 32))
                out_usat = usat.extract_features(torch.zeros(1, 10, 32, 32))
                self.assertEqual(tuple(out_usat.shape), (1, 12, 2, 2))

                with self.assertRaises(ValueError):
                    UniverSatBackboneAdapter(
                        modality="s2", in_channels=3, pretrained=False
                    )
                with self.assertRaises(ValueError):
                    UniverSatBackboneAdapter(
                        modality="s2", output_grid=(2, 4), pretrained=False
                    )

        # 6) Consistent alpha validation, exact LoRA allowlist, and partial checkpoint alpha
        with self.assertRaises(ValueError):
            LoRALinear(nn.Linear(8, 8), rank=2, alpha=0.0)
        with self.assertRaises(ValueError):
            inject_lora(nn.Sequential(nn.Linear(8, 8)), rank=2, alpha=0.0)
        with self.assertRaises(ValueError):
            FoundationSegmenter(
                backbone=TimmBackboneAdapter(
                    model_name="dummy", model=_DummyConvLinearBackbone()
                ),
                num_classes=2,
                use_lora=True,
                lora_rank=2,
                lora_alpha=0.0,
            )

        # Custom buffer named lora_A_stats is excluded from LoRA checkpoint allowlist
        raw_buf = _DummyConvLinearBackbone(in_channels=3, embed_dim=32, patch_size=8)
        raw_buf.register_buffer("lora_A_stats", torch.ones(4, 4))
        seg_buf = FoundationSegmenter(
            backbone=TimmBackboneAdapter(model_name="dummy", model=raw_buf),
            num_classes=2,
            head_type="linear",
            use_lora=True,
            lora_rank=4,
            lora_alpha=4.0,
        )
        self.assertNotIn("backbone.backbone.lora_A_stats", seg_buf.lora_state_dict())
        with tempfile.TemporaryDirectory() as tmpdir:
            buf_ckpt = os.path.join(tmpdir, "buf_attack.pt")
            sd_attack = seg_buf.lora_state_dict()
            sd_attack["backbone.backbone.lora_A_stats"] = torch.zeros(4, 4)
            torch.save(
                {"lora_state_dict": sd_attack, "metadata": {"lora_alpha": 4.0}},
                buf_ckpt,
            )
            with self.assertRaises(RuntimeError):
                seg_buf.load_lora_weights(buf_ckpt, strict=True)
            info = seg_buf.load_lora_weights(buf_ckpt, strict=False)
            self.assertIn("backbone.backbone.lora_A_stats", info["unexpected_keys"])
            self.assertTrue(torch.equal(raw_buf.lora_A_stats, torch.ones(4, 4)))

            # Partial checkpoint (strict=False) updates alpha ONLY on fully loaded layer
            partial_sd = {
                k: torch.full_like(v, 0.5)
                for k, v in seg_buf.lora_state_dict().items()
                if ".qkv." in k
            }
            partial_ckpt = os.path.join(tmpdir, "partial.pt")
            torch.save(
                {"lora_state_dict": partial_sd, "metadata": {"lora_alpha": 8.0}},
                partial_ckpt,
            )
            seg_buf.load_lora_weights(partial_ckpt, strict=False)
            self.assertEqual(seg_buf.backbone.backbone.qkv.alpha, 8.0)
            self.assertEqual(seg_buf.backbone.backbone.proj.alpha, 4.0)
            self.assertEqual(seg_buf.lora_alpha, 4.0)


if __name__ == "__main__":
    unittest.main()
