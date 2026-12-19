"""Regression tests for issue #1039 Batch 1 quick-win fixes."""

import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import geopandas as gpd
import numpy as np
import pytest
import rasterio
from rasterio.transform import from_bounds
from shapely.geometry import Polygon


def _write_test_geotiff(path: Path, data: np.ndarray, crs="EPSG:4326", nodata=None):
    """Write a small GeoTIFF for testing."""
    count, height, width = data.shape
    transform = from_bounds(-122.5, 37.7, -122.4, 37.8, width, height)
    profile = {
        "driver": "GTiff",
        "height": height,
        "width": width,
        "count": count,
        "dtype": data.dtype,
        "crs": crs,
        "transform": transform,
    }
    if nodata is not None:
        profile["nodata"] = nodata
    with rasterio.open(path, "w", **profile) as dst:
        dst.write(data)
    return path


class TestAutoAndVisualizationFloatNormalization:
    def test_auto_prepare_for_model_does_not_truncate_uint8_or_mutate_input(self):
        from geoai.auto import AutoGeoImageProcessor

        captured = {}

        class _FakeProcessor:
            def __call__(self, images=None, return_tensors="pt", **kwargs):
                captured["arr"] = np.array(images)
                return {"pixel_values": captured["arr"]}

        proc = AutoGeoImageProcessor(_FakeProcessor())
        # Smooth ramp from 0..255; buggy integer truncation turns 98% of pixels to 0
        ramp = np.tile(np.linspace(0, 255, 64, dtype=np.uint8), (64, 1))
        data = np.stack([ramp, ramp, ramp], axis=0)
        original_copy = data.copy()

        proc.prepare_for_model(data, normalize=True, percentile_clip=True)
        out = captured["arr"]

        # Mid-range pixels must not be truncated to 0
        assert 80 < int(out[32, 32, 0]) < 180
        # Caller data must not be mutated
        np.testing.assert_array_equal(data, original_copy)

    def test_auto_call_uint16_preserves_midtones(self):
        from geoai.auto import AutoGeoImageProcessor

        captured = {}

        class _FakeProcessor:
            def __call__(self, images=None, **kwargs):
                captured["arr"] = np.array(images[0])
                return {"pixel_values": captured["arr"]}

        proc = AutoGeoImageProcessor(_FakeProcessor())
        ramp = np.tile(np.linspace(0, 10000, 64, dtype=np.uint16), (64, 1))
        data = np.stack([ramp, ramp, ramp], axis=0)

        proc(data)
        out = captured["arr"]
        assert out.dtype == np.uint8
        assert 80 < int(out[32, 32, 0]) < 180

    def test_create_overview_image_uint8_not_truncated_to_black(self, tmp_path):
        from geoai.utils.visualization import create_overview_image

        ramp = np.tile(np.linspace(10, 240, 64, dtype=np.uint8), (64, 1))
        data = np.stack([ramp, ramp, ramp], axis=0)
        tif_path = _write_test_geotiff(tmp_path / "ramp.tif", data)
        out_png = tmp_path / "overview.png"

        with rasterio.open(tif_path) as src:
            create_overview_image(src, [], str(out_png), tile_size=16, stride=16)

        assert out_png.exists()
        from PIL import Image

        arr = np.array(Image.open(out_png).convert("RGB"))
        # Overview figure should render mid-tone ramp rather than black
        assert arr.mean() > 50

    def test_view_raster_string_basemap_and_none_basemap(self):
        import leafmap.foliumap
        from geoai.utils import visualization

        fake_map = MagicMock()
        with patch.object(leafmap.foliumap, "Map", return_value=fake_map):
            visualization.view_raster("dummy.tif", basemap="OpenStreetMap")
            fake_map.add_basemap.assert_called_once_with("OpenStreetMap")

            fake_map.reset_mock()
            visualization.view_raster("dummy.tif", basemap=None)
            fake_map.add_basemap.assert_not_called()


class TestDeviceAutoHandling:
    def test_geoai_device_auto_does_not_raise(self, monkeypatch):
        from geoai.utils.device import get_device

        monkeypatch.setenv("GEOAI_DEVICE", "auto")
        dev = get_device()
        assert dev.type in ("cuda", "mps", "cpu", "xpu")

        monkeypatch.setenv("GEOAI_DEVICE", "AUTO")
        dev2 = get_device()
        assert dev2.type in ("cuda", "mps", "cpu", "xpu")


class TestEmbeddingsDownloadResolutionAndNodata:
    def test_download_google_satellite_embedding_default_resolution_is_none(self):
        import inspect
        from geoai.embeddings import download_google_satellite_embedding

        sig = inspect.signature(download_google_satellite_embedding)
        assert sig.parameters["resolution"].default is None


class TestTimmRegressFixes:
    def test_masked_loss_and_pooled_metric_ignore_nan_targets(self):
        import torch
        from geoai.timm_regress import PixelRegressionModel, _PooledRegressionMetric

        metric_rmse = _PooledRegressionMetric("rmse")
        preds = torch.tensor([[1.0, 100.0], [2.0, -500.0]])
        targets = torch.tensor([[1.0, float("nan")], [2.0, float("nan")]])

        metric_rmse.update(preds, targets)
        assert float(metric_rmse.compute()) == pytest.approx(0.0, abs=1e-6)

        model = PixelRegressionModel.__new__(PixelRegressionModel)
        torch.nn.Module.__init__(model)
        model.loss_fn = torch.nn.MSELoss()

        loss = model._compute_masked_loss(preds, targets)
        assert float(loss) == pytest.approx(0.0, abs=1e-6)

        all_nan_targets = torch.full_like(preds, float("nan"))
        preds_grad = preds.clone().requires_grad_(True)
        zero_loss = model._compute_masked_loss(preds_grad, all_nan_targets)
        assert float(zero_loss) == 0.0
        zero_loss.backward()
        assert preds_grad.grad is not None

    def test_pixel_regression_dataset_uint8_scales_by_255_and_keeps_nan_nodata(
        self, tmp_path
    ):
        from geoai.timm_regress import PixelRegressionDataset

        img = np.full((3, 16, 16), 255, dtype=np.uint8)
        tgt = np.full((1, 16, 16), 5.0, dtype=np.float32)
        tgt[0, 0, 0] = -9999.0

        img_path = _write_test_geotiff(tmp_path / "img.tif", img)
        tgt_path = _write_test_geotiff(tmp_path / "tgt.tif", tgt, nodata=-9999.0)

        ds = PixelRegressionDataset(
            image_paths=[str(img_path)],
            target_paths=[str(tgt_path)],
            normalize_input=True,
            image_mean=None,
            image_std=None,
        )
        x, y = ds[0]
        # 255 uint8 must scale to 1.0, not 255/10000 = 0.0255
        assert float(x.max()) == pytest.approx(1.0, abs=1e-5)
        assert np.isnan(float(y[0, 0]))
        assert float(y[1, 1]) == pytest.approx(5.0, abs=1e-5)


class TestESRGANFixes:
    def test_discriminator_outputs_raw_logits_and_supports_multichannel(self):
        import torch
        from geoai.esrgan import Discriminator

        dis_rgb = Discriminator(in_nc=3)
        assert not isinstance(dis_rgb.model[-1], torch.nn.Sigmoid)
        x = torch.randn(2, 3, 32, 32)
        out = dis_rgb(x)
        assert out.shape == (2, 1)

    def test_to_tensor_save_false_returns_non_empty_tensors(self, tmp_path):
        pytest.importorskip("osgeo.gdal")
        from geoai.esrgan import ESRGANDataPreprocess

        prep = ESRGANDataPreprocess.__new__(ESRGANDataPreprocess)
        prep.output_dir = str(tmp_path)
        prep.tile_size = 16
        prep.scale_factor = 2
        hr_dir = tmp_path / "target" / "1"
        lr_dir = tmp_path / "input" / "1"
        hr_dir.mkdir(parents=True)
        lr_dir.mkdir(parents=True)

        hr_arr = np.linspace(1.0, 10.0, 16 * 16, dtype=np.float32).reshape(1, 16, 16)
        lr_arr = np.linspace(1.0, 10.0, 8 * 8, dtype=np.float32).reshape(1, 8, 8)
        _write_test_geotiff(hr_dir / "tile_0_0.tif", hr_arr)
        _write_test_geotiff(lr_dir / "tile_0_0.tif", lr_arr)

        x_all, y_all = prep.to_tensor(
            save_tensor=False,
            data_augmentation=False,
            verbose=False,
            band=1,
        )
        assert x_all.shape == (1, 1, 16, 16)
        assert y_all.shape == (1, 1, 8, 8)


class TestConversionAndMetricsFixes:
    def test_bbox_to_xy_same_crs_returns_pixel_coords(self, tmp_path):
        from geoai.utils.conversion import bbox_to_xy

        data = np.zeros((1, 100, 100), dtype=np.uint8)
        tif = _write_test_geotiff(tmp_path / "grid.tif", data, crs="EPSG:4326")
        # Raster covers [-122.5, 37.7, -122.4, 37.8]
        px = bbox_to_xy(
            str(tif), [-122.48, 37.72, -122.42, 37.78], coord_crs="EPSG:4326"
        )
        assert px is not None
        assert len(px) == 4
        c1, r1, c2, r2 = [int(v) for v in px]
        assert 0 <= c1 < 100 and 0 <= c2 < 100
        assert 0 <= r1 < 100 and 0 <= r2 < 100

    def test_dict_to_rioxarray_12_bands_with_time_bounds(self):
        import torch
        from geoai.utils.conversion import dict_to_rioxarray

        bounds = SimpleNamespace(
            minx=0.0, maxx=10.0, miny=0.0, maxy=10.0, mint=0.0, maxt=1.0
        )
        tensor = torch.zeros((12, 8, 8), requires_grad=True)
        da = dict_to_rioxarray({"image": tensor, "bounds": bounds, "crs": "EPSG:4326"})
        assert da.dims == ("band", "y", "x")
        assert da.shape == (12, 8, 8)

    def test_dict_to_rioxarray_registers_rio_accessor_in_fresh_interpreter(self):
        repo_root = Path(__file__).resolve().parents[1]
        code = """
from types import SimpleNamespace

import numpy as np

from geoai.utils.conversion import dict_to_rioxarray

bounds = SimpleNamespace(minx=0.0, maxx=3.0, miny=0.0, maxy=2.0)
image = np.zeros((1, 2, 3), dtype=np.uint8)
result = dict_to_rioxarray(
    {"image": image, "bounds": bounds, "crs": "EPSG:4326"}
)
print(result.rio.crs)
"""
        env = os.environ.copy()
        env["PYTHONPATH"] = os.pathsep.join(
            filter(None, [str(repo_root), env.get("PYTHONPATH")])
        )
        proc = subprocess.run(
            [sys.executable, "-c", code],
            cwd=repo_root,
            env=env,
            capture_output=True,
            text=True,
            check=False,
            timeout=120,
        )

        assert (
            proc.returncode == 0
        ), f"Subprocess failed:\nSTDOUT: {proc.stdout}\nSTDERR: {proc.stderr}"
        assert proc.stdout.strip() == "EPSG:4326"

    def test_dict_to_rioxarray_2d_single_band(self):
        from affine import Affine
        from geoai.utils.conversion import dict_to_rioxarray

        image = np.array([[1, 2, 3], [4, 5, 6]], dtype=np.uint16)
        bounds = SimpleNamespace(minx=10.0, maxx=16.0, miny=20.0, maxy=24.0)

        da = dict_to_rioxarray({"image": image, "bounds": bounds, "crs": "EPSG:4326"})

        assert da.dims == ("band", "y", "x")
        assert da.shape == (1, 2, 3)
        np.testing.assert_array_equal(da.coords["band"].values, [1])
        np.testing.assert_array_equal(da.values, image[np.newaxis, ...])
        assert da.rio.crs == rasterio.crs.CRS.from_epsg(4326)
        assert da.rio.transform() == Affine(2.0, 0.0, 10.0, 0.0, -2.0, 24.0)

    def test_dict_to_image_writes_2d_single_band(self, tmp_path):
        from geoai.utils.conversion import dict_to_image

        image = np.array([[1, 2, 3], [4, 5, 6]], dtype=np.uint16)
        bounds = SimpleNamespace(minx=10.0, maxx=16.0, miny=20.0, maxy=24.0)
        output = tmp_path / "single-band.tif"

        result = dict_to_image(
            {"image": image, "bounds": bounds, "crs": "EPSG:4326"},
            output=str(output),
        )

        assert result == str(output)
        with rasterio.open(output) as src:
            assert src.count == 1
            np.testing.assert_array_equal(src.read(1), image)

    def test_dict_to_rioxarray_rejects_1d_image(self):
        from geoai.utils.conversion import dict_to_rioxarray

        bounds = SimpleNamespace(minx=0.0, maxx=1.0, miny=0.0, maxy=1.0)
        message = (
            r"accepted shapes: \(H, W\), \(C, H, W\), or \(T, C, H, W\); "
            r"got shape \(3,\)"
        )

        with pytest.raises(ValueError, match=message):
            dict_to_rioxarray(
                {"image": np.zeros(3), "bounds": bounds, "crs": "EPSG:4326"}
            )

    def test_dict_to_rioxarray_rejects_5d_image(self):
        from geoai.utils.conversion import dict_to_rioxarray

        bounds = SimpleNamespace(minx=0.0, maxx=1.0, miny=0.0, maxy=1.0)
        message = (
            r"accepted shapes: \(H, W\), \(C, H, W\), or \(T, C, H, W\); "
            r"got shape \(1, 1, 1, 1, 1\)"
        )

        with pytest.raises(ValueError, match=message):
            dict_to_rioxarray(
                {
                    "image": np.zeros((1, 1, 1, 1, 1)),
                    "bounds": bounds,
                    "crs": "EPSG:4326",
                }
            )

    def test_calc_iou_and_f1_respect_ignore_index(self):
        import torch
        from geoai.utils.metrics import calc_f1_score, calc_iou

        # Binary mode with ignore_index=255
        gt = np.array([[0, 1], [255, 255]], dtype=np.int32)
        pred = np.array([[0, 1], [1, 0]], dtype=np.int32)
        assert calc_iou(gt, pred, ignore_index=255) == pytest.approx(1.0, abs=1e-5)
        assert calc_f1_score(gt, pred, ignore_index=255) == pytest.approx(1.0, abs=1e-5)

        # Multi-class mode: prediction on ignored pixel must not become a false positive
        gt_mc = np.array([[0, 1], [255, 2]], dtype=np.int32)
        pred_mc = np.array([[0, 1], [1, 2]], dtype=np.int32)
        ious = calc_iou(gt_mc, pred_mc, num_classes=3, ignore_index=255)
        f1s = calc_f1_score(gt_mc, pred_mc, num_classes=3, ignore_index=255)
        assert ious[1] == pytest.approx(1.0, abs=1e-5)
        assert f1s[1] == pytest.approx(1.0, abs=1e-5)

        # Gradient-tracked tensors must not raise RuntimeError
        t_gt = torch.tensor([[0, 1]], dtype=torch.float32)
        t_pred = torch.tensor([[0.0, 1.0]], requires_grad=True)
        assert calc_iou(t_gt, t_pred) == pytest.approx(1.0, abs=1e-5)
        assert calc_f1_score(t_gt, t_pred) == pytest.approx(1.0, abs=1e-5)


def _make_strands_stubs():
    """Return lightweight module stubs for optional ``strands`` packages."""
    import types

    def _tool_decorator(*args, **kwargs):
        if args and callable(args[0]) and not kwargs:
            return args[0]

        def _wrap(fn):
            return fn

        return _wrap

    strands_mod = types.ModuleType("strands")
    strands_mod.Agent = type("Agent", (), {})
    strands_mod.tool = _tool_decorator

    models_pkg = types.ModuleType("strands.models")
    models_pkg.BedrockModel = type("BedrockModel", (), {})
    ollama_mod = types.ModuleType("strands.models.ollama")
    ollama_mod.OllamaModel = type("OllamaModel", (), {})
    openai_mod = types.ModuleType("strands.models.openai")
    openai_mod.OpenAIModel = type("OpenAIModel", (), {})
    anthropic_mod = types.ModuleType("strands.models.anthropic")
    anthropic_mod.AnthropicModel = type("AnthropicModel", (), {})
    gemini_mod = types.ModuleType("strands.models.gemini")
    gemini_mod.GeminiModel = type("GeminiModel", (), {})
    bedrock_mod = types.ModuleType("strands.models.bedrock")
    bedrock_mod.BedrockModel = models_pkg.BedrockModel

    botocore_mod = types.ModuleType("botocore")
    botocore_cfg_mod = types.ModuleType("botocore.config")
    botocore_cfg_mod.Config = type("Config", (), {"__init__": lambda self, **kw: None})

    return {
        "boto3": types.ModuleType("boto3"),
        "botocore": botocore_mod,
        "botocore.config": botocore_cfg_mod,
        "strands": strands_mod,
        "strands.models": models_pkg,
        "strands.models.ollama": ollama_mod,
        "strands.models.openai": openai_mod,
        "strands.models.anthropic": anthropic_mod,
        "strands.models.gemini": gemini_mod,
        "strands.models.bedrock": bedrock_mod,
    }


class TestAgentsFixes:
    def test_resolve_model_routes_bedrock_ids_with_colons_to_bedrock(self):
        import importlib
        import sys

        with patch.dict(sys.modules, _make_strands_stubs()):
            geo_agents = importlib.import_module("geoai.agents.geo_agents")
            with (
                patch.object(
                    geo_agents, "create_bedrock_model", return_value="bedrock"
                ) as mock_br,
                patch.object(
                    geo_agents, "create_ollama_model", return_value="ollama"
                ) as mock_ol,
            ):
                factory = geo_agents._resolve_model(
                    "anthropic.claude-3-5-sonnet-20241022-v2:0"
                )
                assert factory() == "bedrock"
                mock_br.assert_called_once()
                mock_ol.assert_not_called()

                factory_ol = geo_agents._resolve_model("llama3.1:8b")
                assert factory_ol() == "ollama"
                mock_ol.assert_called_once()

    def test_stac_agent_ask_does_not_repeat_stale_search_payload(self):
        import importlib
        import sys

        with patch.dict(sys.modules, _make_strands_stubs()):
            geo_agents = importlib.import_module("geoai.agents.geo_agents")
            STACAgent = geo_agents.STACAgent

            agent = STACAgent.__new__(STACAgent)
            stale_payload = json.dumps(
                {"query": {}, "collection": "naip", "items": [{"id": "old_item"}]}
            )
            agent.messages = [
                {
                    "role": "user",
                    "content": [
                        {
                            "toolResult": {
                                "status": "success",
                                "content": [{"text": stale_payload}],
                            }
                        }
                    ],
                }
            ]

            def _fake_call(prompt):
                agent.messages.append(
                    {"role": "assistant", "content": [{"text": "Collections list"}]}
                )
                return SimpleNamespace(final_text="Collections list", tool_results=[])

            with patch.object(STACAgent, "__call__", side_effect=_fake_call):
                reply = agent.ask("List available collections")

            assert reply == "Collections list"

    def test_catalog_and_stac_tools_escape_regex_and_parse_json_booleans(self):
        import importlib
        import sys
        import pandas as pd

        with patch.dict(sys.modules, _make_strands_stubs()):
            catalog_mod = importlib.import_module("geoai.agents.catalog_tools")
            stac_mod = importlib.import_module("geoai.agents.stac_tools")

            ct = catalog_mod.CatalogTools.__new__(catalog_mod.CatalogTools)
            df = pd.DataFrame(
                [
                    {
                        "id": "s2-l2a",
                        "title": "Sentinel-2 (L2A)",
                        "keywords": "optical",
                        "description": "Surface reflectance",
                        "type": "image_collection",
                        "provider": "ESA",
                    }
                ]
            )
            filtered = ct._search_dataframe(df, keywords="Sentinel-2 (L2A)")
            assert len(filtered) == 1

            st = stac_mod.STACTools(
                endpoint="https://planetarycomputer.microsoft.com/api/stac/v1"
            )
            with patch.object(
                stac_mod, "pc_stac_search", return_value=[]
            ) as mock_search:
                res = st.search_items(
                    collection="sentinel-2-l2a",
                    query='{"eo:cloud_cover": {"lt": 10}, "is_valid": true}',
                    limit="5",
                    max_items="2",
                )
                parsed = json.loads(res)
                assert "error" not in parsed
                assert mock_search.call_args.kwargs["query"] == {
                    "eo:cloud_cover": {"lt": 10},
                    "is_valid": True,
                }

    def test_timm_regress_custom_loss_excludes_nodata_from_denominator(self):
        import torch
        from geoai.timm_regress import PixelRegressionModel

        model = PixelRegressionModel.__new__(PixelRegressionModel)
        model.loss_fn = lambda p, t: ((p - t) ** 2).mean()
        preds = torch.tensor([[2.0, 100.0]])
        targets = torch.tensor([[0.0, float("nan")]])
        loss = model._compute_masked_loss(preds, targets)
        assert float(loss.item()) == pytest.approx(4.0)

    def test_timm_regress_uint32_nodata_mask_before_float32_cast(self, tmp_path):
        import rasterio
        from rasterio.transform import from_origin
        from geoai.timm_regress import RegressionDataset

        img_path = tmp_path / "img.tif"
        tgt_path = tmp_path / "tgt.tif"
        with rasterio.open(
            img_path,
            "w",
            driver="GTiff",
            height=2,
            width=2,
            count=3,
            dtype="uint8",
            crs="EPSG:32617",
            transform=from_origin(0, 2, 1, 1),
        ) as dst:
            dst.write(np.full((3, 2, 2), 100, dtype=np.uint8))

        arr = np.array([[16777216, 16777217], [10, 20]], dtype=np.uint32)
        with rasterio.open(
            tgt_path,
            "w",
            driver="GTiff",
            height=2,
            width=2,
            count=1,
            dtype="uint32",
            nodata=16777216,
            crs="EPSG:32617",
            transform=from_origin(0, 2, 1, 1),
        ) as dst:
            dst.write(arr, 1)

        ds = RegressionDataset([str(img_path)], [str(tgt_path)])
        _, tgt = ds[0]
        assert np.isnan(tgt[0, 0].item())
        assert not np.isnan(tgt[0, 1].item())
