"""Regression tests for Issue #1039 Batch 5 (Performance, Modularity & Packaging)."""

from __future__ import annotations

import importlib
import os
import pickle
import sys
import tomllib
import types
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
import torch
import torch.nn as nn

REPO_ROOT = Path(__file__).resolve().parent.parent
QGIS_PLUGIN_DIR = REPO_ROOT / "qgis_plugin"


def _write_test_geotiff(
    path: Path,
    width: int = 32,
    height: int = 32,
    bands: int = 3,
    crs: str = "EPSG:3857",
) -> Path:
    """Create a small synthetic GeoTIFF for testing."""
    import rasterio
    from rasterio.transform import from_origin

    transform = from_origin(0, height, 1, 1)
    data = np.full((bands, height, width), 120, dtype=np.uint8)
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        height=height,
        width=width,
        count=bands,
        dtype="uint8",
        crs=crs,
        transform=transform,
    ) as dst:
        dst.write(data)
    return path


@contextmanager
def _qgis_plugin_import_context():
    """Load qgis_plugin/geoai modules in isolation without requiring QGIS."""
    saved_modules = dict(sys.modules)
    saved_path = list(sys.path)

    qgis_mod = types.ModuleType("qgis")
    qgis_mod.__path__ = []
    qgis_core = MagicMock()
    qgis_core.__spec__ = None
    qgis_core.Qgis = types.SimpleNamespace(Info=0, Warning=1, Critical=2, Success=3)
    qgis_mod.core = qgis_core

    geoai_pkg = types.ModuleType("geoai")
    geoai_pkg.__path__ = [str(QGIS_PLUGIN_DIR / "geoai")]

    try:
        for key in [
            k for k in list(sys.modules) if k == "geoai" or k.startswith("geoai.")
        ]:
            sys.modules.pop(key, None)
        sys.modules["qgis"] = qgis_mod
        sys.modules["qgis.core"] = qgis_core
        sys.modules["geoai"] = geoai_pkg
        sys.path.insert(0, str(QGIS_PLUGIN_DIR))
        yield
    finally:
        for key in list(sys.modules):
            if key not in saved_modules:
                sys.modules.pop(key, None)
        sys.modules.update(saved_modules)
        sys.path[:] = saved_path


# ===========================================================================
# 1. Batch inference model reuse (classify, object_detect, dinov3, rfdetr)
# ===========================================================================


def test_classify_images_loads_model_once_across_multiple_images(tmp_path):
    """classify_images must load the TorchGeo checkpoint once and reuse it."""
    pytest.importorskip("rasterio")
    from geoai import classify

    img1 = _write_test_geotiff(tmp_path / "a.tif", width=16, height=16)
    img2 = _write_test_geotiff(tmp_path / "b.tif", width=16, height=16)
    img3 = _write_test_geotiff(tmp_path / "c.tif", width=16, height=16)
    out_dir = tmp_path / "out"

    class _FakeSegModel:
        def __init__(self):
            self.predict_calls = 0

        def eval(self):
            return self

        def to(self, _device):
            return self

        def predict(self, batch_tensor):
            self.predict_calls += 1
            b, _, h, w = batch_tensor.shape
            logits = torch.zeros((b, 2, h, w), dtype=torch.float32)
            logits[:, 1, :, :] = 2.0
            return logits

    fake_model = _FakeSegModel()
    fake_task = types.SimpleNamespace(model=fake_model)

    load_spy = MagicMock(return_value=fake_task)
    fake_trainers = types.ModuleType("torchgeo.trainers")
    fake_trainers.SemanticSegmentationTask = types.SimpleNamespace(
        load_from_checkpoint=load_spy
    )
    fake_torchgeo = types.ModuleType("torchgeo")
    fake_torchgeo.trainers = fake_trainers

    with (
        patch.dict(
            sys.modules,
            {"torchgeo": fake_torchgeo, "torchgeo.trainers": fake_trainers},
        ),
        patch("geoai.utils.device.get_device", return_value=torch.device("cpu")),
    ):
        outputs = classify.classify_images(
            [str(img1), str(img2), str(img3)],
            model_path="dummy.ckpt",
            output_dir=str(out_dir),
            chip_size=16,
            overlap=0,
            batch_size=1,
        )

    assert len(outputs) == 3
    for out_path in outputs:
        assert os.path.exists(out_path)
    assert load_spy.call_count == 1
    assert fake_model.predict_calls == 3


def test_batch_multiclass_detection_loads_model_once_across_images(tmp_path):
    """batch_multiclass_detection must load detector weights once per batch."""
    from geoai import object_detect

    img_paths = [
        str(_write_test_geotiff(tmp_path / f"img_{i}.tif", width=16, height=16))
        for i in range(3)
    ]
    ckpt_path = tmp_path / "detector.pth"
    ckpt_path.write_bytes(b"placeholder")
    out_dir = tmp_path / "det_out"

    fake_state_dict = {
        "roi_heads.box_predictor.cls_score.weight": torch.zeros((4, 8)),
    }
    fake_model = MagicMock(name="detector_model")
    seen_models = []

    def _fake_infer(model, geotiff_path, output_path, **_kwargs):
        seen_models.append(model)
        return (output_path, 0.01, [])

    with (
        patch.object(
            object_detect, "_load_detector_state_dict", return_value=fake_state_dict
        ) as spy_state,
        patch.object(
            object_detect, "get_detection_model", return_value=fake_model
        ) as spy_model,
        patch.object(
            object_detect,
            "multiclass_detection_inference_on_geotiff",
            side_effect=_fake_infer,
        ) as spy_infer,
    ):
        results = object_detect.batch_multiclass_detection(
            image_paths=img_paths,
            output_dir=str(out_dir),
            model_path=str(ckpt_path),
            device=torch.device("cpu"),
            visualize=False,
            cleanup=False,
        )

    assert len(results) == 3
    assert spy_state.call_count == 1
    assert spy_model.call_count == 1
    assert fake_model.load_state_dict.call_count == 1
    assert spy_infer.call_count == 3
    assert all(m is fake_model for m in seen_models)


def test_dinov3_batch_similarity_analysis_caches_patch_features(tmp_path):
    """batch_similarity_analysis must extract DINOv3 features once for all query points."""
    pytest.importorskip("rasterio")
    from PIL import Image
    from geoai.dinov3 import DINOv3GeoProcessor

    img_path = _write_test_geotiff(tmp_path / "scene.tif", width=32, height=32)
    out_dir = tmp_path / "sim_out"

    proc = object.__new__(DINOv3GeoProcessor)
    proc.device = torch.device("cpu")
    proc.patch_size = 16
    proc.embed_dim = 8

    # Deterministic (4, 4, 8) patch feature grid
    torch.manual_seed(0)
    fake_features = torch.randn(4, 4, 8)
    fake_pil = Image.fromarray(np.zeros((64, 64, 3), dtype=np.uint8))

    with (
        patch.object(proc, "load_image", wraps=proc.load_image) as spy_load,
        patch.object(
            proc, "preprocess_image_for_dinov3", return_value=fake_pil
        ) as spy_preproc,
        patch.object(
            proc, "extract_features", return_value=(fake_features, 4, 4)
        ) as spy_extract,
    ):
        results = proc.batch_similarity_analysis(
            input_path=str(img_path),
            query_points=[(4.0, 4.0), (16.0, 16.0), (28.0, 28.0)],
            output_dir=str(out_dir),
            target_size=64,
        )

    assert len(results) == 3
    assert spy_extract.call_count == 1
    assert spy_load.call_count == 1
    assert spy_preproc.call_count == 1
    # Distinct query points should map to distinct patch coordinates
    coords = [r["patch_coords"] for r in results]
    assert len(set(coords)) == 3


def test_rfdetr_defers_mask_vectorization_until_after_nms(tmp_path):
    """Suppressed overlapping RF-DETR-Seg detections must never be polygonized."""
    pytest.importorskip("geopandas")
    pytest.importorskip("rasterio")
    pytest.importorskip("torchvision")

    from geoai import rfdetr

    # 96x64 image with window_size=64, overlap=32 produces 2 overlapping tiles:
    # tile 0 at x=0..64 and tile 1 at x=32..96.
    img_path = _write_test_geotiff(tmp_path / "overlap.tif", width=96, height=64)

    class _Det:
        def __init__(self, xyxy, confidence, mask):
            self.xyxy = np.asarray(xyxy, dtype=float)
            self.confidence = np.asarray(confidence, dtype=float)
            self.class_id = np.array([0], dtype=int)
            self.mask = mask[np.newaxis, ...]

    class _TwoTileModel:
        class_names = ["building"]

        def __init__(self):
            self.call_idx = 0

        def predict(self, images, threshold=0.5):
            outputs = []
            for _ in images:
                if self.call_idx == 0:
                    # Global x in [36, 56], y in [10, 30], high score 0.95
                    m = np.zeros((64, 64), dtype=bool)
                    m[10:30, 36:56] = True
                    outputs.append(_Det([[36, 10, 56, 30]], [0.95], m))
                else:
                    # Same object in tile 1 (x_offset=32): local x in [4, 24], lower score 0.60
                    m = np.zeros((64, 64), dtype=bool)
                    m[10:30, 4:24] = True
                    outputs.append(_Det([[4, 10, 24, 30]], [0.60], m))
                self.call_idx += 1
            return outputs

    real_vectorize = rfdetr._mask_to_georeferenced_geometry
    with (
        patch.object(rfdetr, "RFDETR_AVAILABLE", True),
        patch.object(rfdetr, "_create_rfdetr_model", return_value=_TwoTileModel()),
        patch.object(
            rfdetr, "_mask_to_georeferenced_geometry", wraps=real_vectorize
        ) as spy_vec,
    ):
        gdf = rfdetr.rfdetr_segment(
            str(img_path),
            model_variant="seg-medium",
            window_size=64,
            overlap=32,
            nms_threshold=0.3,
            batch_size=1,
        )

    # 2 raw detections across the 2 tiles collapse to 1 after NMS, so mask
    # polygonization must run only once (never on the suppressed duplicate).
    assert len(gdf) == 1
    assert spy_vec.call_count == 1
    assert gdf.iloc[0]["area_pixels"] == 400
    assert gdf.geometry.iloc[0].area == 400
    assert gdf.iloc[0]["confidence"] == pytest.approx(0.95)


def test_rfdetr_detect_batch_reuses_model_across_images(tmp_path):
    """rfdetr_detect_batch must instantiate the RF-DETR model only once."""
    pytest.importorskip("geopandas")
    pytest.importorskip("rasterio")
    pytest.importorskip("torchvision")

    from geoai import rfdetr

    img1 = _write_test_geotiff(tmp_path / "img1.tif", width=32, height=32)
    img2 = _write_test_geotiff(tmp_path / "img2.tif", width=32, height=32)

    class _EmptyDet:
        xyxy = np.empty((0, 4), dtype=float)
        confidence = np.empty((0,), dtype=float)
        class_id = np.empty((0,), dtype=int)
        mask = None

    class _FakeModel:
        class_names = ["obj"]

        def __init__(self):
            self.predict_calls = 0

        def predict(self, images, threshold=0.5):
            self.predict_calls += 1
            return [_EmptyDet() for _ in images]

    fake_model = _FakeModel()
    with (
        patch.object(rfdetr, "RFDETR_AVAILABLE", True),
        patch.object(
            rfdetr, "_create_rfdetr_model", return_value=fake_model
        ) as spy_create,
    ):
        combined = rfdetr.rfdetr_detect_batch(
            [str(img1), str(img2)],
            model_variant="base",
            window_size=32,
            overlap=0,
            batch_size=1,
        )

    assert spy_create.call_count == 1
    assert fake_model.predict_calls == 2
    assert "source_file" in combined.columns


# ===========================================================================
# 2. Shared helpers: geoai._loss and geoai._geo_vision
# ===========================================================================


def test_safe_cross_entropy_loss_all_ignored_and_pickle():
    """SafeCrossEntropyLoss handles all-ignored batches, reduction='none', and pickling."""
    from geoai._loss import SafeCrossEntropyLoss

    # Standard batch matches nn.CrossEntropyLoss
    logits = torch.randn(2, 4, 8, 8, requires_grad=True)
    targets = torch.randint(0, 4, (2, 8, 8))
    targets[0, 0, 0] = -100
    weight = torch.tensor([1.0, 1.5, 2.0, 0.5])

    loss_fn = SafeCrossEntropyLoss(weight=weight, ignore_index=-100, reduction="mean")
    ref_fn = nn.CrossEntropyLoss(weight=weight, ignore_index=-100, reduction="mean")
    assert torch.allclose(loss_fn(logits, targets), ref_fn(logits, targets))

    # All-ignored batch with negative ignore_index (-100) returns finite zero with grad
    logits_ign = torch.randn(2, 3, 4, 4, requires_grad=True)
    all_ignored = torch.full((2, 4, 4), -100, dtype=torch.long)
    out_mean = SafeCrossEntropyLoss(ignore_index=-100, reduction="mean")(
        logits_ign, all_ignored
    )
    assert out_mean.shape == ()
    assert torch.isfinite(out_mean)
    assert out_mean.item() == 0.0
    out_mean.backward()
    assert logits_ign.grad is not None
    assert torch.isfinite(logits_ign.grad).all()
    assert torch.all(logits_ign.grad == 0.0)

    # reduction="none" on all-ignored batch with custom ignore_index=255
    logits_none = torch.randn(2, 3, 4, 4, requires_grad=True)
    all_255 = torch.full((2, 4, 4), 255, dtype=torch.long)
    out_none = SafeCrossEntropyLoss(ignore_index=255, reduction="none")(
        logits_none, all_255
    )
    assert out_none.shape == (2, 4, 4)
    assert torch.isfinite(out_none).all()
    assert torch.all(out_none == 0.0)
    out_none.sum().backward()
    assert logits_none.grad is not None
    assert torch.all(logits_none.grad == 0.0)

    # Pickle round-trip
    restored = pickle.loads(pickle.dumps(loss_fn))
    assert isinstance(restored, SafeCrossEntropyLoss)
    assert restored.ignore_index == -100
    assert restored.reduction == "mean"
    assert torch.allclose(restored.weight, weight)
    assert torch.allclose(restored(logits, targets), loss_fn(logits, targets))

    # Invalid reduction raises ValueError
    with pytest.raises(ValueError, match="Invalid reduction"):
        SafeCrossEntropyLoss(reduction="invalid")


def test_geo_vision_tile_grid_nms_and_non_mutating_normalization():
    """Shared geoai._geo_vision helpers behave accurately and do not mutate inputs."""
    from geoai._geo_vision import (
        box_iou_xyxy,
        compute_tile_grid,
        nms_boxes,
        normalize_percentile_uint8,
    )

    # compute_tile_grid: small image, edge clamping, full coverage, validation
    assert compute_tile_grid(120, 80, tile_size=256, overlap=32) == [(0, 0, 120, 80)]
    assert compute_tile_grid(0, 100, tile_size=64, overlap=0) == []

    tiles = compute_tile_grid(1000, 750, tile_size=512, overlap=64)
    covered = np.zeros((750, 1000), dtype=bool)
    for x0, y0, x1, y1 in tiles:
        assert 0 <= x0 < x1 <= 1000
        assert 0 <= y0 < y1 <= 750
        covered[y0:y1, x0:x1] = True
    assert covered.all()

    with pytest.raises(ValueError):
        compute_tile_grid(100, 100, tile_size=0, overlap=0)
    with pytest.raises(ValueError):
        compute_tile_grid(100, 100, tile_size=64, overlap=64)

    # box_iou_xyxy
    assert box_iou_xyxy((0, 0, 10, 10), (0, 0, 10, 10)) == pytest.approx(1.0)
    assert box_iou_xyxy((0, 0, 10, 10), (20, 20, 30, 30)) == pytest.approx(0.0)
    assert box_iou_xyxy((0, 0, 10, 10), (5, 0, 15, 10)) == pytest.approx(1.0 / 3.0)
    assert box_iou_xyxy((0, 0, 0, 0), (0, 0, 0, 0)) == 0.0

    # nms_boxes: score-sorted suppression keeps highest score regardless of input order
    dets = [
        {"id": "low", "bbox": [0, 0, 10, 10], "score": 0.4},
        {"id": "high", "bbox": [0, 0, 10, 10], "score": 0.95},
        {"id": "far", "bbox": [50, 50, 60, 60], "score": 0.7},
    ]
    kept = nms_boxes(dets, iou_threshold=0.5, score_key="score", box_key="bbox")
    assert [d["id"] for d in kept] == ["high", "far"]

    # Flat coordinate keys (used by MoondreamGeo)
    flat_dets = [
        {
            "id": "low",
            "x_min": 0.1,
            "y_min": 0.1,
            "x_max": 0.3,
            "y_max": 0.3,
            "score": 0.5,
        },
        {
            "id": "high",
            "x_min": 0.1,
            "y_min": 0.1,
            "x_max": 0.3,
            "y_max": 0.3,
            "score": 0.9,
        },
    ]
    kept_flat = nms_boxes(flat_dets, iou_threshold=0.5, box_key=None)
    assert [d["id"] for d in kept_flat] == ["high"]

    # normalize_percentile_uint8: non-mutating across float32, uint16, and uint8
    src_f32 = np.linspace(0.0, 10000.0, 3 * 32 * 32, dtype=np.float32).reshape(
        3, 32, 32
    )
    src_f32[0, 0, 0] = np.nan
    snapshot = src_f32.copy()

    norm = normalize_percentile_uint8(src_f32, low=2.0, high=98.0)
    assert norm.dtype == np.uint8
    assert norm.shape == src_f32.shape
    np.testing.assert_array_equal(
        np.isnan(src_f32), np.isnan(snapshot), err_msg="Input NaN pattern mutated"
    )
    np.testing.assert_array_equal(
        src_f32[~np.isnan(src_f32)],
        snapshot[~np.isnan(snapshot)],
        err_msg="Input float32 array was mutated",
    )

    src_u8 = np.arange(64, dtype=np.uint8).reshape(8, 8)
    out_u8 = normalize_percentile_uint8(src_u8)
    assert out_u8 is not src_u8
    np.testing.assert_array_equal(out_u8, src_u8)


# ===========================================================================
# 3. Modular optional extras in pyproject.toml
# ===========================================================================


def test_pyproject_modular_optional_extras_valid_toml():
    """pyproject.toml must parse cleanly and define modular optional dependency groups."""
    from packaging.requirements import Requirement

    with open(REPO_ROOT / "pyproject.toml", "rb") as f:
        data = tomllib.load(f)

    assert "dependencies" in data["project"]["dynamic"]
    extras = data["project"]["optional-dependencies"]

    for group in ("viz", "download", "caption", "onnx", "all"):
        assert group in extras, f"Missing optional-dependencies group '{group}'"
        assert isinstance(extras[group], list) and len(extras[group]) > 0
        for spec in extras[group]:
            req = Requirement(spec)
            assert req.name

    assert any(Requirement(s).name == "localtileserver" for s in extras["viz"])
    assert any(Requirement(s).name == "contextily" for s in extras["viz"])
    assert any(Requirement(s).name == "pystac-client" for s in extras["download"])
    assert any(Requirement(s).name == "planetary-computer" for s in extras["download"])
    assert any(Requirement(s).name == "spacy" for s in extras["caption"])
    assert any(Requirement(s).name == "transformers" for s in extras["caption"])
    assert any(Requirement(s).name == "onnxscript" for s in extras["onnx"])
    assert any(Requirement(s).name == "onnxruntime" for s in extras["onnx"])

    all_reqs = [Requirement(s) for s in extras["all"]]
    self_refs = [r for r in all_reqs if r.name == "geoai-py"]
    assert len(self_refs) == 1
    assert {"extra", "viz", "download", "caption", "onnx"}.issubset(
        set(self_refs[0].extras)
    )


# ===========================================================================
# 4. QGIS venv_manager modularization and backward-compatible re-exports
# ===========================================================================


def test_qgis_venv_manager_reexports_extracted_submodules():
    """venv_manager must re-export all extracted constants, network, and path helpers."""
    with _qgis_plugin_import_context():
        venv_constants = importlib.import_module("geoai.core.venv_constants")
        venv_network = importlib.import_module("geoai.core.venv_network")
        venv_paths = importlib.import_module("geoai.core.venv_paths")
        venv_manager = importlib.import_module("geoai.core.venv_manager")

        for name in (
            "PYTHON_VERSION",
            "CACHE_DIR",
            "VENV_DIR",
            "REQUIRED_PACKAGES",
            "DEPS_HASH_FILE",
            "CUDA_FLAG_FILE",
            "_CUDA_DRIVER_REQUIREMENTS",
            "_UV_MULTI_INDEX_STRATEGY",
            "_get_required_packages",
            "_get_required_packages_for_platform",
            "get_qgis_dependency_specs",
            "format_dependency_resolution_diagnostic",
            "_normalize_dist_name",
            "_compare_versions",
            "_version_satisfies",
            "_package_dir_name",
        ):
            assert getattr(venv_manager, name) is getattr(venv_constants, name)

        for name in (
            "_PipResult",
            "_parse_pip_download_line",
            "_is_ssl_error",
            "_is_network_error",
            "_is_proxy_auth_error",
            "_is_antivirus_error",
            "_is_hash_mismatch",
            "_truncate_error",
            "_get_pip_ssl_flags",
            "_get_uv_ssl_flags",
            "_get_uv_insecure_host_flags",
            "_get_pip_proxy_args",
            "_get_windows_dll_setup_code",
            "_is_insecure_tls_allowed",
            "_classify_batch_error",
            "_is_ssl_module_missing",
        ):
            assert getattr(venv_manager, name) is getattr(venv_network, name)

        for name in (
            "_is_python_executable_name",
            "_is_macos_qgis_app_bundle_python",
            "_is_qgis_fallback_python",
            "_qgis_dll_directories",
        ):
            assert getattr(venv_manager, name) is getattr(venv_paths, name)

        # Wrapper functions honor monkeypatched VENV_DIR / CACHE_DIR cleanly
        assert venv_manager._is_ssl_error("CERTIFICATE_VERIFY_FAILED") is True
        assert venv_manager._version_satisfies("2.5.0", ">=2.0.0") is True
        assert venv_manager._is_python_executable_name("/usr/bin/python3.12") is True


def test_qgis_venv_manager_loads_standalone_via_spec_from_file_location():
    """venv_manager.py must load cleanly without a parent package (used by CI resolver)."""
    import importlib.util

    with _qgis_plugin_import_context():
        venv_manager_path = QGIS_PLUGIN_DIR / "geoai" / "core" / "venv_manager.py"
        spec = importlib.util.spec_from_file_location(
            "geoai_qgis_venv_manager_standalone_test", venv_manager_path
        )
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = mod
        spec.loader.exec_module(mod)

        specs = mod.get_qgis_dependency_specs(
            platform_name="win32", python_version="3.12", include_python=False
        )
        assert any(s.startswith("geoai-py") for s in specs)
        assert mod._is_ssl_error("CERTIFICATE_VERIFY_FAILED") is True
        assert mod._is_python_executable_name("/usr/bin/python3.12") is True


def test_moondream_apply_nms_uses_score_sorted_order():
    """MoondreamGeo._apply_nms must keep the higher-scoring overlapping box."""
    from geoai.moondream import MoondreamGeo

    proc = object.__new__(MoondreamGeo)
    # The second box has a larger y2 (0.55 > 0.50) so the legacy y2-sorted NMS
    # would have kept it despite its much lower score. Score-sorted NMS keeps
    # the higher-scoring box instead.
    detections = [
        {
            "id": "lower_score_lower_edge",
            "x_min": 0.10,
            "y_min": 0.10,
            "x_max": 0.50,
            "y_max": 0.55,
            "score": 0.40,
        },
        {
            "id": "higher_score",
            "x_min": 0.10,
            "y_min": 0.10,
            "x_max": 0.50,
            "y_max": 0.50,
            "score": 0.95,
        },
    ]
    kept = proc._apply_nms(detections, iou_threshold=0.5)
    assert [d["id"] for d in kept] == ["higher_score"]


def test_rfdetr_detect_batch_warns_when_model_and_constructor_kwargs_both_passed(
    tmp_path,
):
    """Passing both a pre-loaded model and constructor kwargs emits a UserWarning."""
    pytest.importorskip("geopandas")
    pytest.importorskip("rasterio")
    pytest.importorskip("torchvision")

    from geoai import rfdetr

    img = _write_test_geotiff(tmp_path / "single.tif", width=32, height=32)

    class _EmptyDet:
        xyxy = np.empty((0, 4), dtype=float)
        confidence = np.empty((0,), dtype=float)
        class_id = np.empty((0,), dtype=int)
        mask = None

    class _FakeModel:
        class_names = ["obj"]

        def predict(self, images, threshold=0.5):
            return [_EmptyDet() for _ in images]

    with patch.object(rfdetr, "RFDETR_AVAILABLE", True):
        with pytest.warns(UserWarning, match="Ignoring model constructor kwargs"):
            rfdetr.rfdetr_detect_batch(
                [str(img)],
                model_variant="base",
                window_size=32,
                overlap=0,
                batch_size=1,
                model=_FakeModel(),
                resolution=560,
            )


def test_safe_cross_entropy_loss_float16_all_ignored_does_not_overflow():
    """Large float16 all-ignored logits must produce finite zero without fp16 sum overflow."""
    from geoai._loss import SafeCrossEntropyLoss

    # (1, 2, 256, 256) of ones sums to 131072 > float16 max (65504), so naive
    # input.sum() * 0.0 would overflow to inf * 0.0 = NaN.
    logits = torch.ones((1, 2, 256, 256), dtype=torch.float16, requires_grad=True)
    targets = torch.full((1, 256, 256), -100, dtype=torch.long)

    loss_mean = SafeCrossEntropyLoss(ignore_index=-100, reduction="mean")(
        logits, targets
    )
    assert loss_mean.dtype == torch.float16
    assert torch.isfinite(loss_mean)
    assert float(loss_mean) == 0.0
    loss_mean.backward()
    assert logits.grad is not None
    assert torch.isfinite(logits.grad).all()
    assert torch.all(logits.grad == 0)

    logits_none = torch.ones((1, 2, 256, 256), dtype=torch.float16, requires_grad=True)
    loss_none = SafeCrossEntropyLoss(ignore_index=-100, reduction="none")(
        logits_none, targets
    )
    assert loss_none.shape == (1, 256, 256)
    assert loss_none.dtype == torch.float16
    assert torch.isfinite(loss_none).all()
    assert torch.all(loss_none == 0)


def test_classify_image_moves_reused_task_to_target_device_and_signature(tmp_path):
    """classify_image places pre-loaded tasks on the resolved device and sets eval mode."""
    import inspect

    pytest.importorskip("rasterio")
    from geoai import classify

    # classify_images exposes explicit task and device parameters
    sig = inspect.signature(classify.classify_images)
    assert "task" in sig.parameters
    assert "device" in sig.parameters

    img = _write_test_geotiff(tmp_path / "img.tif", width=16, height=16)
    out_path = tmp_path / "out.tif"
    moved_devices = []
    eval_called = []

    class _SpySegModel:
        def eval(self):
            eval_called.append(True)
            return self

        def to(self, dev):
            moved_devices.append(dev)
            return self

        def predict(self, batch_tensor):
            b, _, h, w = batch_tensor.shape
            return torch.zeros((b, 2, h, w), dtype=torch.float32)

    preloaded_task = types.SimpleNamespace(model=_SpySegModel())
    target_device = torch.device("cpu")
    classify.classify_image(
        str(img),
        model_path="unused.ckpt",
        output_path=str(out_path),
        chip_size=16,
        overlap=0,
        batch_size=1,
        task=preloaded_task,
        device=target_device,
    )
    assert eval_called == [True]
    assert moved_devices == [target_device]

    # Missing both model_path and task raises ValueError
    with pytest.raises(ValueError, match="Either model_path or task"):
        classify.classify_image(str(img))
    with pytest.raises(ValueError, match="Either model_path or task"):
        classify.classify_images([str(img)], output_dir=str(tmp_path / "empty_out"))

    # Bad model_path fails fast before iterating over images (loaded once, not per image)
    with patch.object(
        classify,
        "_load_classification_task",
        side_effect=FileNotFoundError("missing checkpoint"),
    ) as spy_load:
        with pytest.raises(FileNotFoundError, match="missing checkpoint"):
            classify.classify_images(
                [str(img), str(img)],
                model_path="bad.ckpt",
                output_dir=str(tmp_path / "fail_out"),
            )
        assert spy_load.call_count == 1


def test_moondream_normalize_image_preserves_global_hwc_stretching():
    """HWC inputs in MoondreamGeo._normalize_image keep global percentile stretching."""
    from geoai.moondream import MoondreamGeo

    proc = object.__new__(MoondreamGeo)
    hwc = np.empty((8, 8, 3), dtype=np.uint16)
    hwc[:, :, 0] = 1000
    hwc[:, :, 1] = 2000
    hwc[:, :, 2] = 3000

    out = proc._normalize_image(hwc)
    assert out.dtype == np.uint8
    assert out.shape == (8, 8, 3)
    assert int(out[0, 0, 0]) == 0
    assert 126 <= int(out[0, 0, 1]) <= 128
    assert int(out[0, 0, 2]) == 255

    # Explicit channel_first resolves ambiguous 3x3x3 shapes cleanly
    from geoai._geo_vision import normalize_percentile_uint8

    cube = np.arange(27, dtype=np.float32).reshape(3, 3, 3)
    chw = normalize_percentile_uint8(cube, low=0.0, high=100.0, channel_first=True)
    hwc_norm = normalize_percentile_uint8(
        cube, low=0.0, high=100.0, channel_first=False
    )
    # In CHW, each [i, :, :] slice spans 0..255; in HWC, each [:, :, i] slice spans 0..255
    assert int(chw[0, 0, 0]) == 0 and int(chw[0, 2, 2]) == 255
    assert int(hwc_norm[0, 0, 0]) == 0 and int(hwc_norm[2, 2, 0]) == 255


def test_rfdetr_deferred_mask_crop_owns_memory_not_tile_view(tmp_path):
    """Tight crops retained before NMS must copy memory so tile mask stacks can be freed."""
    pytest.importorskip("geopandas")
    pytest.importorskip("rasterio")
    pytest.importorskip("torchvision")

    from geoai import rfdetr

    img_path = _write_test_geotiff(tmp_path / "fullwidth.tif", width=32, height=32)

    class _Det:
        def __init__(self):
            self.xyxy = np.array([[0.0, 4.0, 32.0, 16.0]], dtype=float)
            self.confidence = np.array([0.9], dtype=float)
            self.class_id = np.array([0], dtype=int)
            # Full-width mask (spans all 32 columns), which is C-contiguous as a view
            m = np.zeros((32, 32), dtype=bool)
            m[4:16, 0:32] = True
            self.mask = m[np.newaxis, ...]

    class _Model:
        class_names = ["road"]

        def predict(self, images, threshold=0.5):
            return [_Det() for _ in images]

    seen_masks = []
    real_vec = rfdetr._mask_to_georeferenced_geometry

    def _spy_vec(mask, *args, **kwargs):
        seen_masks.append(mask)
        return real_vec(mask, *args, **kwargs)

    with (
        patch.object(rfdetr, "RFDETR_AVAILABLE", True),
        patch.object(rfdetr, "_create_rfdetr_model", return_value=_Model()),
        patch.object(rfdetr, "_mask_to_georeferenced_geometry", side_effect=_spy_vec),
    ):
        gdf = rfdetr.rfdetr_segment(
            str(img_path),
            model_variant="seg-medium",
            window_size=32,
            overlap=0,
            batch_size=1,
        )

    assert len(gdf) == 1
    assert len(seen_masks) == 1
    assert seen_masks[0].base is None
    assert seen_masks[0].flags["C_CONTIGUOUS"]


def test_venv_constants_diagnostic_points_to_venv_constants_file():
    """Dependency resolution diagnostic must point users to venv_constants.py."""
    with _qgis_plugin_import_context():
        venv_manager = importlib.import_module("geoai.core.venv_manager")
        msg = venv_manager.format_dependency_resolution_diagnostic(
            "No solution found for torch",
            package_specs=["torch>=2.0.0"],
            python_version="3.12",
            platform_name="win32",
        )
        assert "venv_constants.py" in msg
