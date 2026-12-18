"""Regression tests for issue #1108: SamGeo3 on CPU-only systems.

Meta's published ``sam3`` package hardcodes ``device="cuda"`` during model
construction, raising ``AssertionError: Torch not compiled with CUDA enabled``
on CPU-only PyTorch. These tests cover automatic backend selection/fallback to
``transformers``, explicit device validation, UI syncing, and error help.
"""

import sys
import types
from unittest.mock import MagicMock

import pytest
from PyQt6.QtWidgets import QApplication

from geoai.core import samgeo_outputs as so
from geoai.core import venv_manager
from geoai.core.samgeo_subprocess import SamGeoSubprocessClient
from geoai.dialogs import samgeo
from geoai.workers import samgeo_worker


def _fake_torch(
    *,
    cuda_available=False,
    mps_available=False,
    version="2.15.0+cpu",
    cuda_version=None,
):
    torch = types.ModuleType("torch")
    torch.__version__ = version
    torch.version = types.SimpleNamespace(cuda=cuda_version)
    backends = types.ModuleType("torch.backends")
    mps = types.ModuleType("torch.backends.mps")
    mps.is_available = lambda: mps_available
    backends.mps = mps
    torch.backends = backends
    torch.cuda = types.SimpleNamespace(is_available=lambda: cuda_available)
    return torch


def _install_torch(monkeypatch, torch):
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setitem(sys.modules, "torch.backends", torch.backends)


# ---------------------------------------------------------------------------
# Worker: device validation and backend resolution
# ---------------------------------------------------------------------------


def test_resolve_sam3_backend_switches_meta_to_transformers_on_cpu(monkeypatch):
    monkeypatch.setattr(samgeo_worker, "_transformers_sam3_available", lambda: True)

    backend, note = samgeo_worker._resolve_sam3_backend("meta", "cpu")

    assert backend == "transformers"
    assert note is not None
    assert "transformers" in note
    assert "cpu" in note


def test_resolve_sam3_backend_switches_meta_to_transformers_on_mps(monkeypatch):
    monkeypatch.setattr(samgeo_worker, "_transformers_sam3_available", lambda: True)

    backend, note = samgeo_worker._resolve_sam3_backend("meta", "mps")

    assert backend == "transformers"
    assert note is not None
    assert "mps" in note


@pytest.mark.parametrize("device", ["cuda", "cuda:0"])
def test_resolve_sam3_backend_keeps_meta_on_cuda(device):
    backend, note = samgeo_worker._resolve_sam3_backend("meta", device)

    assert backend == "meta"
    assert note is None


def test_resolve_sam3_backend_keeps_explicit_transformers():
    backend, note = samgeo_worker._resolve_sam3_backend("transformers", "cpu")

    assert backend == "transformers"
    assert note is None


def test_resolve_sam3_backend_raises_when_transformers_unavailable(monkeypatch):
    monkeypatch.setattr(samgeo_worker, "_transformers_sam3_available", lambda: False)

    with pytest.raises(RuntimeError, match=r"transformers.*>=5\.0\.0"):
        samgeo_worker._resolve_sam3_backend("meta", "cpu")


@pytest.mark.parametrize("device", ["cuda", "cuda:0"])
def test_validate_requested_device_rejects_unavailable_cuda(monkeypatch, device):
    _install_torch(monkeypatch, _fake_torch(cuda_available=False))

    with pytest.raises(RuntimeError, match="CUDA device was requested"):
        samgeo_worker._validate_requested_device(device)


def test_validate_requested_device_rejects_unavailable_mps(monkeypatch):
    _install_torch(monkeypatch, _fake_torch(mps_available=False))

    with pytest.raises(RuntimeError, match="MPS device was requested"):
        samgeo_worker._validate_requested_device("mps")


@pytest.mark.parametrize("device", [None, "auto", "cpu"])
def test_validate_requested_device_allows_auto_and_cpu_without_cuda(
    monkeypatch, device
):
    _install_torch(monkeypatch, _fake_torch(cuda_available=False))

    samgeo_worker._validate_requested_device(device)


def test_handle_init_switches_meta_to_transformers_on_cpu_only_torch(monkeypatch):
    _install_torch(monkeypatch, _fake_torch(cuda_available=False))
    monkeypatch.setattr(samgeo_worker, "_ensure_pkg_resources_shim", lambda: False)
    monkeypatch.setattr(samgeo_worker, "_transformers_sam3_available", lambda: True)

    calls = []

    class FakeSamGeo3:
        def __init__(self, **kwargs):
            calls.append(kwargs)
            self.masks = None

        def set_image(self, *_a, **_k):
            pass

    fake_samgeo = types.ModuleType("samgeo")
    fake_samgeo.SamGeo3 = FakeSamGeo3
    monkeypatch.setitem(sys.modules, "samgeo", fake_samgeo)
    monkeypatch.setitem(samgeo_worker._STATE, "sam", None)

    result = samgeo_worker._handle_init(
        {
            "action": "init",
            "model_version": "SamGeo3 (SAM3)",
            "backend": "meta",
            "device": "auto",
            "confidence": 0.5,
            "enable_interactive": True,
        }
    )

    assert len(calls) == 1
    assert calls[0]["backend"] == "transformers"
    assert calls[0]["device"] == "cpu"
    assert result["backend"] == "transformers"
    assert result["device"] == "cpu"
    assert result["backend_note"]
    assert "transformers" in result["backend_note"]


def test_handle_init_switches_meta_to_transformers_when_cpu_explicit_with_gpu(
    monkeypatch,
):
    _install_torch(
        monkeypatch,
        _fake_torch(cuda_available=True, version="2.14.1+cu126", cuda_version="12.6"),
    )
    monkeypatch.setattr(samgeo_worker, "_ensure_pkg_resources_shim", lambda: False)
    monkeypatch.setattr(samgeo_worker, "_transformers_sam3_available", lambda: True)

    calls = []

    class FakeSamGeo3:
        def __init__(self, **kwargs):
            calls.append(kwargs)
            self.masks = None

    fake_samgeo = types.ModuleType("samgeo")
    fake_samgeo.SamGeo3 = FakeSamGeo3
    monkeypatch.setitem(sys.modules, "samgeo", fake_samgeo)

    result = samgeo_worker._handle_init(
        {
            "action": "init",
            "model_version": "SamGeo3 (SAM3)",
            "backend": "meta",
            "device": "cpu",
            "confidence": 0.5,
            "enable_interactive": True,
        }
    )

    assert calls[0]["backend"] == "transformers"
    assert calls[0]["device"] == "cpu"
    assert result["backend"] == "transformers"


def test_subprocess_client_stores_effective_backend_device_and_note(monkeypatch):
    client = SamGeoSubprocessClient("SamGeo3 (SAM3)", "meta", None, 0.5, True)
    monkeypatch.setattr(client, "_start_process_locked", lambda: None)
    monkeypatch.setattr(client, "_is_running", lambda: False)
    monkeypatch.setattr(
        client,
        "_request_locked",
        lambda req, timeout=None: {
            "status": "ready",
            "model_name": "SamGeo3",
            "backend": "transformers",
            "device": "cpu",
            "backend_note": (
                "Meta SAM 3 backend requires CUDA; switched to "
                "'transformers' backend for cpu."
            ),
            "mask_count": 0,
            "supported_methods": ["set_image", "generate_masks"],
        },
    )

    client.initialize()

    assert client.model_name == "SamGeo3"
    # Requested policy stays intact across worker restarts.
    assert client.backend == "meta"
    assert client.device is None
    # Effective values from the worker are stored separately.
    assert client.effective_backend == "transformers"
    assert client.effective_device == "cpu"
    assert client.backend_note is not None
    assert "transformers" in client.backend_note


# ---------------------------------------------------------------------------
# Dialog defaults, UI sync, in-process worker, and CUDA error help
# ---------------------------------------------------------------------------


def test_default_sam3_backend_picks_transformers_without_cuda(monkeypatch):
    monkeypatch.setattr(samgeo.sys, "platform", "win32")
    monkeypatch.setattr(venv_manager, "_read_cuda_flag", lambda: "cpu")
    assert samgeo._default_sam3_backend() == "transformers"

    monkeypatch.setattr(venv_manager, "_read_cuda_flag", lambda: "cuda_fallback")
    assert samgeo._default_sam3_backend() == "transformers"

    monkeypatch.setattr(venv_manager, "_read_cuda_flag", lambda: None)
    monkeypatch.setattr(venv_manager, "detect_nvidia_gpu", lambda: (False, {}))
    assert samgeo._default_sam3_backend() == "transformers"


def test_default_sam3_backend_picks_meta_with_cuda(monkeypatch):
    monkeypatch.setattr(samgeo.sys, "platform", "win32")
    monkeypatch.setattr(venv_manager, "_read_cuda_flag", lambda: "cuda")
    assert samgeo._default_sam3_backend() == "meta"

    monkeypatch.setattr(venv_manager, "_read_cuda_flag", lambda: None)
    monkeypatch.setattr(
        venv_manager, "detect_nvidia_gpu", lambda: (True, {"name": "RTX 4090"})
    )
    assert samgeo._default_sam3_backend() == "meta"


def test_default_sam3_backend_picks_transformers_on_macos(monkeypatch):
    monkeypatch.setattr(samgeo.sys, "platform", "darwin")
    assert samgeo._default_sam3_backend() == "transformers"


@pytest.fixture(scope="module")
def qapp():
    app = QApplication.instance() or QApplication([])
    yield app


def test_panel_switches_backend_when_cpu_device_selected(qapp, monkeypatch):
    monkeypatch.setattr(venv_manager, "venv_exists", lambda *_a, **_k: False)
    monkeypatch.setattr(samgeo, "_default_sam3_backend", lambda: "meta")
    dock = samgeo.SamGeoDockWidget(MagicMock())
    try:
        assert dock.backend_combo.currentText() == "meta"

        dock.device_combo.setCurrentText("cpu")
        assert dock.backend_combo.currentText() == "transformers"

        # Returning to auto/cuda restores the remembered 'meta' selection.
        dock.device_combo.setCurrentText("auto")
        assert dock.backend_combo.currentText() == "meta"

        dock.device_combo.setCurrentText("mps")
        assert dock.backend_combo.currentText() == "transformers"

        # A manual backend edit clears the auto-switch memory.
        dock._on_backend_activated(dock.backend_combo.currentIndex())
        dock.device_combo.setCurrentText("cuda")
        assert dock.backend_combo.currentText() == "transformers"
    finally:
        dock.cleanup()


def test_on_model_loaded_reports_effective_backend_without_overwriting_combo(
    qapp, monkeypatch
):
    monkeypatch.setattr(venv_manager, "venv_exists", lambda *_a, **_k: False)
    monkeypatch.setattr(samgeo, "_default_sam3_backend", lambda: "meta")
    dock = samgeo.SamGeoDockWidget(MagicMock())
    logged = []
    monkeypatch.setattr(
        dock, "log_message", lambda msg, level=None: logged.append((msg, level))
    )
    try:
        fake_model = types.SimpleNamespace(
            backend="meta",
            device=None,
            effective_backend="transformers",
            effective_device="cpu",
            backend_note=(
                "Meta SAM 3 backend requires CUDA; switched to "
                "'transformers' backend for cpu."
            ),
            supports_method=lambda _name: True,
        )
        dock.on_model_loaded(fake_model, "SamGeo3")

        assert dock.backend_combo.currentText() == "meta"
        assert "transformers, cpu" in dock.model_status.text()
        assert any("transformers" in msg for msg, _ in logged)
    finally:
        dock.cleanup()


def test_in_process_worker_switches_meta_to_transformers_on_cpu(qapp, monkeypatch):
    monkeypatch.setattr(samgeo, "_use_samgeo_subprocess", lambda: False)
    monkeypatch.setattr(samgeo, "ensure_pkg_resources", lambda: False)
    _install_torch(monkeypatch, _fake_torch(cuda_available=False))
    monkeypatch.setattr(samgeo_worker, "_transformers_sam3_available", lambda: True)

    calls = []

    class FakeSamGeo3:
        def __init__(self, **kwargs):
            calls.append(kwargs)
            self.backend = kwargs["backend"]
            self.device = kwargs["device"]

    fake_samgeo = types.ModuleType("samgeo")
    fake_samgeo.SamGeo3 = FakeSamGeo3
    monkeypatch.setitem(sys.modules, "samgeo", fake_samgeo)

    worker = samgeo.SamGeoModelLoadWorker("SamGeo3 (SAM3)", "meta", "cpu", 0.5, True)
    loaded = []
    errors = []
    worker.finished.connect(lambda model, name: loaded.append((model, name)))
    worker.error.connect(errors.append)

    worker.run()

    assert errors == []
    assert len(loaded) == 1
    model, model_name = loaded[0]
    assert model_name == "SamGeo3"
    assert calls[0]["backend"] == "transformers"
    assert calls[0]["device"] == "cpu"
    assert getattr(model, "backend_note", None)


@pytest.mark.parametrize(
    "message",
    [
        "Torch not compiled with CUDA enabled",
        "No CUDA GPUs are available",
        "Found no NVIDIA driver on your system.",
    ],
)
def test_cuda_unavailable_help_matches_cuda_errors(message):
    help_text = so.cuda_unavailable_help(message)

    assert help_text is not None
    assert "transformers" in help_text
    assert "cpu" in help_text


@pytest.mark.parametrize(
    "message",
    [
        "401 Client Error: Unauthorized for url https://huggingface.co/facebook/sam3",
        "File not found: /tmp/image.tif",
        "",
        None,
    ],
)
def test_cuda_unavailable_help_ignores_other_errors(message):
    assert so.cuda_unavailable_help(message) is None


def test_on_model_load_error_shows_cuda_help_dialog(qapp, monkeypatch):
    monkeypatch.setattr(venv_manager, "venv_exists", lambda *_a, **_k: False)
    dock = samgeo.SamGeoDockWidget(MagicMock())
    dialogs = []
    monkeypatch.setattr(
        samgeo.QMessageBox,
        "critical",
        lambda parent, title, text: dialogs.append((title, text)),
    )
    try:
        dock.on_model_load_error("Torch not compiled with CUDA enabled")

        assert len(dialogs) == 1
        title, text = dialogs[0]
        assert "CUDA" in title
        assert "transformers" in text
        assert "Torch not compiled with CUDA enabled" in text
    finally:
        dock.cleanup()
