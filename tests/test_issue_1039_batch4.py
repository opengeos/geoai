"""Regression tests for Issue #1039 Batch 4 (Security, Packaging, CI/CD & QGIS Plugin)."""

from __future__ import annotations

import ast
import importlib
import importlib.util
import io
import os
import re
import subprocess
import sys
import tomllib
import types
import warnings
import zipfile
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
QGIS_PLUGIN_DIR = REPO_ROOT / "qgis_plugin"


def _load_script_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class _FakeSignal:
    def __init__(self):
        self._slots = []

    def connect(self, slot):
        self._slots.append(slot)

    def disconnect(self):
        self._slots.clear()

    def emit(self, *args):
        for slot in list(self._slots):
            slot(*args)


class _FakeQThreadFinishedDescriptor:
    def __get__(self, instance, owner=None):
        if instance is None:
            return self
        return instance._native_finished


class _FakeQThread:
    finished = _FakeQThreadFinishedDescriptor()

    def __init__(self, parent=None):
        self._native_finished = _FakeSignal()
        self._running = False

    def isRunning(self):
        return self._running


@contextmanager
def _qgis_plugin_import_context():
    """Load qgis_plugin/geoai modules in isolation without requiring QGIS or PyQt6."""
    saved_modules = dict(sys.modules)
    saved_path = list(sys.path)

    qgis_mod = types.ModuleType("qgis")
    qgis_mod.__path__ = []
    qgis_pyqt = types.ModuleType("qgis.PyQt")
    qgis_pyqt.__path__ = []

    qtcore = types.ModuleType("qgis.PyQt.QtCore")
    qtcore.QThread = _FakeQThread
    qtcore.Qt = MagicMock()
    qtcore.QUrl = lambda u: u
    qtcore.QTimer = MagicMock
    qtcore.pyqtSignal = lambda *a, **kw: _FakeSignal()
    qtcore.pyqtSlot = lambda *a, **kw: (lambda fn: fn)

    def _core_getattr(name: str):
        cls = type(name, (), {"__init__": lambda self, *a, **k: None})
        setattr(qtcore, name, cls)
        return cls

    qtcore.__getattr__ = _core_getattr

    qtnet = types.ModuleType("qgis.PyQt.QtNetwork")
    qtnet.QNetworkRequest = lambda u: u

    qtwidgets = types.ModuleType("qgis.PyQt.QtWidgets")

    def _widget_getattr(name: str):
        cls = type(name, (), {"__init__": lambda self, *a, **k: None})
        setattr(qtwidgets, name, cls)
        return cls

    qtwidgets.__getattr__ = _widget_getattr

    qtgui = types.ModuleType("qgis.PyQt.QtGui")

    def _gui_getattr(name: str):
        cls = type(name, (), {"__init__": lambda self, *a, **k: None})
        setattr(qtgui, name, cls)
        return cls

    qtgui.__getattr__ = _gui_getattr

    qgis_core = MagicMock()
    qgis_core.__spec__ = None
    qgis_core.Qgis = types.SimpleNamespace(Info=0, Warning=1, Critical=2, Success=3)
    qgis_gui = MagicMock()
    qgis_gui.__spec__ = None
    qgis_utils = MagicMock()
    qgis_utils.__spec__ = None

    qgis_mod.PyQt = qgis_pyqt
    qgis_mod.core = qgis_core
    qgis_mod.gui = qgis_gui
    qgis_mod.utils = qgis_utils
    qgis_pyqt.QtCore = qtcore
    qgis_pyqt.QtNetwork = qtnet
    qgis_pyqt.QtWidgets = qtwidgets
    qgis_pyqt.QtGui = qtgui

    try:
        for key in [
            k for k in list(sys.modules) if k == "geoai" or k.startswith("geoai.")
        ]:
            sys.modules.pop(key, None)
        sys.modules["qgis"] = qgis_mod
        sys.modules["qgis.PyQt"] = qgis_pyqt
        sys.modules["qgis.PyQt.QtCore"] = qtcore
        sys.modules["qgis.PyQt.QtNetwork"] = qtnet
        sys.modules["qgis.PyQt.QtWidgets"] = qtwidgets
        sys.modules["qgis.PyQt.QtGui"] = qtgui
        sys.modules["qgis.core"] = qgis_core
        sys.modules["qgis.gui"] = qgis_gui
        sys.modules["qgis.utils"] = qgis_utils
        sys.path.insert(0, str(QGIS_PLUGIN_DIR))
        yield
    finally:
        for key in list(sys.modules):
            if key not in saved_modules:
                sys.modules.pop(key, None)
        sys.modules.update(saved_modules)
        sys.path[:] = saved_path


# ===========================================================================
# 1. package_plugin.verify_zip
# ===========================================================================


def test_package_plugin_verify_zip_passes_valid_archive(tmp_path):
    pkg = _load_script_module(
        "geoai_package_plugin_test", QGIS_PLUGIN_DIR / "package_plugin.py"
    )
    zip_path = tmp_path / "good.zip"
    with zipfile.ZipFile(zip_path, "w") as zf:
        zf.writestr("geoai/metadata.txt", "version=1.9.2\n")
        zf.writestr("geoai/__init__.py", "# init\n")
        zf.writestr("geoai/geoai_plugin.py", "# plugin\n")

    pkg.verify_zip(zip_path)


@pytest.mark.parametrize(
    "bad_member,expected_fragment",
    [
        ("geoai/__pycache__/mod.cpython-312.pyc", "__pycache__"),
        ("__MACOSX/geoai/._metadata.txt", "__MACOSX"),
        ("geoai/.git/config", ".git"),
        ("geoai/dialogs/ui_panel.py", "ui_*.py"),
        ("geoai/resources_rc.py", "resources_rc.py"),
    ],
)
def test_package_plugin_verify_zip_raises_on_forbidden_entries(
    tmp_path, bad_member, expected_fragment
):
    pkg = _load_script_module(
        "geoai_package_plugin_test", QGIS_PLUGIN_DIR / "package_plugin.py"
    )
    zip_path = tmp_path / "bad.zip"
    with zipfile.ZipFile(zip_path, "w") as zf:
        zf.writestr("geoai/metadata.txt", "version=1.9.2\n")
        zf.writestr("geoai/__init__.py", "# init\n")
        zf.writestr(bad_member, "bad")

    with pytest.raises(RuntimeError, match=re.escape(expected_fragment)):
        pkg.verify_zip(zip_path)


@pytest.mark.parametrize("missing_file", ["geoai/metadata.txt", "geoai/__init__.py"])
def test_package_plugin_verify_zip_raises_on_missing_required_file(
    tmp_path, missing_file
):
    pkg = _load_script_module(
        "geoai_package_plugin_test", QGIS_PLUGIN_DIR / "package_plugin.py"
    )
    zip_path = tmp_path / "missing.zip"
    all_required = {
        "geoai/metadata.txt": "version=1.9.2\n",
        "geoai/__init__.py": "# init\n",
    }
    with zipfile.ZipFile(zip_path, "w") as zf:
        for name, content in all_required.items():
            if name != missing_file:
                zf.writestr(name, content)

    with pytest.raises(RuntimeError, match=re.escape(missing_file)):
        pkg.verify_zip(zip_path)


# ===========================================================================
# 2. Packaging, Dockerfile, and CI workflow hardening
# ===========================================================================


def test_pyproject_uv_constraints_in_sync_with_requirements_and_no_flake8():
    data = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    assert "flake8" not in data.get("tool", {})

    constraints = set(data["tool"]["uv"]["constraint-dependencies"])
    req_lines = {
        line.strip()
        for line in (REPO_ROOT / "requirements.txt")
        .read_text(encoding="utf-8")
        .splitlines()
        if line.strip() and not line.strip().startswith("#")
    }
    for pinned in ("aiohttp>=3.14.5", "requests>=2.34.2", "cryptography>=51.0.1"):
        assert pinned in constraints
        assert pinned in req_lines


def test_dockerfile_cleans_wildcard_egg_info():
    text = (REPO_ROOT / "Dockerfile").read_text(encoding="utf-8")
    assert "rm -rf /home/jovyan/geoai/*.egg-info" in text
    assert "rm -rf /home/jovyan/geoai/geoai.egg-info" not in text


def test_workflows_pin_third_party_actions_and_enable_uv_cache():
    draft_pdf = (REPO_ROOT / ".github" / "workflows" / "draft-pdf.yml").read_text(
        encoding="utf-8"
    )
    assert "openjournals/openjournals-draft-action@master" not in draft_pdf
    assert re.search(r"openjournals/openjournals-draft-action@[0-9a-f]{40}", draft_pdf)

    docker_pub = (REPO_ROOT / ".github" / "workflows" / "docker-publish.yml").read_text(
        encoding="utf-8"
    )
    for action in (
        "docker/login-action",
        "docker/metadata-action",
        "docker/build-push-action",
    ):
        assert re.search(rf"{re.escape(action)}@[0-9a-f]{{40}}", docker_pub)
        assert not re.search(rf"{re.escape(action)}@v\d+", docker_pub)

    for wf_name in (
        "ubuntu.yml",
        "macos.yml",
        "windows.yml",
        "docs.yml",
        "docs-build.yml",
        "subpackages.yml",
        "minimal-import.yml",
    ):
        wf_text = (REPO_ROOT / ".github" / "workflows" / wf_name).read_text(
            encoding="utf-8"
        )
        assert "enable-cache: true" in wf_text, f"{wf_name} missing enable-cache: true"
        assert "enable-cache: false" not in wf_text

    qgis_wf = yaml.safe_load(
        (REPO_ROOT / ".github" / "workflows" / "qgis-plugin.yml").read_text(
            encoding="utf-8"
        )
    )
    on_block = qgis_wf.get("on", qgis_wf.get(True))
    assert on_block["push"]["branches"] == ["main"]

    docs_build = (REPO_ROOT / ".github" / "workflows" / "docs-build.yml").read_text(
        encoding="utf-8"
    )
    assert "pytest tests" not in docs_build

    windows_wf = yaml.safe_load(
        (REPO_ROOT / ".github" / "workflows" / "windows.yml").read_text(
            encoding="utf-8"
        )
    )
    win_pytest_steps = [
        step
        for step in windows_wf["jobs"]["test-windows"]["steps"]
        if isinstance(step.get("run"), str) and "-m pytest" in step["run"]
    ]
    assert len(win_pytest_steps) == 2
    for step in win_pytest_steps:
        assert len([ln for ln in step["run"].splitlines() if "-m pytest" in ln]) == 1


# ===========================================================================
# 3. geoai/utils/models.py, geoai/universat.py, geoai/moondream.py
# ===========================================================================


def test_models_uses_safe_torch_load_without_raw_torch_load():
    models_path = REPO_ROOT / "geoai" / "utils" / "models.py"
    src = models_path.read_text(encoding="utf-8")
    tree = ast.parse(src, filename=str(models_path))
    raw_torch_loads = [
        node.lineno
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "load"
        and isinstance(node.func.value, ast.Name)
        and node.func.value.id == "torch"
    ]
    assert raw_torch_loads == [], f"Found raw torch.load on lines {raw_torch_loads}"

    from geoai.utils import models
    from geoai._torch_io import _safe_torch_load

    assert models._safe_torch_load is _safe_torch_load


def test_universat_setup_verifies_commit_appends_sys_path_and_no_dynamo_mutation(
    tmp_path, monkeypatch
):
    from geoai import universat

    cache_dir = tmp_path / "UniverSat"
    src_dir = cache_dir / "src"
    src_dir.mkdir(parents=True)

    monkeypatch.setattr(universat, "UNIVERSAT_CACHE_DIR", str(cache_dir))
    monkeypatch.setattr(universat, "_repo_ready", False)
    monkeypatch.setattr(universat.shutil, "which", lambda _name: "/usr/bin/git")

    # 1) Mismatched cached HEAD commit raises RuntimeError.
    monkeypatch.setattr(
        universat.subprocess,
        "run",
        lambda cmd, **_kw: subprocess.CompletedProcess(
            cmd, 0, stdout="deadbeef\n", stderr=""
        ),
    )
    with pytest.raises(RuntimeError, match="expected pinned commit"):
        universat._setup()

    # 2) Matching cached HEAD loads explicitly from UNIVERSAT_CACHE_DIR / cache_src
    # even when a competing hubconf.py / modality_registry.py sits at sys.path[0],
    # preserves sys.path[0], does not pollute sys.modules["hubconf"], and does not
    # mutate torch._dynamo.
    (cache_dir / "hubconf.py").write_text(
        "class UniverSat:\n    marker = 'pinned-checkout'\n", encoding="utf-8"
    )
    (src_dir / "modality_registry.py").write_text(
        "WAVELENGTHS = {'s2': [0.5]}\n", encoding="utf-8"
    )
    stray_dir = tmp_path / "stray_cwd"
    stray_dir.mkdir()
    (stray_dir / "hubconf.py").write_text(
        "# competing module without UniverSat\nWRONG = True\n", encoding="utf-8"
    )
    (stray_dir / "modality_registry.py").write_text(
        "WAVELENGTHS = {'wrong': [999.0]}\n", encoding="utf-8"
    )
    monkeypatch.setattr(
        universat.subprocess,
        "run",
        lambda cmd, **_kw: subprocess.CompletedProcess(
            cmd, 0, stdout=f"{universat.UNIVERSAT_PINNED_COMMIT}\n", stderr=""
        ),
    )

    tracked_modules = (
        "hubconf",
        "modality_registry",
        universat._UNIVERSAT_HUBCONF_MODULE,
        universat._UNIVERSAT_MODALITY_MODULE,
    )
    sentinel = object()
    saved_modules = {name: sys.modules.get(name, sentinel) for name in tracked_modules}
    saved_globals = {
        "UniverSat": universat.UniverSat,
        "hubconf": universat.hubconf,
        "WAVELENGTHS": universat.WAVELENGTHS,
        "_repo_ready": universat._repo_ready,
    }
    orig_path = list(sys.path)
    monkeypatch.setattr(sys, "path", [str(stray_dir)] + list(orig_path))
    for name in tracked_modules:
        sys.modules.pop(name, None)

    import torch._dynamo

    orig_disable = torch._dynamo.config.disable
    try:
        torch._dynamo.config.disable = False
        universat._setup()
        assert universat.UniverSat.marker == "pinned-checkout"
        assert universat.WAVELENGTHS == {"s2": [0.5]}
        assert "hubconf" not in sys.modules
        assert "modality_registry" not in sys.modules
        assert sys.path[0] == str(stray_dir)
        assert sys.path[-2:] == [str(cache_dir), str(src_dir)]
        assert torch._dynamo.config.disable is False
    finally:
        torch._dynamo.config.disable = orig_disable
        for name, prev in saved_modules.items():
            if prev is sentinel:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = prev
        universat.UniverSat = saved_globals["UniverSat"]
        universat.hubconf = saved_globals["hubconf"]
        universat.WAVELENGTHS = saved_globals["WAVELENGTHS"]
        universat._repo_ready = saved_globals["_repo_ready"]


def test_moondream_no_import_verbosity_mutation_and_custom_repo_trust_opt_in():
    src = (REPO_ROOT / "geoai" / "moondream.py").read_text(encoding="utf-8")
    assert "hf_logging.set_verbosity_error()" not in src

    from geoai.moondream import MoondreamGeo

    fake_auto_model = MagicMock()
    with patch.dict(
        "sys.modules",
        {"transformers": MagicMock(AutoModelForCausalLM=fake_auto_model)},
    ):
        # Pinned default vikhyatk/moondream2 works seamlessly with trust_remote_code=True
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            MoondreamGeo(device="cpu")
        assert (
            fake_auto_model.from_pretrained.call_args.kwargs["trust_remote_code"]
            is True
        )
        assert not [w for w in caught if issubclass(w.category, UserWarning)]

        # Unpinned custom repo disables trust_remote_code by default and warns
        fake_auto_model.reset_mock()
        with pytest.warns(UserWarning, match="trust_remote_code=True"):
            MoondreamGeo(model_name="other-org/custom-moondream", device="cpu")
        assert (
            fake_auto_model.from_pretrained.call_args.kwargs["trust_remote_code"]
            is False
        )

        # Explicit trust_remote_code=True opt-in is respected
        fake_auto_model.reset_mock()
        with pytest.warns(UserWarning, match="without a pinned revision"):
            MoondreamGeo(
                model_name="other-org/custom-moondream",
                device="cpu",
                trust_remote_code=True,
            )
        assert (
            fake_auto_model.from_pretrained.call_args.kwargs["trust_remote_code"]
            is True
        )


def test_moondream_convenience_functions_forward_trust_remote_code():
    import numpy as np
    from geoai import moondream

    dummy_img = np.zeros((16, 16, 3), dtype=np.uint8)
    fake_proc = MagicMock()
    fake_proc.caption.return_value = {"caption": "ok"}
    fake_proc.query.return_value = {"answer": "yes"}
    fake_proc.detect.return_value = {"objects": []}
    fake_proc.point.return_value = {"points": []}
    fake_proc.detect_sliding_window.return_value = {"objects": []}
    fake_proc.point_sliding_window.return_value = {"points": []}
    fake_proc.query_sliding_window.return_value = {"answer": "yes", "tile_answers": []}
    fake_proc.caption_sliding_window.return_value = {
        "caption": "ok",
        "tile_captions": [],
    }

    with patch.object(moondream, "MoondreamGeo", return_value=fake_proc) as mock_cls:
        moondream.moondream_caption(
            dummy_img,
            model_name="other-org/custom",
            device="cpu",
            trust_remote_code=True,
            stream=True,
        )
        assert mock_cls.call_args.kwargs["trust_remote_code"] is True
        assert "trust_remote_code" not in fake_proc.caption.call_args.kwargs
        assert fake_proc.caption.call_args.kwargs["stream"] is True

        mock_cls.reset_mock()
        moondream.moondream_query(
            "What?",
            dummy_img,
            model_name="other-org/custom",
            device="cpu",
            trust_remote_code=True,
            stream=False,
        )
        assert mock_cls.call_args.kwargs["trust_remote_code"] is True
        assert "trust_remote_code" not in fake_proc.query.call_args.kwargs

        mock_cls.reset_mock()
        moondream.moondream_detect(
            dummy_img,
            "tree",
            model_name="other-org/custom",
            device="cpu",
            trust_remote_code=False,
        )
        assert mock_cls.call_args.kwargs["trust_remote_code"] is False
        assert "trust_remote_code" not in fake_proc.detect.call_args.kwargs

        mock_cls.reset_mock()
        moondream.moondream_point(
            dummy_img,
            "tree",
            model_name="other-org/custom",
            device="cpu",
            trust_remote_code=True,
        )
        assert mock_cls.call_args.kwargs["trust_remote_code"] is True
        assert "trust_remote_code" not in fake_proc.point.call_args.kwargs

        for fn, args, method_name in [
            (
                moondream.moondream_detect_sliding_window,
                (dummy_img, "tree"),
                "detect_sliding_window",
            ),
            (
                moondream.moondream_point_sliding_window,
                (dummy_img, "tree"),
                "point_sliding_window",
            ),
            (
                moondream.moondream_query_sliding_window,
                ("What?", dummy_img),
                "query_sliding_window",
            ),
            (
                moondream.moondream_caption_sliding_window,
                (dummy_img,),
                "caption_sliding_window",
            ),
        ]:
            mock_cls.reset_mock()
            fn(
                *args,
                model_name="other-org/custom",
                device="cpu",
                trust_remote_code=True,
            )
            assert mock_cls.call_args.kwargs["trust_remote_code"] is True
            assert (
                "trust_remote_code"
                not in getattr(fake_proc, method_name).call_args.kwargs
            )


# ===========================================================================
# 4. QGIS Plugin Hardening (thread_utils, processing_monitor, python_manager,
#    uv_manager, venv_manager, worker_common, deepforest_worker)
# ===========================================================================


def test_qgis_thread_utils_releases_shadowed_finished_thread():
    with _qgis_plugin_import_context():
        thread_utils = importlib.import_module("geoai.core.thread_utils")

        class ShadowedWorker(_FakeQThread):
            def __init__(self):
                super().__init__()
                self.finished = _FakeSignal()
                self.error = _FakeSignal()
                self._running = True

        worker = ShadowedWorker()
        live = set()
        thread_utils.keep_thread_alive(worker, live_threads=live)
        assert worker in live

        # Native QThread.finished releases the thread even when custom finished never fires
        worker._running = False
        worker._native_finished.emit()
        assert worker not in live


def test_qgis_processing_monitor_cleanup_stops_timer_and_removes_listener():
    with _qgis_plugin_import_context():
        pm_dialog = importlib.import_module("geoai.dialogs.processing_monitor")

        dock = object.__new__(pm_dialog.ProcessingMonitorDockWidget)
        dock._timer = MagicMock()
        dock._monitor = MagicMock()

        dock.cleanup()
        dock._timer.stop.assert_called_once()
        expected_listener = getattr(dock, "_on_monitor_changed", dock.refresh)
        dock._monitor.remove_listener.assert_called_once_with(expected_listener)


def test_qgis_python_and_uv_managers_fail_closed_when_asset_missing_from_known_sha256(
    tmp_path,
):
    with _qgis_plugin_import_context():
        python_manager = importlib.import_module("geoai.core.python_manager")
        uv_manager = importlib.import_module("geoai.core.uv_manager")

        unregistered = tmp_path / "unknown-asset.tar.gz"
        unregistered.write_bytes(b"untrusted")
        with pytest.raises(ValueError, match="No trusted SHA-256 checksum registered"):
            python_manager.verify_known_asset_sha256(
                str(unregistered), "unknown-asset.tar.gz", python_manager.KNOWN_SHA256
            )
        assert not unregistered.exists()

        unregistered_uv = tmp_path / "unknown-uv.tar.gz"
        unregistered_uv.write_bytes(b"untrusted-uv")
        with pytest.raises(ValueError, match="No trusted SHA-256 checksum registered"):
            python_manager.verify_known_asset_sha256(
                str(unregistered_uv), "unknown-uv.tar.gz", uv_manager.KNOWN_SHA256
            )
        assert not unregistered_uv.exists()

        # Python 3.14 falls back cleanly to verified 3.13.1 asset in KNOWN_SHA256
        with patch.object(
            python_manager, "get_qgis_python_version", return_value=(3, 14)
        ):
            assert python_manager.get_target_standalone_python_version() == (3, 13)
            assert python_manager.get_python_full_version() == "3.13.1"
            url = python_manager.get_download_url()
            assert os.path.basename(url) in python_manager.KNOWN_SHA256


def test_qgis_venv_manager_tls_retry_requires_explicit_opt_in(monkeypatch):
    with _qgis_plugin_import_context():
        venv_manager = importlib.import_module("geoai.core.venv_manager")

        monkeypatch.delenv("GEOAI_ALLOW_INSECURE_TLS", raising=False)
        calls = []
        monkeypatch.setattr(
            venv_manager,
            "_run_pip_install",
            lambda **kw: (
                calls.append(kw["cmd"]) or venv_manager._PipResult(0, "ok", "")
            ),
        )

        ssl_err = venv_manager._PipResult(1, "", "CERTIFICATE_VERIFY_FAILED")
        out = venv_manager._retry_uv_install_with_insecure_hosts(
            result=ssl_err,
            cmd=["uv", "pip", "install", "torch"],
            timeout=5,
            env={},
            subprocess_kwargs={},
            label="torch",
            progress_start=0,
            progress_end=10,
        )
        assert out is ssl_err
        assert calls == []

        # Opt-in via GEOAI_ALLOW_INSECURE_TLS=1 enables retry
        monkeypatch.setenv("GEOAI_ALLOW_INSECURE_TLS", "1")
        out_opt = venv_manager._retry_pip_install_with_insecure_hosts(
            result=ssl_err,
            cmd=["python", "-m", "pip", "install", "torch"],
            timeout=5,
            env={},
            subprocess_kwargs={},
            label="torch",
            progress_start=0,
            progress_end=10,
        )
        assert out_opt.returncode == 0
        assert len(calls) == 1
        assert "--trusted-host" in calls[0]


def test_qgis_worker_heartbeat_and_deepforest_cpu_accelerator(monkeypatch):
    with _qgis_plugin_import_context():
        worker_common = importlib.import_module("geoai.workers.worker_common")
        deepforest_worker = importlib.import_module("geoai.workers.deepforest_worker")
        samgeo_worker = importlib.import_module("geoai.workers.samgeo_worker")
        moondream_worker = importlib.import_module("geoai.workers.moondream_worker")

        assert samgeo_worker._HeartbeatThread is worker_common.HeartbeatThread
        assert deepforest_worker._HeartbeatThread is worker_common.HeartbeatThread
        assert moondream_worker._HeartbeatThread is worker_common.HeartbeatThread

        buf = io.StringIO()
        hb = worker_common.HeartbeatThread(interval=0.02, stream=buf).start()
        try:
            import time

            deadline = time.monotonic() + 1.0
            while not buf.getvalue() and time.monotonic() < deadline:
                time.sleep(0.01)
        finally:
            hb.stop()
        assert '{"type": "heartbeat"}' in buf.getvalue()

        # CPU-only host must not force PL_ACCELERATOR="gpu"
        fake_torch = types.SimpleNamespace(
            cuda=types.SimpleNamespace(is_available=lambda: False),
            backends=types.SimpleNamespace(
                mps=types.SimpleNamespace(is_available=lambda: False)
            ),
        )
        monkeypatch.setitem(sys.modules, "torch", fake_torch)
        deepforest_worker._configure_process_env()
        assert os.environ["PL_ACCELERATOR"] == "cpu"

        # MPS host detects "mps" cleanly
        fake_mps_torch = types.SimpleNamespace(
            cuda=types.SimpleNamespace(is_available=lambda: False),
            backends=types.SimpleNamespace(
                mps=types.SimpleNamespace(is_available=lambda: True)
            ),
            set_float32_matmul_precision=lambda _p: None,
        )
        monkeypatch.setitem(sys.modules, "torch", fake_mps_torch)
        assert deepforest_worker._detect_accelerator() == "mps"

        # Explicit device="cpu" during init is preserved during subsequent predict
        # calls even on an MPS-capable host.
        created_trainers = []
        moved_devices = []

        class _FakeInnerModel:
            def to(self, dev):
                moved_devices.append(dev)
                return self

        class _FakeDeepForestModel:
            def __init__(self):
                self.model = _FakeInnerModel()
                self.config = {}

            def load_model(self, model_name=None, revision=None):
                return None

            def create_trainer(self, **kw):
                created_trainers.append(kw)

        fake_df_main = types.SimpleNamespace(deepforest=_FakeDeepForestModel)
        monkeypatch.setitem(sys.modules, "deepforest.main", fake_df_main)
        monkeypatch.setattr(
            deepforest_worker, "_prepare_image_for_deepforest", lambda p: (p, None)
        )
        monkeypatch.setattr(
            deepforest_worker, "_predict_image_on_cpu", lambda _m, _p: None
        )
        try:
            deepforest_worker._handle_init(
                {"model_name": "weecology/deepforest-tree", "device": "cpu"}
            )
            assert deepforest_worker._STATE["device"] == "cpu"
            assert os.environ["PL_ACCELERATOR"] == "cpu"

            deepforest_worker._handle_predict(
                {"image_path": "img.tif", "mode": "Single Image"}
            )
            assert os.environ["PL_ACCELERATOR"] == "cpu"
            assert deepforest_worker._STATE["model"].config["accelerator"] == "cpu"
            assert created_trainers[-1]["accelerator"] == "cpu"
            assert "cpu" in moved_devices

            # Auto/None device selection still resolves MPS on an MPS-capable host.
            deepforest_worker._handle_init(
                {"model_name": "weecology/deepforest-tree", "device": "auto"}
            )
            deepforest_worker._handle_predict(
                {"image_path": "img.tif", "mode": "Single Image"}
            )
            assert os.environ["PL_ACCELERATOR"] == "mps"
            assert deepforest_worker._STATE["model"].config["accelerator"] == "mps"
            assert created_trainers[-1]["accelerator"] == "mps"
        finally:
            deepforest_worker._cleanup()


def test_qgis_update_checker_same_release_version_verification_and_qgis_cancel(
    tmp_path, monkeypatch
):
    import threading

    with _qgis_plugin_import_context():
        update_checker = importlib.import_module("geoai.dialogs.update_checker")

        # 1) VersionCheckWorker reads metadata from the latest GitHub release tag
        # (not main) and passes the fixed release_info through to DownloadWorker.
        fake_release = {
            "tag_name": "v0.44.1",
            "assets": [
                {
                    "name": "geoai.zip",
                    "browser_download_url": (
                        "https://github.com/opengeos/geoai/releases/download/"
                        "v0.44.1/geoai.zip"
                    ),
                }
            ],
        }
        seen_urls = []

        def fake_http_get_bytes(url, timeout=15, headers=None, cancel_event=None):
            seen_urls.append(url)
            if url.endswith("/v0.44.1/qgis_plugin/geoai/metadata.txt"):
                return b"version=1.9.1\nchangelog=Release 1.9.1\n"
            raise AssertionError(f"Unexpected URL fetched: {url}")

        monkeypatch.setattr(
            update_checker,
            "_fetch_latest_release_info",
            lambda timeout=15, cancel_event=None: fake_release,
        )
        monkeypatch.setattr(update_checker, "_http_get_bytes", fake_http_get_bytes)

        check_results = []
        check_errors = []
        check_worker = update_checker.VersionCheckWorker()
        check_worker.finished.connect(check_results.append)
        check_worker.error.connect(check_errors.append)
        check_worker.run()

        assert check_errors == []
        assert len(check_results) == 1
        assert check_results[0]["version"] == "1.9.1"
        assert check_results[0]["release_info"] == fake_release
        assert seen_urls == [
            "https://raw.githubusercontent.com/opengeos/geoai/v0.44.1/qgis_plugin/geoai/metadata.txt"
        ]

        # 2) _resolve_release_assets matches /releases/tags/v{version} when release_info
        # is not passed directly.
        tag_release = {
            "tag_name": "v1.9.2",
            "assets": [
                {
                    "name": "geoai.zip",
                    "browser_download_url": (
                        "https://github.com/opengeos/geoai/releases/download/"
                        "v1.9.2/geoai.zip"
                    ),
                }
            ],
        }
        monkeypatch.setattr(
            update_checker,
            "_fetch_release_info_by_tag",
            lambda tag, timeout=15, cancel_event=None: (
                tag_release if tag == "v1.9.2" else None
            ),
        )
        urls, _ = update_checker._resolve_release_assets(version="1.9.2")
        assert urls[0].endswith("/releases/download/v1.9.2/geoai.zip")

        # 3) DownloadWorker rejects an archive whose extracted metadata.txt version
        # does not match the requested version without touching the installed plugin.
        plugin_dir = tmp_path / "plugins" / "geoai"
        plugin_dir.mkdir(parents=True)
        (plugin_dir / "metadata.txt").write_text("version=1.9.0\n", encoding="utf-8")
        (plugin_dir / "geoai_plugin.py").write_text("# old\n", encoding="utf-8")

        mismatched_zip = io.BytesIO()
        with zipfile.ZipFile(mismatched_zip, "w") as zf:
            zf.writestr("geoai/metadata.txt", "version=1.9.1\n")
            zf.writestr("geoai/geoai_plugin.py", "# wrong\n")

        def fake_dl_mismatch(urls, dest_path, cancel_event, **_kw):
            Path(dest_path).write_bytes(mismatched_zip.getvalue())
            return urls[0]

        monkeypatch.setattr(
            update_checker, "_download_archive_streaming", fake_dl_mismatch
        )
        dl_errors = []
        dl_finished = []
        dl_worker = update_checker.DownloadWorker(
            str(plugin_dir), version="1.9.2", release_info=tag_release
        )
        dl_worker.error.connect(dl_errors.append)
        dl_worker.finished.connect(dl_finished.append)
        dl_worker.run()

        assert dl_finished == []
        assert len(dl_errors) == 1
        assert "1.9.1" in dl_errors[0] and "1.9.2" in dl_errors[0]
        assert (plugin_dir / "metadata.txt").read_text(
            encoding="utf-8"
        ) == "version=1.9.0\n"

        # 4) _fetch_bytes_via_qgis wires cancel_event to QgsFeedback.cancel() so an
        # in-flight transfer aborts cleanly, and still succeeds normally without cancel.
        class _FakeFeedback:
            def __init__(self):
                self.cancelled = threading.Event()

            def cancel(self):
                self.cancelled.set()

        class _FakeReply:
            def __init__(self, payload):
                self._payload = payload

            def content(self):
                return self._payload

        class _FakeBlockingRequest:
            NoError = 0
            NetworkError = 1
            last_feedback = None
            block_until_cancel = False

            def get(self, req, feedback=None):
                _FakeBlockingRequest.last_feedback = feedback
                if _FakeBlockingRequest.block_until_cancel:
                    assert feedback is not None
                    assert feedback.cancelled.wait(timeout=2.0)
                    return self.NetworkError
                return self.NoError

            def errorMessage(self):
                return "Operation canceled"

            def reply(self):
                return _FakeReply(b"archive-bytes")

        monkeypatch.setattr(
            update_checker, "QgsBlockingNetworkRequest", _FakeBlockingRequest
        )
        monkeypatch.setattr(update_checker, "QgsFeedback", _FakeFeedback)

        # Normal completion without cancellation
        _FakeBlockingRequest.block_until_cancel = False
        data = update_checker._fetch_bytes_via_qgis(
            "https://github.com/opengeos/geoai/releases/download/v1.9.2/geoai.zip",
            cancel_event=threading.Event(),
        )
        assert data == b"archive-bytes"
        assert _FakeBlockingRequest.last_feedback is not None

        # In-flight cancellation aborts via feedback.cancel()
        _FakeBlockingRequest.block_until_cancel = True
        cancel_ev = threading.Event()
        timer = threading.Timer(0.05, cancel_ev.set)
        timer.start()
        try:
            with pytest.raises(InterruptedError, match="cancelled"):
                update_checker._fetch_bytes_via_qgis(
                    "https://github.com/opengeos/geoai/releases/download/v1.9.2/geoai.zip",
                    cancel_event=cancel_ev,
                )
        finally:
            timer.cancel()
        assert _FakeBlockingRequest.last_feedback.cancelled.is_set()
