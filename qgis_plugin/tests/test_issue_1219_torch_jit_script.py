"""SAM 3 must import on PyTorch 2.16+, which removed ``torch.jit.script``.

``sam3`` decorates functions with a bare ``@torch.jit.script`` at import time,
so both the dependency check and the SamGeo workers failed (issue #1219).
"""

import json
import os
import subprocess
import sys
import types

import pytest

from geoai.core import diagnostics, venv_manager
from geoai.dialogs import samgeo
from geoai.workers import samgeo_worker, worker_common

_SCRIPT_USER = """
import torch

@torch.jit.script
def area(x):
    return x + 1

assert area(1) == 2
"""


def _fake_torch(**jit_attrs):
    """Build a stand-in ``torch`` module.

    Args:
        **jit_attrs: Attributes to set on ``torch.jit``.

    Returns:
        The fake module.
    """
    torch = types.ModuleType("torch")
    torch.jit = types.SimpleNamespace(**jit_attrs)
    return torch


def _run_without_torch_jit_script(tmp_path, code):
    """Run code against stub packages and a torch without ``torch.jit.script``.

    Args:
        tmp_path: Directory to write the stub packages to.
        code: Python source to run with ``python -c``.

    Returns:
        The completed process.
    """
    (tmp_path / "torch").mkdir()
    (tmp_path / "torch" / "__init__.py").write_text("from . import jit\n")
    (tmp_path / "torch" / "jit.py").write_text("")
    (tmp_path / "samgeo.py").write_text(_SCRIPT_USER + "__version__ = '1.7.0'\n")
    (tmp_path / "sam3").mkdir()
    (tmp_path / "sam3" / "__init__.py").write_text(_SCRIPT_USER)
    (tmp_path / "sam3" / "model_builder.py").write_text(_SCRIPT_USER)

    return subprocess.run(
        [sys.executable, "-c", code],
        env={**os.environ, "PYTHONPATH": str(tmp_path)},
        capture_output=True,
        text=True,
        check=False,
    )


@pytest.mark.parametrize(
    "package", ["segment-geospatial", "segment-geospatial[samgeo3]", "sam3"]
)
def test_verification_passes_without_torch_jit_script(tmp_path, package):
    code = venv_manager._get_verification_code(package)

    result = _run_without_torch_jit_script(tmp_path, code)

    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize("module_name", ["samgeo", "sam3"])
def test_diagnostics_probe_passes_without_torch_jit_script(tmp_path, module_name):
    code = diagnostics._package_import_probe_script(module_name)

    result = _run_without_torch_jit_script(tmp_path, code)

    payload = json.loads(result.stdout)
    assert payload["import_ok"] is True, payload["import_error"]


def test_diagnostics_probe_leaves_other_packages_alone():
    assert "torch.jit" not in diagnostics._package_import_probe_script("numpy")


def test_shim_passes_objects_through(monkeypatch):
    torch = _fake_torch()
    monkeypatch.setitem(sys.modules, "torch", torch)

    assert worker_common.ensure_torch_jit_script() is True

    marker = object()
    assert torch.jit.script(marker) is marker
    assert torch.jit.script()(marker) is marker


def test_shim_keeps_existing_torch_jit_script(monkeypatch):
    original = object()
    torch = _fake_torch(script=original)
    monkeypatch.setitem(sys.modules, "torch", torch)

    assert worker_common.ensure_torch_jit_script() is False
    assert torch.jit.script is original


def test_shim_tolerates_missing_torch(monkeypatch):
    monkeypatch.setitem(sys.modules, "torch", None)

    assert worker_common.ensure_torch_jit_script() is False


class _FakeSamGeo2:
    """Minimal SamGeo2 stand-in."""

    def __init__(self, device=None):
        self.device = device


def _install_samgeo_needing_script(monkeypatch, torch):
    """Install a fake ``samgeo`` whose import needs ``torch.jit.script``.

    Args:
        monkeypatch: Pytest monkeypatch fixture.
        torch: Fake torch module the import looks at.
    """

    class _Module(types.ModuleType):
        def __getattr__(self, name):
            if name == "SamGeo2":
                torch.jit.script(lambda: None)
                return _FakeSamGeo2
            raise AttributeError(name)

    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setitem(sys.modules, "samgeo", _Module("samgeo"))


def test_worker_installs_shim_before_importing_samgeo(monkeypatch):
    _install_samgeo_needing_script(monkeypatch, _fake_torch())
    monkeypatch.setattr(samgeo_worker, "_validate_requested_device", lambda _d: None)
    monkeypatch.setattr(samgeo_worker, "_resolve_device", lambda _d: "cpu")
    monkeypatch.setattr(samgeo_worker, "_STATE", dict(samgeo_worker._STATE))

    result = samgeo_worker._handle_init({"model_version": "SamGeo2", "device": "cpu"})

    assert result["status"] == "ready"


def test_in_process_load_installs_shim_before_importing_samgeo(monkeypatch):
    _install_samgeo_needing_script(monkeypatch, _fake_torch())
    monkeypatch.setattr(samgeo, "_use_samgeo_subprocess", lambda: False)
    worker = samgeo.SamGeoModelLoadWorker("SamGeo2", "meta", "cpu", 0.5, False)
    loaded = []
    errors = []
    worker.finished.connect(lambda model, name: loaded.append((model, name)))
    worker.error.connect(errors.append)

    worker.run()

    assert errors == []
    assert [name for _model, name in loaded] == ["SamGeo2"]
    assert isinstance(loaded[0][0], _FakeSamGeo2)
