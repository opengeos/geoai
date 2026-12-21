import subprocess

from geoai.core import venv_manager


def test_windows_dependency_specs_include_python_312_and_triton():
    specs = venv_manager.get_qgis_dependency_specs(platform_name="win32")

    assert "python==3.12.*" in specs
    assert "triton-windows" in specs
    assert "deepforest>=2.1.0" in specs
    assert "transformers>=4.56.2" in specs


def test_macos_sam3_is_optional_without_triton_windows():
    specs = venv_manager.get_qgis_dependency_specs(platform_name="darwin")

    assert "python==3.12.*" in specs
    assert "sam3" in specs
    assert "triton-windows" not in specs
    assert venv_manager._is_optional_verify_package("sam3", "darwin") is True
    assert venv_manager._is_optional_install_package("sam3", "darwin") is True


def test_windows_sam3_is_required_to_verify():
    assert venv_manager._is_optional_verify_package("sam3", "win32") is False
    assert venv_manager._is_optional_verify_package("triton-windows", "win32") is True
    assert venv_manager._is_optional_install_package("sam3", "win32") is False
    assert venv_manager._is_optional_install_package("triton-windows", "win32") is True


def test_resolution_failure_diagnostic_identifies_impossible_constraint():
    output = """
    Because transformers==4.57.6 has no wheels with a matching Python requirement
    and you require transformers==4.57.6, we can conclude that your requirements
    are unsatisfiable for Python 3.12 on win_amd64.
    No solution found when resolving dependencies.
    """

    message = venv_manager.format_dependency_resolution_diagnostic(
        output,
        package_specs=["transformers==4.57.6", "sam3"],
        python_version="3.12",
        platform_name="win32",
    )

    assert "Dependency resolution failed before installation" in message
    assert "Python 3.12" in message
    assert "Windows" in message
    assert "transformers==4.57.6" in message
    assert "impossible" in message.lower() or "unsatisfiable" in message.lower()


def test_dependency_resolver_dry_run_uses_uv_compile(monkeypatch):
    calls = []

    def fake_run(cmd, *args, **kwargs):
        calls.append({"cmd": cmd, "input": kwargs.get("input")})
        return subprocess.CompletedProcess(
            cmd, 0, stdout="Resolved 10 packages", stderr=""
        )

    monkeypatch.setattr(venv_manager.subprocess, "run", fake_run)

    ok, message = venv_manager.resolve_qgis_dependencies(
        python_version="3.12",
        platform_name="win32",
        resolver="uv",
        timeout=5,
    )

    assert ok is True
    assert "Dependency resolution succeeded" in message
    assert calls
    cmd = calls[0]["cmd"]
    assert cmd[:4] == ["uv", "pip", "compile", "--python-version"]
    assert "3.12" in cmd
    assert "--python-platform" in cmd
    assert "windows" in cmd
    requirements = calls[0]["input"]
    assert requirements is not None
    assert "transformers>=4.56.2" in requirements
    assert "triton-windows" in requirements


def test_dependency_resolver_adds_pytorch_index_and_strategy_for_cuda(monkeypatch):
    """CUDA resolve must mirror the real install: PyTorch extra index + strategy.

    Regression guard for issue #829: without the multi-index strategy, uv only
    considers the (stale) PyTorch index for shared packages like ``requests``,
    making geoai-py's ``datasets`` requirement unsatisfiable.
    """
    calls = []

    def fake_run(cmd, *args, **kwargs):
        calls.append({"cmd": cmd})
        return subprocess.CompletedProcess(
            cmd, 0, stdout="Resolved 10 packages", stderr=""
        )

    monkeypatch.setattr(venv_manager.subprocess, "run", fake_run)

    ok, _ = venv_manager.resolve_qgis_dependencies(
        python_version="3.12",
        platform_name="win32",
        resolver="uv",
        timeout=5,
        cuda_index="cu126",
    )

    assert ok is True
    cmd = calls[0]["cmd"]
    assert "--extra-index-url" in cmd
    assert "https://download.pytorch.org/whl/cu126" in cmd
    assert "--index-strategy" in cmd
    assert "unsafe-best-match" in cmd
    # The strategy flags must come before the trailing "-" stdin marker.
    assert cmd[-1] == "-"


def test_dependency_resolver_omits_pytorch_index_without_cuda(monkeypatch):
    """The default (CPU) resolve must not add the PyTorch index or strategy."""
    calls = []

    def fake_run(cmd, *args, **kwargs):
        calls.append({"cmd": cmd})
        return subprocess.CompletedProcess(
            cmd, 0, stdout="Resolved 10 packages", stderr=""
        )

    monkeypatch.setattr(venv_manager.subprocess, "run", fake_run)

    venv_manager.resolve_qgis_dependencies(
        python_version="3.12",
        platform_name="win32",
        resolver="uv",
        timeout=5,
    )

    cmd = calls[0]["cmd"]
    assert "--extra-index-url" not in cmd
    assert "--index-strategy" not in cmd


def test_dependency_resolver_substitutes_local_geoai_requirements(monkeypatch):
    """Regression test for issue #1051: dry-run can validate local requirements.txt."""
    calls = []

    def fake_run(cmd, *args, **kwargs):
        calls.append({"cmd": cmd, "input": kwargs.get("input")})
        return subprocess.CompletedProcess(
            cmd, 0, stdout="Resolved 10 packages", stderr=""
        )

    monkeypatch.setattr(venv_manager.subprocess, "run", fake_run)

    ok, _ = venv_manager.resolve_qgis_dependencies(
        python_version="3.12",
        platform_name="win32",
        resolver="uv",
        timeout=5,
        geoai_requirements=["# comment", "albumentations", "transformers>=4.56.2"],
    )

    assert ok is True
    requirements = calls[0]["input"]
    assert requirements is not None
    assert "geoai-py" not in requirements
    assert "albumentations" in requirements
    assert "transformers>=4.56.2" in requirements
    assert "deepforest>=2.1.0" in requirements


def test_repo_requirements_compatible_with_deepforest_2_1():
    """Regression guard for issue #1051: geoai-py requirements must not force
    transformers>=5.13.0 (which needs safetensors>=0.8.0 and conflicts with
    deepforest>=2.1.0's safetensors<0.6.0, causing downgrades to deepforest
    1.5.2 and albumentations.functional ImportError).
    """
    from pathlib import Path

    repo_root = Path(__file__).resolve().parents[2]
    req_lines = [
        line.strip()
        for line in (repo_root / "requirements.txt")
        .read_text(encoding="utf-8")
        .splitlines()
        if line.strip() and not line.strip().startswith("#")
    ]
    transformers_specs = [
        line for line in req_lines if line.lower().startswith("transformers")
    ]
    assert transformers_specs, "transformers must be listed in requirements.txt"
    for spec in transformers_specs:
        constraint = spec[len("transformers") :].strip()
        assert venv_manager._version_satisfies("5.12.1", constraint), (
            f"requirements.txt entry {spec!r} excludes transformers 5.12.1, "
            "breaking deepforest>=2.1.0 compatibility (safetensors<0.6.0)"
        )

    # tokenizers is not pinned directly (transformers manages its range), so
    # this loop is empty today; it guards against a future direct re-pin that
    # would exclude the tokenizers release transformers 5.12.1 needs. Parse
    # with PEP 440 semantics so ``~=`` and wildcard specifiers are handled.
    from packaging.requirements import InvalidRequirement, Requirement

    tokenizers_reqs = []
    for line in req_lines:
        # Drop pip-style inline comments ("pkg>=1  # note") before parsing.
        line = line.split(" #", 1)[0].split("\t#", 1)[0].strip()
        try:
            req = Requirement(line)
        except InvalidRequirement:
            assert "tokenizers" not in line.lower(), (
                f"requirements.txt line {line!r} mentions tokenizers but cannot "
                "be parsed, so this compatibility guard cannot check it (#1127)"
            )
            continue
        if req.name.lower() == "tokenizers":
            tokenizers_reqs.append(req)
    for req in tokenizers_reqs:
        assert req.url is None, (
            f"requirements.txt entry {str(req)!r} pins tokenizers by URL, "
            "which this guard cannot check against transformers 5.12.1 (#1127)"
        )
        assert req.specifier.contains("0.22.2", prereleases=True), (
            f"requirements.txt entry {str(req)!r} excludes tokenizers 0.22.2, "
            "breaking transformers 5.12.1 / deepforest>=2.1.0 compatibility (#1127)"
        )
