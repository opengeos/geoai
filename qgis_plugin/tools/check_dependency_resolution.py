#!/usr/bin/env python
"""Dry-run resolver for GeoAI QGIS plugin dependencies.

This script is intentionally lightweight: it stubs the tiny part of QGIS needed
by ``venv_manager`` and asks uv to resolve the plugin dependency set for a
target Python/platform without installing the large AI packages.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import re
import sys
import types
import urllib.request


def _install_qgis_stub() -> None:
    """Install the minimal qgis.core stub required by venv_manager imports."""
    if "qgis" in sys.modules:
        return
    qgis = types.ModuleType("qgis")
    qgis.__path__ = []
    core = types.ModuleType("qgis.core")

    class _Qgis:
        Info = 0
        Warning = 1
        Critical = 2
        Success = 3
        QGIS_VERSION = "resolver-stub"

    class _QgsMessageLog:
        @staticmethod
        def logMessage(message, tag="GeoAI", level=0):  # noqa: N802 - QGIS API
            return None

    setattr(core, "Qgis", _Qgis)
    setattr(core, "QgsMessageLog", _QgsMessageLog)
    setattr(qgis, "core", core)
    sys.modules["qgis"] = qgis
    sys.modules["qgis.core"] = core


def _repo_geoai_version(repo_root: pathlib.Path) -> str:
    """Read the geoai-py version from the repository's pyproject.toml.

    Args:
        repo_root: Repository root directory.

    Returns:
        The ``[project]`` version string.
    """
    text = (repo_root / "pyproject.toml").read_text(encoding="utf-8")
    match = re.search(r'^version = "([^"]+)"', text, flags=re.MULTILINE)
    if match is None:
        raise RuntimeError("Could not read the geoai-py version from pyproject.toml")
    return match.group(1)


def _published_geoai_versions() -> list[str]:
    """Return the geoai-py versions available on PyPI."""
    with urllib.request.urlopen(  # nosec B310 - fixed https URL
        "https://pypi.org/pypi/geoai-py/json", timeout=30
    ) as response:
        return list(json.load(response)["releases"])


def _needs_unreleased_geoai(spec, repo_version, published, satisfies) -> bool:
    """Check whether only the version in this repository satisfies *spec*.

    True on a release PR that raises the plugin's minimum geoai-py to the
    version being released, which PyPI cannot provide yet.

    Args:
        spec: The plugin's geoai-py specifier.
        repo_version: geoai-py version in this repository.
        published: Versions available on PyPI.
        satisfies: Callable taking a version and a specifier.

    Returns:
        True if no published version satisfies *spec* but *repo_version* does.
    """
    return satisfies(repo_version, spec) and not any(
        satisfies(version, spec) for version in published
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Dry-run GeoAI QGIS plugin dependency resolution."
    )
    parser.add_argument("--python-version", default="3.12")
    parser.add_argument(
        "--platform",
        default="win32",
        choices=["win32", "darwin", "linux"],
        help="Target Python platform to resolve for.",
    )
    parser.add_argument("--timeout", type=int, default=600)
    parser.add_argument(
        "--cuda-index",
        default=None,
        help=(
            "PyTorch CUDA wheel index to mirror a GPU install, e.g. 'cu126'. "
            "When set, the resolve adds the PyTorch --extra-index-url and the "
            "multi-index strategy, reproducing the real install (issue #829)."
        ),
    )
    parser.add_argument(
        "--local-geoai-requirements",
        default=None,
        help=(
            "Optional path to a requirements.txt file whose entries replace "
            "geoai-py in the dry-run resolve so in-repo dependency conflicts "
            "with QGIS plugin packages (such as deepforest>=2.1.0) are caught."
        ),
    )
    args = parser.parse_args(argv)

    _install_qgis_stub()
    plugin_root = pathlib.Path(__file__).resolve().parents[1]
    if str(plugin_root) not in sys.path:
        sys.path.insert(0, str(plugin_root))

    venv_manager_path = plugin_root / "geoai" / "core" / "venv_manager.py"
    import importlib.util

    module_spec = importlib.util.spec_from_file_location(
        "geoai_qgis_venv_manager", venv_manager_path
    )
    if module_spec is None or module_spec.loader is None:
        raise RuntimeError(f"Could not load {venv_manager_path}")
    venv_manager = importlib.util.module_from_spec(module_spec)
    sys.modules[module_spec.name] = venv_manager
    module_spec.loader.exec_module(venv_manager)

    geoai_requirements = None
    if args.local_geoai_requirements:
        req_path = pathlib.Path(args.local_geoai_requirements)
        geoai_requirements = req_path.read_text(encoding="utf-8").splitlines()
    else:
        repo_root = plugin_root.parent
        spec = dict(venv_manager.REQUIRED_PACKAGES)["geoai-py"]
        repo_version = _repo_geoai_version(repo_root)
        if _needs_unreleased_geoai(
            spec,
            repo_version,
            _published_geoai_versions(),
            venv_manager._venv_constants._version_satisfies,
        ):
            print(
                f"geoai-py{spec} is not on PyPI yet; resolving with the "
                f"requirements of the in-repo version {repo_version}."
            )
            geoai_requirements = (
                (repo_root / "requirements.txt")
                .read_text(encoding="utf-8")
                .splitlines()
            )

    success, message = venv_manager.resolve_qgis_dependencies(
        python_version=args.python_version,
        platform_name=args.platform,
        timeout=args.timeout,
        cuda_index=args.cuda_index,
        geoai_requirements=geoai_requirements,
    )
    print(message)
    return 0 if success else 1


if __name__ == "__main__":
    raise SystemExit(main())
