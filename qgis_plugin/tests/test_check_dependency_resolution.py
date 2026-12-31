"""Tests for the resolver check on PRs that raise the geoai-py minimum."""

import importlib.util
import pathlib

import pytest

from geoai.core.venv_constants import _version_satisfies

_TOOL = (
    pathlib.Path(__file__).resolve().parents[1]
    / "tools"
    / "check_dependency_resolution.py"
)
_SPEC = importlib.util.spec_from_file_location("check_dependency_resolution", _TOOL)
tool = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(tool)


@pytest.mark.parametrize(
    "spec, repo_version, expected",
    [
        (">=0.45.1", "0.45.1", True),  # release PR: only the repo has it
        (">=0.45.0", "0.45.1", False),  # PyPI already satisfies the minimum
        (">=0.46.0", "0.45.1", False),  # nobody has it: must still fail
    ],
)
def test_needs_unreleased_geoai(spec, repo_version, expected):
    published = ["0.44.2", "0.45.0"]

    assert (
        tool._needs_unreleased_geoai(spec, repo_version, published, _version_satisfies)
        is expected
    )


def test_repo_version_matches_package():
    root = pathlib.Path(__file__).resolve().parents[2]
    version = tool._repo_geoai_version(root)

    assert f'__version__ = "{version}"' in (root / "geoai" / "__init__.py").read_text(
        encoding="utf-8"
    )
