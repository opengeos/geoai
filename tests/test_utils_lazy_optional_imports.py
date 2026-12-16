"""Regression tests for lightweight ``geoai.utils`` imports."""

import subprocess
import sys


def test_numpy_normalization_does_not_import_geospatial_dependencies():
    """Pure NumPy normalization must not initialize unrelated geo packages."""
    script = r"""
import importlib.abc

class BlockGeospatialImports(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in {'geopandas', 'rasterio', 'leafmap'}:
            raise ModuleNotFoundError(f'blocked optional dependency: {fullname}')
        return None

import sys
sys.meta_path.insert(0, BlockGeospatialImports())

import geoai
result = geoai.apply_normalization(
    [[10.0, 12.0]], {'mean': [10.0], 'std': [2.0]}
)
assert result.tolist() == [[0.0, 1.0]]
assert not {'geopandas', 'rasterio', 'leafmap'} & set(sys.modules)
"""
    completed = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr
