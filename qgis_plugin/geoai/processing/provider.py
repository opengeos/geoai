"""Native QGIS Processing Provider for GeoAI."""

from __future__ import annotations

import os
from typing import Any, List

from qgis.PyQt.QtGui import QIcon

try:
    import qgis.core as _qgis_core
except ImportError:
    _qgis_core = None

from .algorithms import ALL_ALGORITHMS


def _real_provider_base():
    if _qgis_core is None:
        return None
    cls = getattr(_qgis_core, "QgsProcessingProvider", None)
    return cls if isinstance(cls, type) else None


class _FallbackProcessingProvider:
    """Pure-Python fallback base class when ``qgis.core`` is mocked in tests."""

    def __init__(self) -> None:
        self._algorithms: List[Any] = []

    def addAlgorithm(self, algorithm: Any) -> bool:
        self._algorithms.append(algorithm)
        return True

    def algorithms(self) -> List[Any]:
        return list(self._algorithms)


_QgsProcessingProviderBase = _real_provider_base() or _FallbackProcessingProvider


class GeoAIProcessingProvider(_QgsProcessingProviderBase):
    """Expose GeoAI algorithms in the native QGIS Processing Toolbox."""

    def id(self) -> str:
        """Return the unique provider ID used in ``processing.run('geoai:...')``."""
        return "geoai"

    def name(self) -> str:
        """Return the short provider display name."""
        return "GeoAI"

    def longName(self) -> str:
        """Return the descriptive provider name."""
        return "GeoAI - Artificial Intelligence for Geospatial Data"

    def icon(self) -> QIcon:
        """Return the provider icon."""
        icon_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), "icons")
        for candidate in ("icon.png", "segment.svg"):
            path = os.path.join(icon_dir, candidate)
            if os.path.exists(path):
                return QIcon(path)
        return QIcon()

    def supportsNonFileBasedOutput(self) -> bool:
        """GeoAI worker subprocesses write file-backed outputs on disk."""
        return False

    def loadAlgorithms(self) -> None:
        """Register all GeoAI Processing algorithms with QGIS."""
        for alg_cls in ALL_ALGORITHMS:
            self.addAlgorithm(alg_cls())
