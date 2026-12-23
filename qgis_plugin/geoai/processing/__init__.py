"""QGIS Processing Provider package for GeoAI."""

from .algorithms import (
    ALL_ALGORITHMS,
    GeoAIExportTrainingTilesAlgorithm,
    GeoAIImageClassificationAlgorithm,
    GeoAIInstanceSegmentationAlgorithm,
    GeoAIMaskToVectorAlgorithm,
    GeoAIObjectDetectionAlgorithm,
    GeoAIRasterAccuracyAlgorithm,
    GeoAISemanticSegmentationAlgorithm,
    GeoAIVectorAccuracyAlgorithm,
    GeoAIVectorRegularizationAlgorithm,
)
from .provider import GeoAIProcessingProvider

__all__ = [
    "ALL_ALGORITHMS",
    "GeoAIProcessingProvider",
    "GeoAISemanticSegmentationAlgorithm",
    "GeoAIObjectDetectionAlgorithm",
    "GeoAIInstanceSegmentationAlgorithm",
    "GeoAIImageClassificationAlgorithm",
    "GeoAIVectorRegularizationAlgorithm",
    "GeoAIMaskToVectorAlgorithm",
    "GeoAIExportTrainingTilesAlgorithm",
    "GeoAIRasterAccuracyAlgorithm",
    "GeoAIVectorAccuracyAlgorithm",
]
