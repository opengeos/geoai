"""Remote sensing foundation model catalog and discovery utilities.

This module provides a curated registry of remote sensing foundation models
drawn from the Awesome Remote Sensing Foundation Models list
(https://github.com/Jack-bo1220/Awesome-Remote-Sensing-Foundation-Models)
and supports optional model loading via TerraTorch
(https://github.com/IBM/terratorch).
"""

import inspect
import logging
import math
import os
from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import pandas as pd

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    _TORCH_AVAILABLE = True
except ImportError:
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]
    F = None  # type: ignore[assignment]
    _TORCH_AVAILABLE = False


class _FallbackModule:
    """Placeholder base class used when PyTorch is not installed."""


_ModuleBase: type = nn.Module if _TORCH_AVAILABLE else _FallbackModule

logger = logging.getLogger(__name__)

__all__ = [
    "FOUNDATION_MODELS",
    "list_foundation_models",
    "get_foundation_model_info",
    "check_terratorch_available",
    "load_foundation_model",
    "GeoFoundationBackbone",
    "DINOv3BackboneAdapter",
    "PrithviBackboneAdapter",
    "UniverSatBackboneAdapter",
    "TerraTorchBackboneAdapter",
    "TimmBackboneAdapter",
    "LoRALinear",
    "inject_lora",
    "FoundationSegmenter",
]

# ---------------------------------------------------------------------------
# Valid vocabulary sets — used for input validation and filter dispatch
# ---------------------------------------------------------------------------

_VALID_CATEGORIES = frozenset(
    {"vision", "vision-language", "generative", "vision-location", "agents"}
)

_VALID_MODALITIES = frozenset(
    {
        "optical",
        "sar",
        "multispectral",
        "hyperspectral",
        "multimodal",
        "timeseries",
        "lidar",
    }
)

# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------

FOUNDATION_MODELS: Dict[str, Dict[str, Any]] = {
    # ------------------------------------------------------------------
    # Vision foundation models
    # ------------------------------------------------------------------
    "prithvi-eo-2.0-300m": {
        "name": "Prithvi-EO-2.0-300M",
        "abbreviation": "Prithvi-EO-2.0",
        "category": "vision",
        "modality": "multispectral",
        "tasks": ["segmentation", "regression", "classification"],
        "backbone": "ViT-L",
        "publication": "Arxiv2024",
        "year": 2024,
        "paper_url": "https://arxiv.org/abs/2412.02732",
        "code_url": "https://huggingface.co/ibm-nasa-geospatial/Prithvi-EO-2.0-300M",
        "huggingface_id": "ibm-nasa-geospatial/Prithvi-EO-2.0-300M",
        "license": "Apache-2.0",
        "terratorch_supported": True,
        "terratorch_key": "prithvi_eo_v2_300",
        "description": (
            "Prithvi EO 2.0 300M is a versatile multi-temporal vision transformer "
            "foundation model for Earth observation, pre-trained on 4.2M "
            "Sentinel-2 L1C patches across six continents."
        ),
    },
    "prithvi-eo-2.0-600m": {
        "name": "Prithvi-EO-2.0-600M",
        "abbreviation": "Prithvi-EO-2.0",
        "category": "vision",
        "modality": "multispectral",
        "tasks": ["segmentation", "regression", "classification"],
        "backbone": "ViT-H",
        "publication": "Arxiv2024",
        "year": 2024,
        "paper_url": "https://arxiv.org/abs/2412.02732",
        "code_url": "https://huggingface.co/ibm-nasa-geospatial/Prithvi-EO-2.0-600M",
        "huggingface_id": "ibm-nasa-geospatial/Prithvi-EO-2.0-600M",
        "license": "Apache-2.0",
        "terratorch_supported": True,
        "terratorch_key": "prithvi_eo_v2_600",
        "description": (
            "Prithvi EO 2.0 600M is the large variant of the Prithvi EO 2.0 "
            "multi-temporal foundation model, offering higher capacity for "
            "complex Earth observation tasks."
        ),
    },
    "clay-v1": {
        "name": "Clay Foundation Model v1",
        "abbreviation": "Clay",
        "category": "vision",
        "modality": "multispectral",
        "tasks": ["segmentation", "classification", "embedding"],
        "backbone": "ViT-L",
        "publication": "Arxiv2024",
        "year": 2024,
        "paper_url": None,
        "code_url": "https://github.com/Clay-foundation/model",
        "huggingface_id": "made-with-clay/Clay-v1",
        "license": "Apache-2.0",
        "terratorch_supported": True,
        "terratorch_key": "clay_mae_large",
        "description": (
            "Clay v1 is an open-source foundation model trained on multi-sensor "
            "satellite imagery (Sentinel-1, Sentinel-2, Landsat) supporting "
            "embeddings and fine-tuning for diverse Earth observation tasks."
        ),
    },
    "dofa-large": {
        "name": "DOFA Large",
        "abbreviation": "DOFA",
        "category": "vision",
        "modality": "multimodal",
        "tasks": ["segmentation", "classification", "detection"],
        "backbone": "ViT-L",
        "publication": "Arxiv2024",
        "year": 2024,
        "paper_url": "https://arxiv.org/abs/2403.15356",
        "code_url": "https://github.com/zhu-xlab/DOFA",
        "huggingface_id": "XShadow/DOFA",
        "license": "MIT",
        "terratorch_supported": True,
        "terratorch_key": "dofa_large_patch16_224",
        "description": (
            "DOFA (Dynamic One-For-All) is a neural plasticity-inspired multimodal "
            "foundation model for Earth observation that adapts dynamically to "
            "arbitrary sensor wavelengths."
        ),
    },
    "satmae-base": {
        "name": "SatMAE Base",
        "abbreviation": "SatMAE",
        "category": "vision",
        "modality": "multispectral",
        "tasks": ["segmentation", "classification"],
        "backbone": "ViT-B",
        "publication": "NeurIPS2022",
        "year": 2022,
        "paper_url": (
            "https://proceedings.neurips.cc/paper_files/paper/2022/hash/"
            "01c561df365429f33fcd7a7faa44c985-Abstract-Conference.html"
        ),
        "code_url": "https://github.com/sustainlab-group/SatMAE",
        "huggingface_id": None,
        "license": "MIT",
        "terratorch_supported": False,
        "terratorch_key": None,
        "description": (
            "SatMAE pre-trains transformers for temporal and multi-spectral "
            "satellite imagery via masked autoencoders, achieving strong "
            "downstream performance on land cover and change detection tasks."
        ),
    },
    "scale-mae-large": {
        "name": "Scale-MAE Large",
        "abbreviation": "Scale-MAE",
        "category": "vision",
        "modality": "optical",
        "tasks": ["segmentation", "classification", "detection"],
        "backbone": "ViT-L",
        "publication": "ICCV2023",
        "year": 2023,
        "paper_url": "https://doi.org/10.1109/iccv51070.2023.00378",
        "code_url": "https://github.com/bair-climate-initiative/scale-mae",
        "huggingface_id": None,
        "license": "Apache-2.0",
        "terratorch_supported": True,
        "terratorch_key": "vit_large_patch16",
        "description": (
            "Scale-MAE is a scale-aware masked autoencoder for multiscale "
            "geospatial representation learning that explicitly encodes "
            "ground sampling distance during pre-training."
        ),
    },
    "ringmo": {
        "name": "RingMo",
        "abbreviation": "RingMo",
        "category": "vision",
        "modality": "optical",
        "tasks": ["segmentation", "classification", "detection"],
        "backbone": "Swin-B",
        "publication": "TGRS2022",
        "year": 2022,
        "paper_url": "https://ieeexplore.ieee.org/abstract/document/9844015",
        "code_url": "https://github.com/comeony/RingMo",
        "huggingface_id": None,
        "license": "Apache-2.0",
        "terratorch_supported": False,
        "terratorch_key": None,
        "description": (
            "RingMo is a remote sensing foundation model trained with masked "
            "image modeling on two million optical satellite images, supporting "
            "a wide range of interpretation tasks."
        ),
    },
    "rvsa": {
        "name": "RVSA (Remote Sensing Vision Foundation Model)",
        "abbreviation": "RVSA",
        "category": "vision",
        "modality": "optical",
        "tasks": ["segmentation", "classification", "detection"],
        "backbone": "ViT-B+RVSA",
        "publication": "TGRS2022",
        "year": 2022,
        "paper_url": "https://ieeexplore.ieee.org/abstract/document/9956816",
        "code_url": "https://github.com/ViTAE-Transformer/Remote-Sensing-RVSA",
        "huggingface_id": None,
        "license": "Apache-2.0",
        "terratorch_supported": False,
        "terratorch_key": None,
        "description": (
            "RVSA advances plain vision transformers toward a remote sensing "
            "foundation model by introducing rotated varied-size window "
            "self-attention to handle arbitrary orientations and scales."
        ),
    },
    "satlas-pretrain": {
        "name": "SatlasPretrain",
        "abbreviation": "SatLas",
        "category": "vision",
        "modality": "multispectral",
        "tasks": ["segmentation", "classification", "detection", "regression"],
        "backbone": "Swin-B",
        "publication": "ICCV2023",
        "year": 2023,
        "paper_url": "https://doi.org/10.1109/iccv51070.2023.01538",
        "code_url": "https://github.com/allenai/satlas",
        "huggingface_id": "allenai/satlas-pretrain",
        "license": "Apache-2.0",
        "terratorch_supported": True,
        "terratorch_key": "satlas_swin_b_sentinel2_mi_ms",
        "description": (
            "SatlasPretrain is a large-scale dataset and pre-trained model for "
            "remote sensing image understanding across Sentinel-2 and NAIP "
            "imagery, supporting diverse geospatial tasks."
        ),
    },
    "croma": {
        "name": "CROMA",
        "abbreviation": "CROMA",
        "category": "vision",
        "modality": "multimodal",
        "tasks": ["segmentation", "classification"],
        "backbone": "ViT-B",
        "publication": "NeurIPS2023",
        "year": 2023,
        "paper_url": "https://arxiv.org/abs/2311.00566",
        "code_url": "https://github.com/antofuller/CROMA",
        "huggingface_id": None,
        "license": "MIT",
        "terratorch_supported": False,
        "terratorch_key": None,
        "description": (
            "CROMA learns remote sensing representations via contrastive "
            "radar-optical masked autoencoders, leveraging complementary "
            "Sentinel-1 SAR and Sentinel-2 optical imagery."
        ),
    },
    "ssl4eo-s12": {
        "name": "SSL4EO-S12",
        "abbreviation": "SSL4EO-S12",
        "category": "vision",
        "modality": "multimodal",
        "tasks": ["segmentation", "classification"],
        "backbone": "ViT-S",
        "publication": "TGRS2023",
        "year": 2023,
        "paper_url": "https://arxiv.org/abs/2211.07044",
        "code_url": "https://github.com/zhu-xlab/SSL4EO-S12",
        "huggingface_id": "wangyi111/SSL4EO-S12",
        "license": "MIT",
        "terratorch_supported": True,
        "terratorch_key": "ssl4eos12_vit_small_patch16_224_sentinel2_all_dino",
        "description": (
            "SSL4EO-S12 provides a large-scale multi-modal self-supervised "
            "pre-training benchmark for Earth observation using Sentinel-1 "
            "and Sentinel-2 imagery with multiple SSL objectives."
        ),
    },
    "spectral-gpt": {
        "name": "SpectralGPT",
        "abbreviation": "SpectralGPT",
        "category": "vision",
        "modality": "multispectral",
        "tasks": ["segmentation", "classification"],
        "backbone": "ViT-B",
        "publication": "TPAMI2024",
        "year": 2024,
        "paper_url": "https://doi.org/10.1109/tpami.2024.3362475",
        "code_url": "https://github.com/danfenghong/IEEE_TPAMI_SpectralGPT",
        "huggingface_id": None,
        "license": "MIT",
        "terratorch_supported": False,
        "terratorch_key": None,
        "description": (
            "SpectralGPT is a spectral remote sensing foundation model trained "
            "with a 3D token approach to handle progressive spectral and spatial "
            "masking across multi-spectral and hyperspectral imagery."
        ),
    },
    "hypersigma": {
        "name": "HyperSIGMA",
        "abbreviation": "HyperSIGMA",
        "category": "vision",
        "modality": "hyperspectral",
        "tasks": ["segmentation", "classification"],
        "backbone": "ViT-L",
        "publication": "TPAMI2025",
        "year": 2025,
        "paper_url": "https://arxiv.org/abs/2406.11519",
        "code_url": "https://github.com/WHU-Sigma/HyperSIGMA",
        "huggingface_id": "whu-sigma/HyperSIGMA",
        "license": "Apache-2.0",
        "terratorch_supported": False,
        "terratorch_key": None,
        "description": (
            "HyperSIGMA is a hyperspectral intelligence comprehension foundation "
            "model that incorporates spatial-spectral decoupled attention and "
            "auxiliary data from diverse sensors for comprehensive scene "
            "understanding."
        ),
    },
    "presto": {
        "name": "Presto",
        "abbreviation": "Presto",
        "category": "vision",
        "modality": "timeseries",
        "tasks": ["classification", "regression"],
        "backbone": "Transformer",
        "publication": "Arxiv2023",
        "year": 2023,
        "paper_url": "https://arxiv.org/abs/2304.14065",
        "code_url": "https://github.com/nasaharvest/presto",
        "huggingface_id": "nasaharvest/presto-geobench",
        "license": "Apache-2.0",
        "terratorch_supported": False,
        "terratorch_key": None,
        "description": (
            "Presto is a lightweight pre-trained transformer for remote sensing "
            "time-series data, designed for agricultural monitoring and crop "
            "type mapping at global scale with minimal compute."
        ),
    },
    "panopticon": {
        "name": "Panopticon",
        "abbreviation": "Panopticon",
        "category": "vision",
        "modality": "multimodal",
        "tasks": ["segmentation", "classification", "detection"],
        "backbone": "ViT-L",
        "publication": "CVPRW2025",
        "year": 2025,
        "paper_url": "https://arxiv.org/abs/2503.10845",
        "code_url": "https://github.com/Panopticon-FM/panopticon",
        "huggingface_id": "panopticon-fm/panopticon",
        "license": "Apache-2.0",
        "terratorch_supported": False,
        "terratorch_key": None,
        "description": (
            "Panopticon (CVPRW 2025 EarthVision Best Paper) advances any-sensor "
            "foundation models for Earth observation, handling arbitrary sensor "
            "combinations without modality-specific pre-training."
        ),
    },
    "dynamicvis": {
        "name": "DynamicVis",
        "abbreviation": "DynamicVis",
        "category": "vision",
        "modality": "optical",
        "tasks": ["segmentation", "classification", "detection"],
        "backbone": "Mamba",
        "publication": "Arxiv2025",
        "year": 2025,
        "paper_url": "https://arxiv.org/abs/2503.16426",
        "code_url": "https://github.com/KyanChen/DynamicVis",
        "huggingface_id": None,
        "license": "Apache-2.0",
        "terratorch_supported": False,
        "terratorch_key": None,
        "description": (
            "DynamicVis employs dynamic visual perception with selective state "
            "space models (Mamba) for efficient remote sensing foundation models, "
            "achieving strong performance with significantly reduced FLOPs."
        ),
    },
    "fomo": {
        "name": "FoMo",
        "abbreviation": "FoMo",
        "category": "vision",
        "modality": "multimodal",
        "tasks": ["segmentation", "classification", "regression"],
        "backbone": "ViT-B",
        "publication": "AAAI2025",
        "year": 2025,
        "paper_url": "https://doi.org/10.1609/aaai.v39i27.35002",
        "code_url": "https://github.com/RolnickLab/FoMo-Bench",
        "huggingface_id": None,
        "license": "MIT",
        "terratorch_supported": False,
        "terratorch_key": None,
        "description": (
            "FoMo is a multi-modal, multi-scale, and multi-task remote sensing "
            "foundation model purpose-built for global forest monitoring, "
            "integrating SAR, optical, and LiDAR modalities."
        ),
    },
    "mmearth": {
        "name": "MMEarth",
        "abbreviation": "MMEarth",
        "category": "vision",
        "modality": "multimodal",
        "tasks": ["segmentation", "classification", "regression"],
        "backbone": "ConvNeXt-B",
        "publication": "ECCV2024",
        "year": 2024,
        "paper_url": "https://doi.org/10.1007/978-3-031-73039-9_10",
        "code_url": "https://vishalned.github.io/mmearth/",
        "huggingface_id": "vishalned/MMEarth-train",
        "license": "MIT",
        "terratorch_supported": False,
        "terratorch_key": None,
        "description": (
            "MMEarth explores multi-modal pretext tasks for geospatial "
            "representation learning using over one million globally distributed "
            "Sentinel-1/2 paired samples with 12 auxiliary modalities."
        ),
    },
    "universat": {
        "name": "UniverSat",
        "abbreviation": "UniverSat",
        "category": "vision",
        "modality": "multimodal",
        "tasks": ["segmentation", "classification"],
        "backbone": "ViT-B",
        "publication": "Arxiv2026",
        "year": 2026,
        "paper_url": "https://arxiv.org/abs/2606.23503",
        "code_url": "https://github.com/gastruc/UniverSat",
        "huggingface_id": "g-astruc/UniverSat",
        "license": "MIT",
        "terratorch_supported": False,
        "terratorch_key": None,
        "description": (
            "Resolution- and Modality-Agnostic Transformers for Earth Observation. "
            "A ViT-style backbone built around a Universal Patch Encoder (UPE) that maps "
            "patches of arbitrary spatial, spectral, and temporal shape into a shared "
            "embedding space without input resampling or channel selection."
        ),
    },
    # ------------------------------------------------------------------
    # Vision-language foundation models
    # ------------------------------------------------------------------
    "skysense": {
        "name": "SkySense",
        "abbreviation": "SkySense",
        "category": "vision-language",
        "modality": "multimodal",
        "tasks": ["segmentation", "classification", "captioning", "vqa"],
        "backbone": "ViT-L",
        "publication": "CVPR2024",
        "year": 2024,
        "paper_url": (
            "https://openaccess.thecvf.com/content/CVPR2024/html/Guo_SkySense_"
            "A_Multi-Modal_Remote_Sensing_Foundation_Model_Towards_Universal_"
            "Interpretation_CVPR_2024_paper.html"
        ),
        "code_url": "https://github.com/Jack-bo1220/SkySense",
        "huggingface_id": None,
        "license": None,
        "terratorch_supported": False,
        "terratorch_key": None,
        "description": (
            "SkySense is a multi-modal remote sensing foundation model for "
            "universal interpretation of Earth observation imagery, combining "
            "visual and language understanding across diverse sensor types."
        ),
    },
    "georsam": {
        "name": "GeoSAM / RSPrompter",
        "abbreviation": "GeoRSAM",
        "category": "vision-language",
        "modality": "optical",
        "tasks": ["segmentation", "detection"],
        "backbone": "SAM-ViT-H",
        "publication": "TGRS2024",
        "year": 2024,
        "paper_url": "https://arxiv.org/abs/2306.16269",
        "code_url": "https://github.com/ViTAE-Transformer/RSPrompter",
        "huggingface_id": None,
        "license": "Apache-2.0",
        "terratorch_supported": False,
        "terratorch_key": None,
        "description": (
            "GeoRSAM adapts the Segment Anything Model (SAM) to remote sensing "
            "by introducing prompt-based learning strategies for automatic and "
            "interactive geospatial object segmentation."
        ),
    },
}

# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def list_foundation_models(
    category: Optional[str] = None,
    modality: Optional[str] = None,
    task: Optional[str] = None,
    terratorch_only: bool = False,
    huggingface_only: bool = False,
    as_dataframe: bool = True,
    verbose: bool = True,
) -> Union[pd.DataFrame, Dict[str, Dict[str, Any]]]:
    """List available remote sensing foundation models.

    Args:
        category: Filter by model category. One of ``"vision"``,
            ``"vision-language"``, ``"generative"``, ``"vision-location"``,
            or ``"agents"``. If None, all categories are returned.
        modality: Filter by sensor modality. One of ``"optical"``,
            ``"sar"``, ``"multispectral"``, ``"hyperspectral"``,
            ``"multimodal"``, ``"timeseries"``, or ``"lidar"``. If None,
            all modalities are returned.
        task: Filter by downstream task (e.g. ``"segmentation"``,
            ``"classification"``, ``"detection"``). Matches if the task
            string appears anywhere in the model's task list.
        terratorch_only: If True, return only models supported by
            TerraTorch for direct loading and fine-tuning.
        huggingface_only: If True, return only models with a
            HuggingFace Hub identifier.
        as_dataframe: If True, return a :class:`pandas.DataFrame`.
            Otherwise return the raw registry dictionary slice.
        verbose: If True, log the summary table to the console.

    Returns:
        A DataFrame or dictionary describing the matching models.

    Raises:
        ValueError: If ``category`` or ``modality`` is not a recognised value.

    Example:
        >>> import geoai
        >>> df = geoai.list_foundation_models()
        >>> df = geoai.list_foundation_models(category="vision", modality="multispectral")
        >>> df = geoai.list_foundation_models(task="segmentation", terratorch_only=True)
    """
    if category is not None:
        category = category.lower()
        if category not in _VALID_CATEGORIES:
            valid = ", ".join(sorted(_VALID_CATEGORIES))
            raise ValueError(f"Unknown category '{category}'. Valid options: {valid}")

    if modality is not None:
        modality = modality.lower()
        if modality not in _VALID_MODALITIES:
            valid = ", ".join(sorted(_VALID_MODALITIES))
            raise ValueError(f"Unknown modality '{modality}'. Valid options: {valid}")

    models = FOUNDATION_MODELS

    if category is not None:
        models = {k: v for k, v in models.items() if v["category"] == category}

    if modality is not None:
        models = {k: v for k, v in models.items() if v["modality"] == modality}

    if task is not None:
        task_lower = task.lower()
        models = {
            k: v for k, v in models.items() if any(task_lower in t for t in v["tasks"])
        }

    if terratorch_only:
        models = {k: v for k, v in models.items() if v["terratorch_supported"]}

    if huggingface_only:
        models = {k: v for k, v in models.items() if v["huggingface_id"] is not None}

    if not as_dataframe:
        import copy

        return copy.deepcopy(models)

    rows = [
        {
            "id": k,
            "name": v["name"],
            "abbreviation": v["abbreviation"],
            "category": v["category"],
            "modality": v["modality"],
            "tasks": ", ".join(v["tasks"]),
            "year": v["year"],
            "publication": v["publication"],
            "terratorch_supported": v["terratorch_supported"],
            "terratorch_key": v["terratorch_key"] or "",
            "huggingface_id": v["huggingface_id"] or "",
        }
        for k, v in models.items()
    ]
    df = pd.DataFrame(rows)
    if verbose and not df.empty:
        logger.info("\n%s", df.to_string(index=False))
    return df


def get_foundation_model_info(name: str) -> Dict[str, Any]:
    """Get detailed metadata for a specific foundation model.

    Args:
        name: Registry key for the model (e.g. ``"prithvi-eo-2.0-300m"``).
            Use :func:`list_foundation_models` to discover available keys.

    Returns:
        A copy of the model's metadata dictionary.

    Raises:
        ValueError: If ``name`` is not found in the registry.

    Example:
        >>> import geoai
        >>> info = geoai.get_foundation_model_info("prithvi-eo-2.0-300m")
        >>> print(info["description"])
    """
    if name not in FOUNDATION_MODELS:
        available = ", ".join(sorted(FOUNDATION_MODELS.keys()))
        raise ValueError(
            f"Unknown foundation model '{name}'. Available models: {available}"
        )
    import copy

    return copy.deepcopy(FOUNDATION_MODELS[name])


def check_terratorch_available() -> bool:
    """Check whether TerraTorch is installed in the current environment.

    Returns:
        True if ``terratorch`` can be imported, False otherwise.

    Example:
        >>> import geoai
        >>> if geoai.check_terratorch_available():
        ...     model = geoai.load_foundation_model("prithvi-eo-2.0-300m")
    """
    try:
        import terratorch.models.backbones  # noqa: F401
    except (
        Exception
    ):  # noqa: BLE001 — catches broken installs (ABI mismatch, missing deps)
        return False
    else:
        return True


def _require_torch(component: str) -> None:
    """Raise ImportError when PyTorch is unavailable."""
    if not _TORCH_AVAILABLE:
        raise ImportError(
            f"PyTorch is required for {component}. Install it with: pip install torch"
        )


def _infer_patch_size_hw(model: Any, default: int = 16) -> Tuple[int, int]:
    """Best-effort inference of a backbone's ``(patch_h, patch_w)`` spatial stride."""
    patch_embed = getattr(model, "patch_embed", None)
    if patch_embed is not None:
        ps = getattr(patch_embed, "patch_size", None)
        if isinstance(ps, int):
            return (int(ps), int(ps))
        if isinstance(ps, (tuple, list)):
            if len(ps) >= 2:
                return (int(ps[-2]), int(ps[-1]))
            if len(ps) == 1:
                return (int(ps[0]), int(ps[0]))
    ps = getattr(model, "patch_size", None)
    if isinstance(ps, int):
        return (int(ps), int(ps))
    if isinstance(ps, (tuple, list)):
        if len(ps) >= 2:
            return (int(ps[-2]), int(ps[-1]))
        if len(ps) == 1:
            return (int(ps[0]), int(ps[0]))
    scalar = _infer_patch_size(model, default=default)
    return (scalar, scalar)


def _infer_patch_size(model: Any, default: int = 16) -> int:
    """Best-effort inference of a backbone's spatial patch size or stride."""
    patch_embed = getattr(model, "patch_embed", None)
    if patch_embed is not None:
        ps = getattr(patch_embed, "patch_size", None)
        if isinstance(ps, int):
            return int(ps)
        if isinstance(ps, (tuple, list)) and len(ps) > 0:
            return int(ps[-1])
    ps = getattr(model, "patch_size", None)
    if isinstance(ps, int):
        return int(ps)
    if isinstance(ps, (tuple, list)) and len(ps) > 0:
        return int(ps[-1])
    feature_info = getattr(model, "feature_info", None)
    if feature_info is not None and hasattr(feature_info, "reduction"):
        try:
            reductions = feature_info.reduction()
            if reductions:
                return int(reductions[-1])
        except Exception:
            pass
    return int(default)


def _infer_embed_dim(
    model: Any,
    in_channels: int = 3,
    default_size: int = 64,
) -> int:
    """Best-effort inference of a backbone's output feature dimension."""
    feature_info = getattr(model, "feature_info", None)
    if feature_info is not None and hasattr(feature_info, "channels"):
        try:
            channels = feature_info.channels()
            if channels:
                return int(channels[-1])
        except Exception:
            pass

    out_channels = getattr(model, "out_channels", None)
    if isinstance(out_channels, (list, tuple)) and len(out_channels) > 0:
        return int(out_channels[-1])
    if isinstance(out_channels, int):
        return int(out_channels)

    for attr in ("embed_dim", "num_features", "hidden_size"):
        val = getattr(model, attr, None)
        if isinstance(val, int) and val > 0:
            return int(val)

    # Last resort: run a tiny dummy tensor through the module
    if _TORCH_AVAILABLE and isinstance(model, nn.Module):
        training_states = [(submod, submod.training) for submod in model.modules()]
        try:
            model.eval()
            device = next(
                (p.device for p in model.parameters()),
                torch.device("cpu"),
            )
            with torch.no_grad():
                dummy = torch.zeros(
                    1, in_channels, default_size, default_size, device=device
                )
                if hasattr(model, "forward_features"):
                    out = model.forward_features(dummy)
                else:
                    out = model(dummy)
            if isinstance(out, dict):
                for key in (
                    "x_norm_patchtokens",
                    "tokens",
                    "features",
                    "last_hidden_state",
                ):
                    if key in out:
                        out = out[key]
                        break
            if isinstance(out, (list, tuple)):
                tensors = [item for item in out if isinstance(item, torch.Tensor)]
                if tensors:
                    out = tensors[-1]
            if isinstance(out, torch.Tensor):
                if out.ndim == 4:
                    return int(out.shape[1])
                if out.ndim in (2, 3):
                    return int(out.shape[-1])
        except Exception:
            pass
        finally:
            for submod, was_train in training_states:
                submod.train(was_train)

    raise ValueError(
        "Unable to infer 'embed_dim' from the supplied backbone. "
        "Please pass embed_dim explicitly."
    )


def _tokens_to_spatial(
    features: "torch.Tensor",
    input_height: int,
    input_width: int,
    patch_size: Union[int, Tuple[int, int]],
    embed_dim: Optional[int] = None,
    num_prefix_tokens: Optional[int] = None,
) -> "torch.Tensor":
    """Convert backbone outputs into a 4D spatial feature map ``(B, D, H', W')``."""
    if features.ndim == 4:
        if embed_dim is not None:
            if features.shape[1] == embed_dim:
                return features
            if features.shape[-1] == embed_dim:
                return features.permute(0, 3, 1, 2).contiguous()
        return features

    if features.ndim == 2:
        return features.unsqueeze(-1).unsqueeze(-1)

    if features.ndim == 3:
        bsz, num_tokens, dim = features.shape
        if isinstance(patch_size, (tuple, list)):
            patch_h = int(patch_size[-2])
            patch_w = int(patch_size[-1])
        else:
            patch_h = patch_w = int(patch_size)
        h_p = max(1, input_height // max(1, patch_h))
        w_p = max(1, input_width // max(1, patch_w))
        expected = h_p * w_p

        if num_tokens == expected:
            patch_tokens = features
        elif (
            num_prefix_tokens is not None and num_tokens - num_prefix_tokens == expected
        ):
            patch_tokens = features[:, num_prefix_tokens:, :]
        elif num_tokens > expected:
            patch_tokens = features[:, num_tokens - expected :, :]
        else:
            side = int(math.isqrt(num_tokens))
            if side * side == num_tokens:
                patch_tokens = features
                h_p = w_p = side
            elif num_tokens > 1 and int(math.isqrt(num_tokens - 1)) ** 2 == (
                num_tokens - 1
            ):
                side = int(math.isqrt(num_tokens - 1))
                patch_tokens = features[:, 1:, :]
                h_p = w_p = side
            else:
                patch_tokens = features
                h_p = 1
                w_p = num_tokens

        return patch_tokens.transpose(1, 2).reshape(bsz, dim, h_p, w_p).contiguous()

    raise ValueError(
        f"Expected 2D, 3D, or 4D feature tensor, got shape {tuple(features.shape)}"
    )


class GeoFoundationBackbone(_ModuleBase, ABC):
    """Abstract base interface for unified geospatial foundation model backbones.

    All concrete adapters expose standardized metadata properties and return
    dense 4D spatial feature maps of shape ``(B, embed_dim, H', W')`` from
    :meth:`extract_features` and :meth:`forward`.
    """

    def __init__(
        self,
        model_name: str,
        embed_dim: int,
        patch_size: int = 16,
        in_channels: int = 3,
    ) -> None:
        _require_torch(self.__class__.__name__)
        super().__init__()
        self._model_name = str(model_name)
        self._embed_dim = int(embed_dim)
        self._patch_size = int(patch_size)
        self._in_channels = int(in_channels)

    @property
    def embed_dim(self) -> int:
        """Output channel dimension of extracted spatial feature maps."""
        return self._embed_dim

    @property
    def patch_size(self) -> int:
        """Effective spatial patch size or downsampling stride."""
        return self._patch_size

    @property
    def in_channels(self) -> int:
        """Expected number of input image channels."""
        return self._in_channels

    @property
    def model_name(self) -> str:
        """Identifier of the underlying foundation model."""
        return self._model_name

    @abstractmethod
    def extract_features(self, x: "torch.Tensor") -> "torch.Tensor":
        """Extract dense spatial features of shape ``(B, D, H', W')``.

        Args:
            x: Input image tensor of shape ``(B, C, H, W)`` (or backend-specific
                multi-temporal / multi-modal input).

        Returns:
            Spatial feature map tensor of shape ``(B, embed_dim, H', W')``.
        """

    def forward(self, x: "torch.Tensor") -> "torch.Tensor":
        """Forward pass delegating to :meth:`extract_features`."""
        return self.extract_features(x)

    def freeze(self) -> "GeoFoundationBackbone":
        """Freeze all backbone parameters (sets ``requires_grad = False``)."""
        for param in self.parameters():
            param.requires_grad = False
        return self

    def unfreeze(self) -> "GeoFoundationBackbone":
        """Unfreeze all backbone parameters (sets ``requires_grad = True``)."""
        for param in self.parameters():
            param.requires_grad = True
        return self

    def num_parameters(self, trainable_only: bool = False) -> int:
        """Return total or trainable parameter count."""
        if trainable_only:
            return sum(p.numel() for p in self.parameters() if p.requires_grad)
        return sum(p.numel() for p in self.parameters())


class TimmBackboneAdapter(GeoFoundationBackbone):
    """Generic adapter wrapping a ``timm`` encoder or custom ``nn.Module``.

    Provides a lightweight fallback backbone adapter that works offline with
    any ``timm`` architecture (``pretrained=False``) or user-supplied
    ``torch.nn.Module``.
    """

    def __init__(
        self,
        model_name: str = "resnet18",
        model: Optional["nn.Module"] = None,
        pretrained: bool = True,
        in_channels: int = 3,
        embed_dim: Optional[int] = None,
        patch_size: Optional[int] = None,
        features_only: bool = False,
        **kwargs: Any,
    ) -> None:
        _require_torch("TimmBackboneAdapter")
        if model is None:
            try:
                import timm
            except ImportError as exc:
                raise ImportError(
                    "timm is required for TimmBackboneAdapter when no model instance "
                    "is provided. Install it with: pip install timm"
                ) from exc

            create_kwargs: Dict[str, Any] = {
                "pretrained": pretrained,
                "in_chans": in_channels,
                "features_only": features_only,
                **kwargs,
            }
            if not features_only:
                create_kwargs.setdefault("num_classes", 0)
            backbone = timm.create_model(model_name, **create_kwargs)
        else:
            backbone = model

        resolved_patch = (
            patch_size
            if patch_size is not None
            else _infer_patch_size(backbone, default=16)
        )
        resolved_dim = (
            embed_dim
            if embed_dim is not None
            else _infer_embed_dim(backbone, in_channels=in_channels)
        )
        super().__init__(
            model_name=model_name,
            embed_dim=resolved_dim,
            patch_size=resolved_patch,
            in_channels=in_channels,
        )
        self.backbone = backbone
        self.features_only = features_only

    def extract_features(self, x: "torch.Tensor") -> "torch.Tensor":
        """Extract spatial feature maps ``(B, D, H', W')``."""
        height, width = int(x.shape[-2]), int(x.shape[-1])
        if self.features_only:
            out = self.backbone(x)
        elif hasattr(self.backbone, "forward_features"):
            out = self.backbone.forward_features(x)
        else:
            out = self.backbone(x)

        if isinstance(out, dict):
            for key in (
                "x_norm_patchtokens",
                "features",
                "tokens",
                "last_hidden_state",
            ):
                if key in out:
                    out = out[key]
                    break
        if isinstance(out, (list, tuple)):
            out = out[-1]

        prefix = getattr(self.backbone, "num_prefix_tokens", None)
        return _tokens_to_spatial(
            out,
            input_height=height,
            input_width=width,
            patch_size=self.patch_size,
            embed_dim=self.embed_dim,
            num_prefix_tokens=prefix,
        )


class DINOv3BackboneAdapter(GeoFoundationBackbone):
    """Adapter wrapping DINOv3 or timm ViT backbones into ``(B, D, H', W')``."""

    def __init__(
        self,
        model_name: str = "dinov3_vitl16",
        model: Optional["nn.Module"] = None,
        pretrained: bool = True,
        weights_path: Optional[str] = None,
        in_channels: int = 3,
        embed_dim: Optional[int] = None,
        patch_size: Optional[int] = None,
        **kwargs: Any,
    ) -> None:
        _require_torch("DINOv3BackboneAdapter")
        if model is None:
            backbone = self._build_default_backbone(
                model_name=model_name,
                pretrained=pretrained,
                weights_path=weights_path,
                in_channels=in_channels,
                **kwargs,
            )
        else:
            backbone = model

        resolved_patch = (
            patch_size
            if patch_size is not None
            else _infer_patch_size(backbone, default=16)
        )
        resolved_dim = (
            embed_dim
            if embed_dim is not None
            else _infer_embed_dim(backbone, in_channels=in_channels)
        )
        super().__init__(
            model_name=model_name,
            embed_dim=resolved_dim,
            patch_size=resolved_patch,
            in_channels=in_channels,
        )
        self.backbone = backbone

    @staticmethod
    def _build_default_backbone(
        model_name: str,
        pretrained: bool,
        weights_path: Optional[str],
        in_channels: int,
        **kwargs: Any,
    ) -> "nn.Module":
        """Load a DINOv3 backbone via DINOv3Segmenter or timm."""
        if weights_path is not None:
            if not os.path.isfile(weights_path):
                raise FileNotFoundError(
                    f"DINOv3 weights_path does not exist: '{weights_path}'"
                )
            from .dinov3_finetune import DINOv3Segmenter

            return DINOv3Segmenter._load_backbone(model_name, weights_path)

        if pretrained and model_name.startswith("dinov3_"):
            try:
                from .dinov3_finetune import DINOv3Segmenter

                return DINOv3Segmenter._load_backbone(model_name, None)
            except Exception as exc:
                logger.debug(
                    "DINOv3 hub loader failed for '%s' (%s); falling back to timm.",
                    model_name,
                    exc,
                )

        try:
            import timm

            return timm.create_model(
                model_name,
                pretrained=pretrained,
                in_chans=in_channels,
                num_classes=0,
                **kwargs,
            )
        except Exception as timm_exc:
            if not pretrained and model_name.startswith("dinov3_"):
                dinov3_location = os.getenv("DINOV3_LOCATION")
                if dinov3_location and os.path.isdir(dinov3_location):
                    try:
                        return torch.hub.load(
                            repo_or_dir=dinov3_location,
                            model=model_name,
                            source="local",
                            pretrained=False,
                            weights=None,
                        )
                    except Exception:
                        pass
            if isinstance(timm_exc, ImportError):
                raise ImportError(
                    "Loading DINOv3 backbones requires timm or a local DINOv3 setup. "
                    "Install timm with: pip install timm"
                ) from timm_exc
            raise

    def extract_features(self, x: "torch.Tensor") -> "torch.Tensor":
        """Extract dense patch feature maps ``(B, D, H', W')``."""
        height, width = int(x.shape[-2]), int(x.shape[-1])
        if hasattr(self.backbone, "get_intermediate_layers"):
            layers = self.backbone.get_intermediate_layers(x, n=1, reshape=True)
            out = layers[-1]
        elif hasattr(self.backbone, "forward_features"):
            out = self.backbone.forward_features(x)
        else:
            out = self.backbone(x)

        if isinstance(out, dict):
            for key in ("x_norm_patchtokens", "x_prenorm", "tokens", "features"):
                if key in out:
                    out = out[key]
                    break
        if isinstance(out, (list, tuple)):
            out = out[-1]

        prefix = getattr(self.backbone, "num_prefix_tokens", None)
        return _tokens_to_spatial(
            out,
            input_height=height,
            input_width=width,
            patch_size=self.patch_size,
            embed_dim=self.embed_dim,
            num_prefix_tokens=prefix,
        )


class PrithviBackboneAdapter(GeoFoundationBackbone):
    """Adapter wrapping Prithvi EO 2.0 models or processors into ``(B, D, H', W')``."""

    def __init__(
        self,
        model_name: str = "Prithvi-EO-2.0-300M-TL",
        model: Optional["nn.Module"] = None,
        processor: Optional[Any] = None,
        pretrained: bool = True,
        in_channels: int = 6,
        num_frames: int = 1,
        embed_dim: Optional[int] = None,
        patch_size: Optional[Union[int, Tuple[int, int], Tuple[int, int, int]]] = None,
        **kwargs: Any,
    ) -> None:
        _require_torch("PrithviBackboneAdapter")
        if processor is not None:
            raw_model = getattr(processor, "model", processor)
            model_name = getattr(processor, "model_name", model_name)
        elif model is not None:
            raw_model = model
        else:
            from .prithvi import PrithviViT, load_prithvi_model

            if pretrained:
                loaded = load_prithvi_model(model_name=model_name, **kwargs)
                if isinstance(loaded, tuple):
                    loaded = loaded[0]
                raw_model = getattr(loaded, "model", loaded)
                model_name = getattr(loaded, "model_name", model_name)
            else:
                vit_kwargs = dict(kwargs)
                if patch_size is None:
                    vit_patch_3d: Tuple[int, int, int] = (1, 16, 16)
                elif isinstance(patch_size, int):
                    vit_patch_3d = (1, patch_size, patch_size)
                elif len(patch_size) == 2:
                    vit_patch_3d = (1, int(patch_size[0]), int(patch_size[1]))
                else:
                    vit_patch_3d = (
                        int(patch_size[0]),
                        int(patch_size[1]),
                        int(patch_size[2]),
                    )
                vit_kwargs.setdefault("img_size", 224)
                vit_kwargs.setdefault("embed_dim", embed_dim or 768)
                vit_kwargs.setdefault("depth", 12)
                vit_kwargs.setdefault("num_heads", 12)
                raw_model = PrithviViT(
                    in_chans=in_channels,
                    num_frames=num_frames,
                    patch_size=vit_patch_3d,
                    **vit_kwargs,
                )

        encoder = getattr(raw_model, "encoder", raw_model)
        resolved_in_chans = int(getattr(encoder, "in_chans", in_channels))
        if patch_size is None:
            patch_h, patch_w = _infer_patch_size_hw(encoder, default=16)
        elif isinstance(patch_size, int):
            patch_h = patch_w = int(patch_size)
        elif isinstance(patch_size, (tuple, list)) and len(patch_size) >= 2:
            patch_h, patch_w = int(patch_size[-2]), int(patch_size[-1])
        else:
            raise ValueError(
                f"patch_size must be an int or 2/3-tuple, got {patch_size!r}"
            )
        resolved_dim = (
            embed_dim
            if embed_dim is not None
            else _infer_embed_dim(encoder, in_channels=resolved_in_chans)
        )
        super().__init__(
            model_name=model_name,
            embed_dim=resolved_dim,
            patch_size=patch_w,
            in_channels=resolved_in_chans,
        )
        self.backbone = encoder
        self._patch_size_hw: Tuple[int, int] = (patch_h, patch_w)
        self.num_frames = int(getattr(encoder, "num_frames", num_frames))

    def extract_features(self, x: "torch.Tensor") -> "torch.Tensor":
        """Extract spatial features from 4D ``(B, C, H, W)`` or 5D ``(B, C, T, H, W)`` input.

        When the underlying Prithvi encoder is configured for multiple frames
        (``num_frames > 1``), callers must supply a 5D tensor with ``T == num_frames``.
        """
        if x.ndim == 4:
            if self.num_frames > 1:
                raise ValueError(
                    f"PrithviBackboneAdapter is configured for num_frames={self.num_frames}, "
                    f"which requires a 5D tensor of shape (B, C, {self.num_frames}, H, W); "
                    f"got 4D tensor with shape {tuple(x.shape)}."
                )
            x_in = x.unsqueeze(2)
            num_t = 1
        elif x.ndim == 5:
            x_in = x
            num_t = int(x.shape[2])
            if (
                hasattr(self.backbone, "pos_embed")
                and self.num_frames > 0
                and num_t != self.num_frames
            ):
                raise ValueError(
                    f"PrithviBackboneAdapter is configured for num_frames={self.num_frames}, "
                    f"got 5D tensor with T={num_t} frames (shape {tuple(x.shape)})."
                )
        else:
            raise ValueError(
                f"PrithviBackboneAdapter expects 4D or 5D tensor, got shape {tuple(x.shape)}"
            )

        height, width = int(x_in.shape[-2]), int(x_in.shape[-1])
        supports_mask_ratio = False
        try:
            sig = inspect.signature(self.backbone.forward)
            supports_mask_ratio = "mask_ratio" in sig.parameters or any(
                p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
            )
        except (TypeError, ValueError):
            supports_mask_ratio = False

        if supports_mask_ratio:
            out = self.backbone(x_in, mask_ratio=0.0)
        elif hasattr(self.backbone, "forward_features"):
            out = self.backbone.forward_features(x_in)
        else:
            out = self.backbone(x_in)

        ids_restore = None
        if isinstance(out, (list, tuple)):
            if len(out) >= 3 and isinstance(out[2], torch.Tensor):
                ids_restore = out[2]
            out = out[0]

        num_prefix_tokens = 1
        if ids_restore is not None and isinstance(out, torch.Tensor) and out.ndim == 3:
            num_patches = int(ids_restore.shape[1])
            if out.shape[1] == num_patches + 1:
                patch_tokens = out[:, 1:, :]
            elif out.shape[1] == num_patches:
                patch_tokens = out
            else:
                raise ValueError(
                    f"Prithvi ids_restore length ({num_patches}) does not match "
                    f"encoder token count ({out.shape[1]})."
                )
            restore_idx = (
                ids_restore.to(patch_tokens.device)
                .unsqueeze(-1)
                .expand(-1, -1, patch_tokens.shape[-1])
            )
            out = torch.gather(patch_tokens, dim=1, index=restore_idx)
            num_prefix_tokens = 0

        patch_h, patch_w = self._patch_size_hw
        if out.ndim == 3 and num_t > 1:
            bsz, num_tokens, dim = out.shape
            h_p = max(1, height // max(1, patch_h))
            w_p = max(1, width // max(1, patch_w))
            expected_all = num_t * h_p * w_p
            if num_tokens >= expected_all:
                patch_tokens = out[:, num_tokens - expected_all :, :]
                patch_tokens = patch_tokens.reshape(bsz, num_t, h_p, w_p, dim).mean(
                    dim=1
                )
                return patch_tokens.permute(0, 3, 1, 2).contiguous()

        return _tokens_to_spatial(
            out,
            input_height=height,
            input_width=width,
            patch_size=self._patch_size_hw,
            embed_dim=self.embed_dim,
            num_prefix_tokens=num_prefix_tokens,
        )


class UniverSatBackboneAdapter(GeoFoundationBackbone):
    """Adapter wrapping UniverSat multi-modal encoders into ``(B, D, H', W')``.

    When using the native UniverSat model (``model=None``), ``in_channels`` is
    derived automatically from the selected ``modality`` wavelength registry
    (for example 10 channels for ``"s2"``) and ``output_grid`` must be a
    positive integer side length (or ``None``). Custom encoders supplied via
    ``model=`` may additionally specify an explicit ``in_channels`` count and
    rectangular ``(grid_h, grid_w)`` output grids.
    """

    def __init__(
        self,
        model_name: str = "g-astruc/UniverSat",
        model: Optional["nn.Module"] = None,
        modality: str = "s2",
        pretrained: bool = True,
        size: str = "base",
        in_channels: Optional[int] = None,
        embed_dim: Optional[int] = None,
        patch_size: int = 16,
        physical_patch_size: float = 40.0,
        output_grid: Optional[Union[int, Tuple[int, int]]] = None,
        **kwargs: Any,
    ) -> None:
        _require_torch("UniverSatBackboneAdapter")
        is_native = model is None
        self._validate_output_grid(output_grid, native=is_native)

        if is_native:
            from . import universat as _universat_mod

            backbone = _universat_mod.load_universat_model(
                pretrained=pretrained,
                size=size,
                model_name_or_path=model_name,
                eval_mode=False,
                **kwargs,
            )
            wavelengths = getattr(_universat_mod, "WAVELENGTHS", None) or {}
            if modality in wavelengths:
                expected_channels = len(wavelengths[modality])
                if in_channels is not None and int(in_channels) != expected_channels:
                    raise ValueError(
                        f"UniverSat modality '{modality}' requires {expected_channels} "
                        f"channels, got in_channels={in_channels}."
                    )
                resolved_in_channels = expected_channels
            else:
                resolved_in_channels = (
                    int(in_channels)
                    if in_channels is not None
                    else (10 if modality == "s2" else 3)
                )
        else:
            backbone = model
            resolved_in_channels = (
                int(in_channels)
                if in_channels is not None
                else int(getattr(backbone, "in_channels", 3))
            )

        resolved_dim = (
            embed_dim
            if embed_dim is not None
            else _infer_embed_dim(backbone, in_channels=resolved_in_channels)
        )
        super().__init__(
            model_name=model_name,
            embed_dim=resolved_dim,
            patch_size=patch_size,
            in_channels=resolved_in_channels,
        )
        self.backbone = backbone
        self._is_native_universat = is_native
        self.modality = modality
        self.physical_patch_size = physical_patch_size
        self.output_grid = output_grid

    @staticmethod
    def _validate_output_grid(grid: Any, native: bool) -> Optional[Tuple[int, int]]:
        """Validate ``output_grid`` before invoking the encoder."""
        if grid is None:
            return None
        if isinstance(grid, int) and not isinstance(grid, bool):
            if grid <= 0:
                raise ValueError(f"output_grid must be positive, got {grid!r}")
            return (grid, grid)
        if not native and isinstance(grid, (tuple, list)) and len(grid) == 2:
            gh, gw = grid[0], grid[1]
            if (
                isinstance(gh, int)
                and not isinstance(gh, bool)
                and isinstance(gw, int)
                and not isinstance(gw, bool)
                and gh > 0
                and gw > 0
            ):
                return (gh, gw)
        if native:
            raise ValueError(
                "Native UniverSat requires output_grid to be a positive integer "
                f"side length (or None), got {grid!r}."
            )
        raise ValueError(
            f"output_grid must be a positive int or 2-tuple of positive ints, got {grid!r}."
        )

    def extract_features(
        self, x: Union["torch.Tensor", Dict[str, "torch.Tensor"]]
    ) -> "torch.Tensor":
        """Extract dense spatial features ``(B, D, H', W')`` from tensor or modality dict."""
        if isinstance(x, dict):
            batch = x
            first_tensor = next(
                v for k, v in x.items() if not str(k).endswith("_dates")
            )
            height, width = int(first_tensor.shape[-2]), int(first_tensor.shape[-1])
        else:
            if x.ndim == 4 and int(x.shape[1]) != self.in_channels:
                raise ValueError(
                    f"UniverSatBackboneAdapter(modality='{self.modality}') expects "
                    f"{self.in_channels} input channels, got tensor with shape {tuple(x.shape)}."
                )
            if x.ndim == 5 and int(x.shape[2]) != self.in_channels:
                raise ValueError(
                    f"UniverSatBackboneAdapter(modality='{self.modality}') expects "
                    f"{self.in_channels} input channels, got tensor with shape {tuple(x.shape)}."
                )
            height, width = int(x.shape[-2]), int(x.shape[-1])
            batch = {self.modality: x}

        grid = None
        grid_hw: Optional[Tuple[int, int]] = None
        if hasattr(self.backbone, "encode"):
            grid = self.output_grid
            if grid is None and height == width and height >= self.patch_size:
                grid = max(1, height // self.patch_size)
            grid_hw = self._validate_output_grid(grid, native=self._is_native_universat)
            out = self.backbone.encode(
                batch,
                patch_size=self.physical_patch_size,
                output_grid=grid,
            )
        else:
            out = self.backbone(x)

        if isinstance(out, dict):
            for key in ("tokens", "features", "embeddings", "last_hidden_state"):
                if key in out:
                    out = out[key]
                    break
        if isinstance(out, (list, tuple)):
            if not out:
                raise ValueError("UniverSat backbone returned an empty sequence.")
            if isinstance(out[0], torch.Tensor):
                # Native UniverSat encode() returns (tokens, extras_dict)
                out = out[0]
            else:
                tensors = [item for item in out if isinstance(item, torch.Tensor)]
                if not tensors:
                    raise ValueError(
                        f"Expected a feature tensor from UniverSat backbone, got {type(out[0])}"
                    )
                out = tensors[0]

        if isinstance(out, torch.Tensor) and out.ndim == 3:
            bsz, num_tokens, dim = out.shape
            if grid_hw is not None:
                gh, gw = grid_hw
                expected = gh * gw
                if num_tokens == expected:
                    patch_tokens = out
                elif num_tokens == expected + 1:
                    patch_tokens = out[:, 1:, :]
                else:
                    raise ValueError(
                        f"UniverSat returned {num_tokens} tokens, which does not match "
                        f"requested output_grid=({gh}, {gw}) (expected {expected})."
                    )
                return (
                    patch_tokens.transpose(1, 2).reshape(bsz, dim, gh, gw).contiguous()
                )

            side = int(math.isqrt(num_tokens))
            if side * side == num_tokens:
                return out.transpose(1, 2).reshape(bsz, dim, side, side).contiguous()
            if num_tokens > 1 and int(math.isqrt(num_tokens - 1)) ** 2 == (
                num_tokens - 1
            ):
                side = int(math.isqrt(num_tokens - 1))
                return (
                    out[:, 1:, :]
                    .transpose(1, 2)
                    .reshape(bsz, dim, side, side)
                    .contiguous()
                )

        return _tokens_to_spatial(
            out,
            input_height=height,
            input_width=width,
            patch_size=self.patch_size,
            embed_dim=self.embed_dim,
        )


class TerraTorchBackboneAdapter(GeoFoundationBackbone):
    """Adapter wrapping TerraTorch backbones into ``(B, D, H', W')``."""

    def __init__(
        self,
        model_name: str = "prithvi_eo_v2_300",
        model: Optional["nn.Module"] = None,
        pretrained: bool = True,
        in_channels: int = 6,
        embed_dim: Optional[int] = None,
        patch_size: Optional[int] = None,
        **kwargs: Any,
    ) -> None:
        _require_torch("TerraTorchBackboneAdapter")
        if model is None:
            if not check_terratorch_available():
                raise ImportError(
                    "TerraTorch is required for TerraTorchBackboneAdapter. "
                    "Install it with: pip install geoai-py[terratorch]"
                )
            backbone_key = model_name
            if model_name in FOUNDATION_MODELS and FOUNDATION_MODELS[model_name].get(
                "terratorch_key"
            ):
                backbone_key = FOUNDATION_MODELS[model_name]["terratorch_key"]

            try:
                import terratorch.models.backbones  # noqa: F401
                from terratorch.models.backbones.registry import BACKBONE_REGISTRY

                backbone = BACKBONE_REGISTRY.build(
                    backbone_key, pretrained=pretrained, **kwargs
                )
            except Exception as exc:
                raise RuntimeError(
                    f"TerraTorch failed to build backbone '{backbone_key}' for "
                    f"model '{model_name}': {exc}."
                ) from exc
        else:
            backbone = model

        resolved_patch = (
            patch_size
            if patch_size is not None
            else _infer_patch_size(backbone, default=16)
        )
        resolved_dim = (
            embed_dim
            if embed_dim is not None
            else _infer_embed_dim(backbone, in_channels=in_channels)
        )
        super().__init__(
            model_name=model_name,
            embed_dim=resolved_dim,
            patch_size=resolved_patch,
            in_channels=in_channels,
        )
        self.backbone = backbone

    def extract_features(self, x: "torch.Tensor") -> "torch.Tensor":
        """Extract spatial feature map ``(B, D, H', W')`` from a TerraTorch backbone."""
        height, width = int(x.shape[-2]), int(x.shape[-1])
        out = self.backbone(x)
        if isinstance(out, (list, tuple)):
            out = out[-1]
        if isinstance(out, dict):
            for key in ("features", "tokens", "last_hidden_state"):
                if key in out:
                    out = out[key]
                    break
        return _tokens_to_spatial(
            out,
            input_height=height,
            input_width=width,
            patch_size=self.patch_size,
            embed_dim=self.embed_dim,
        )


# ===========================================================================
# Lightweight LoRA & Backbone-Agnostic FoundationSegmenter
# ===========================================================================

_DEFAULT_LORA_TARGETS: Tuple[str, ...] = (
    "qkv",
    "q_proj",
    "k_proj",
    "v_proj",
    "out_proj",
    "proj",
    "fc1",
    "fc2",
)


def _validate_lora_alpha(alpha: Optional[float], rank: int) -> float:
    """Resolve and validate that LoRA alpha is positive and finite."""
    resolved = float(alpha) if alpha is not None else float(rank)
    if not math.isfinite(resolved) or resolved <= 0.0:
        raise ValueError(f"LoRA alpha must be positive and finite, got {alpha!r}")
    return resolved


class LoRALinear(_ModuleBase):
    """Low-Rank Adaptation wrapper for an ``nn.Linear`` projection layer.

    Freezes the wrapped ``original`` linear layer and learns low-rank matrices
    ``lora_A`` and ``lora_B`` such that::

        out = original(x) + (x @ lora_A.T @ lora_B.T) * (alpha / rank)
    """

    def __init__(
        self,
        original: "nn.Linear",
        rank: int = 4,
        alpha: Optional[float] = None,
    ) -> None:
        _require_torch("LoRALinear")
        if rank <= 0:
            raise ValueError(f"LoRA rank must be positive, got {rank}")
        resolved_alpha = _validate_lora_alpha(alpha, rank)
        super().__init__()
        self.original = original
        self.rank = int(rank)
        self.alpha = resolved_alpha
        self.in_features = int(original.in_features)
        self.out_features = int(original.out_features)

        device = original.weight.device
        dtype = original.weight.dtype
        self.lora_A = nn.Parameter(
            torch.empty(self.rank, self.in_features, device=device, dtype=dtype)
        )
        self.lora_B = nn.Parameter(
            torch.zeros(self.out_features, self.rank, device=device, dtype=dtype)
        )
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

        for param in self.original.parameters():
            param.requires_grad = False

    def forward(self, x: "torch.Tensor") -> "torch.Tensor":
        """Apply base linear projection plus scaled low-rank update."""
        base_out = self.original(x)
        lora_out = F.linear(F.linear(x, self.lora_A), self.lora_B)
        return base_out + lora_out * (self.alpha / self.rank)


def inject_lora(
    module: "nn.Module",
    rank: int = 4,
    alpha: Optional[float] = None,
    target_modules: Optional[Sequence[str]] = None,
) -> int:
    """Replace targeted ``nn.Linear`` layers inside ``module`` with :class:`LoRALinear`.

    Args:
        module: Root module to adapt in place.
        rank: Low-rank bottleneck dimension.
        alpha: Scaling factor (defaults to ``rank``).
        target_modules: Sequence of module name suffixes to match. If ``None``,
            matches standard attention/MLP projections and falls back to all
            ``nn.Linear`` layers when none of the standard suffixes appear.

    Returns:
        Number of ``nn.Linear`` layers wrapped with :class:`LoRALinear`.
    """
    _require_torch("inject_lora")
    if rank <= 0:
        raise ValueError(f"LoRA rank must be positive, got {rank}")
    resolved_alpha = _validate_lora_alpha(alpha, rank)

    parent_map: Dict[str, "nn.Module"] = {}
    for mod_name, mod in module.named_modules():
        for child_name, _child in mod.named_children():
            full_name = f"{mod_name}.{child_name}" if mod_name else child_name
            parent_map[full_name] = mod

    linear_entries: List[Tuple[str, "nn.Linear"]] = []
    for name, submod in list(module.named_modules()):
        if not name:
            continue
        if isinstance(submod, nn.Linear) and not name.endswith(".original"):
            parent = parent_map.get(name)
            attr_name = name.rsplit(".", 1)[-1]
            if isinstance(parent, nn.MultiheadAttention) and attr_name == "out_proj":
                logger.debug(
                    "Skipping LoRA replacement for MultiheadAttention.out_proj '%s' "
                    "because PyTorch accesses its weight and bias directly.",
                    name,
                )
                continue
            linear_entries.append((name, submod))

    if target_modules is not None:
        targets = tuple(target_modules)
        selected = [
            (name, submod)
            for name, submod in linear_entries
            if any(name == t or name.endswith(f".{t}") for t in targets)
        ]
    else:
        selected = [
            (name, submod)
            for name, submod in linear_entries
            if any(name == t or name.endswith(f".{t}") for t in _DEFAULT_LORA_TARGETS)
        ]
        if not selected:
            selected = linear_entries

    replaced = 0
    for name, submod in selected:
        if not name:
            continue
        parts = name.split(".")
        parent_mod: Any = module
        for part in parts[:-1]:
            parent_mod = getattr(parent_mod, part)
        setattr(
            parent_mod, parts[-1], LoRALinear(submod, rank=rank, alpha=resolved_alpha)
        )
        replaced += 1

    return replaced


class _FPNSegmentationHead(_ModuleBase):
    """Lightweight multi-scale FPN-style segmentation decoder head."""

    def __init__(self, embed_dim: int, num_classes: int, hidden_dim: int = 256) -> None:
        super().__init__()
        self.proj = nn.Sequential(
            nn.Conv2d(embed_dim, hidden_dim, kernel_size=1, bias=False),
            nn.BatchNorm2d(hidden_dim),
            nn.GELU(),
        )
        self.up1 = nn.Sequential(
            nn.Conv2d(hidden_dim, hidden_dim, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(hidden_dim),
            nn.GELU(),
        )
        self.up2 = nn.Sequential(
            nn.Conv2d(
                hidden_dim, hidden_dim // 2, kernel_size=3, padding=1, bias=False
            ),
            nn.BatchNorm2d(hidden_dim // 2),
            nn.GELU(),
        )
        self.classifier = nn.Conv2d(hidden_dim // 2, num_classes, kernel_size=1)

    def forward(self, x: "torch.Tensor") -> "torch.Tensor":
        feat = self.proj(x)
        h, w = int(feat.shape[-2]), int(feat.shape[-1])
        feat = F.interpolate(
            feat, size=(h * 2, w * 2), mode="bilinear", align_corners=False
        )
        feat = self.up1(feat)
        feat = F.interpolate(
            feat, size=(h * 4, w * 4), mode="bilinear", align_corners=False
        )
        feat = self.up2(feat)
        return self.classifier(feat)


class FoundationSegmenter(_ModuleBase):
    """Backbone-agnostic semantic segmenter with optional LoRA adaptation.

    Accepts any :class:`GeoFoundationBackbone`, a foundation model name
    resolvable via :func:`load_foundation_model`, or a custom ``nn.Module``.
    """

    def __init__(
        self,
        backbone: Union[GeoFoundationBackbone, str, "nn.Module"],
        num_classes: int = 2,
        head_type: str = "conv",
        hidden_dim: int = 256,
        use_lora: bool = True,
        lora_rank: int = 4,
        lora_alpha: Optional[float] = None,
        lora_target_modules: Optional[Sequence[str]] = None,
        freeze_backbone: bool = True,
        pretrained: bool = True,
        backend: Optional[str] = None,
        device: Optional[Union[str, "torch.device"]] = None,
        **backbone_kwargs: Any,
    ) -> None:
        _require_torch("FoundationSegmenter")
        super().__init__()

        if num_classes < 1:
            raise ValueError(f"num_classes must be >= 1, got {num_classes}")

        head_key = head_type.lower()
        if head_key not in ("linear", "conv", "fpn"):
            raise ValueError(
                f"Unknown head_type '{head_type}'. Expected one of: 'linear', 'conv', 'fpn'."
            )

        if isinstance(backbone, GeoFoundationBackbone):
            resolved_backbone = backbone
        elif isinstance(backbone, str):
            loaded = load_foundation_model(
                backbone,
                pretrained=pretrained,
                backend=backend,
                wrap=True,
                **backbone_kwargs,
            )
            if isinstance(loaded, GeoFoundationBackbone):
                resolved_backbone = loaded
            else:
                resolved_backbone = TimmBackboneAdapter(
                    model_name=backbone,
                    model=loaded,
                    **backbone_kwargs,
                )
        elif isinstance(backbone, nn.Module):
            resolved_backbone = TimmBackboneAdapter(
                model_name=backbone.__class__.__name__,
                model=backbone,
                **backbone_kwargs,
            )
        else:
            raise TypeError(
                "backbone must be a GeoFoundationBackbone, model name string, "
                f"or torch.nn.Module; got {type(backbone)}"
            )

        self.backbone: GeoFoundationBackbone = resolved_backbone
        self.num_classes = int(num_classes)
        self.head_type = head_key
        self.use_lora = bool(use_lora)
        self.lora_rank = int(lora_rank)
        if self.use_lora and self.lora_rank <= 0:
            raise ValueError(f"LoRA rank must be positive, got {lora_rank}")
        self.lora_alpha = (
            _validate_lora_alpha(lora_alpha, self.lora_rank)
            if self.use_lora or lora_alpha is not None
            else float(self.lora_rank)
        )

        if freeze_backbone or self.use_lora:
            self.backbone.freeze()

        self.num_lora_layers = 0
        if self.use_lora:
            self.num_lora_layers = inject_lora(
                self.backbone,
                rank=self.lora_rank,
                alpha=self.lora_alpha,
                target_modules=lora_target_modules,
            )

        embed_dim = self.backbone.embed_dim
        if head_key == "linear":
            self.decoder: nn.Module = nn.Conv2d(
                embed_dim, self.num_classes, kernel_size=1
            )
        elif head_key == "conv":
            self.decoder = nn.Sequential(
                nn.Conv2d(embed_dim, hidden_dim, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm2d(hidden_dim),
                nn.GELU(),
                nn.Conv2d(hidden_dim, hidden_dim, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm2d(hidden_dim),
                nn.GELU(),
                nn.Conv2d(hidden_dim, self.num_classes, kernel_size=1),
            )
        else:
            self.decoder = _FPNSegmentationHead(
                embed_dim=embed_dim,
                num_classes=self.num_classes,
                hidden_dim=hidden_dim,
            )

        if device is not None:
            target_device = torch.device(device)
            self.backbone.to(target_device)
            self.decoder.to(target_device)
        else:
            backbone_tensor = next(self.backbone.parameters(), None)
            if backbone_tensor is None:
                backbone_tensor = next(self.backbone.buffers(), None)
            if backbone_tensor is not None:
                self.decoder.to(device=backbone_tensor.device)

    def forward(self, x: "torch.Tensor") -> "torch.Tensor":
        """Run backbone feature extraction, segmentation head, and upsampling."""
        target_size = (int(x.shape[-2]), int(x.shape[-1]))
        features = self.backbone.extract_features(x)
        logits = self.decoder(features)
        if tuple(logits.shape[-2:]) != target_size:
            logits = F.interpolate(
                logits, size=target_size, mode="bilinear", align_corners=False
            )
        return logits

    def _named_lora_modules(self) -> List[Tuple[str, LoRALinear]]:
        """Return ``(name, module)`` pairs for all registered :class:`LoRALinear` layers."""
        return [
            (mod_name, mod)
            for mod_name, mod in self.named_modules()
            if isinstance(mod, LoRALinear)
        ]

    def _lora_param_keys(self) -> List[str]:
        """Return exact state_dict keys for ``lora_A`` and ``lora_B`` on LoRA modules."""
        keys: List[str] = []
        for mod_name, _mod in self._named_lora_modules():
            prefix = f"{mod_name}." if mod_name else ""
            keys.append(f"{prefix}lora_A")
            keys.append(f"{prefix}lora_B")
        return keys

    def lora_state_dict(self) -> Dict[str, "torch.Tensor"]:
        """Return a state dictionary containing only LoRA adapter parameters."""
        sd = self.state_dict()
        return {
            name: sd[name].detach().cpu().clone()
            for name in self._lora_param_keys()
            if name in sd
        }

    def save_lora_weights(self, path: str, include_decoder: bool = True) -> str:
        """Save LoRA adapter weights (and optionally the decoder head) safely.

        Args:
            path: Destination checkpoint path.
            include_decoder: If True (default), also persist the segmentation
                decoder head parameters so inference can be restored completely.

        Returns:
            The saved file path.
        """
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        lora_alphas = {
            mod_name: float(mod.alpha) for mod_name, mod in self._named_lora_modules()
        }
        payload: Dict[str, Any] = {
            "lora_state_dict": self.lora_state_dict(),
            "metadata": {
                "model_name": self.backbone.model_name,
                "num_classes": self.num_classes,
                "head_type": self.head_type,
                "lora_rank": self.lora_rank,
                "lora_alpha": self.lora_alpha,
                "lora_alphas": lora_alphas,
            },
        }
        if include_decoder:
            payload["decoder_state_dict"] = {
                k: v.detach().cpu().clone()
                for k, v in self.decoder.state_dict().items()
            }
        torch.save(payload, path)
        return path

    def load_lora_weights(
        self,
        path: str,
        map_location: Any = "cpu",
        strict: bool = False,
    ) -> Dict[str, List[str]]:
        """Load LoRA adapter weights safely via ``_safe_torch_load``.

        Checkpoints saved by :meth:`save_lora_weights` include ``lora_alpha``
        (and per-module ``lora_alphas``) in their metadata, which are validated
        and restored only onto fully loaded :class:`LoRALinear` modules so
        omitted layers in a partial (``strict=False``) checkpoint keep their
        existing scale. Raw tensor dictionaries without metadata retain the
        destination segmenter's configured ``lora_alpha`` scale.

        Only ``lora_A`` and ``lora_B`` parameters belonging to registered
        :class:`LoRALinear` modules can be written from ``lora_state_dict``,
        and all tensor shapes are validated before mutating live weights. If
        any step fails (including decoder restoration), the pre-load LoRA
        weights, ``lora_alpha`` scales, and decoder state are restored
        atomically.

        Args:
            path: Path to a checkpoint written by :meth:`save_lora_weights` or a
                raw LoRA state dictionary.
            map_location: Device mapping forwarded to ``torch.load``.
            strict: If True, raise if any expected LoRA keys are missing or
                unexpected keys are present.

        Returns:
            Dictionary with ``"missing_keys"`` and ``"unexpected_keys"``.
        """
        from ._torch_io import _safe_torch_load

        checkpoint = _safe_torch_load(path, map_location=map_location)
        if not isinstance(checkpoint, dict):
            raise ValueError(
                f"Expected a checkpoint dict from {path!r}, got {type(checkpoint)}"
            )

        saved_alpha: Optional[float] = None
        saved_module_alphas: Dict[str, float] = {}
        if "lora_state_dict" in checkpoint:
            lora_sd = checkpoint["lora_state_dict"]
            decoder_sd = checkpoint.get("decoder_state_dict")
            metadata = checkpoint.get("metadata")
            if isinstance(metadata, dict):
                if metadata.get("lora_alpha") is not None:
                    saved_alpha = _validate_lora_alpha(
                        float(metadata["lora_alpha"]), self.lora_rank
                    )
                raw_mod_alphas = metadata.get("lora_alphas")
                if isinstance(raw_mod_alphas, dict):
                    for mod_name, mod_alpha in raw_mod_alphas.items():
                        saved_module_alphas[str(mod_name)] = _validate_lora_alpha(
                            float(mod_alpha), self.lora_rank
                        )
        else:
            lora_sd = checkpoint
            decoder_sd = None

        if not isinstance(lora_sd, dict):
            raise ValueError(
                f"Expected lora_state_dict to be a dict, got {type(lora_sd)}"
            )

        current_sd = self.state_dict()
        named_lora = self._named_lora_modules()
        expected_lora_keys = set(self._lora_param_keys())
        missing_lora_keys = sorted(expected_lora_keys - set(lora_sd.keys()))
        missing_keys = list(missing_lora_keys)
        unexpected_keys = sorted(set(lora_sd.keys()) - expected_lora_keys)

        if strict and (missing_keys or unexpected_keys):
            raise RuntimeError(
                f"LoRA checkpoint mismatch: missing={missing_keys}, "
                f"unexpected={unexpected_keys}"
            )

        # Validate tensor types and exact shapes before modifying any live weights
        matched_keys = sorted(expected_lora_keys & set(lora_sd.keys()))
        matched_set = set(matched_keys)
        for key in matched_keys:
            tensor = lora_sd[key]
            if not isinstance(tensor, torch.Tensor):
                raise TypeError(
                    f"Expected torch.Tensor for LoRA key '{key}', got {type(tensor)}"
                )
            if tuple(tensor.shape) != tuple(current_sd[key].shape):
                raise RuntimeError(
                    f"Shape mismatch for LoRA parameter '{key}': checkpoint has "
                    f"{tuple(tensor.shape)}, model expects {tuple(current_sd[key].shape)}."
                )

        # Determine per-module alpha updates before mutating state
        module_alpha_updates: List[Tuple[LoRALinear, float]] = []
        for mod_name, mod in named_lora:
            prefix = f"{mod_name}." if mod_name else ""
            has_a = f"{prefix}lora_A" in matched_set
            has_b = f"{prefix}lora_B" in matched_set
            target_alpha = saved_module_alphas.get(mod_name, saved_alpha)
            if target_alpha is None:
                continue
            if has_a and has_b:
                module_alpha_updates.append((mod, target_alpha))
            elif has_a or has_b:
                if target_alpha != mod.alpha:
                    raise RuntimeError(
                        f"Partial LoRA checkpoint supplies only one factor for "
                        f"'{mod_name}' with mismatched lora_alpha "
                        f"({target_alpha} vs {mod.alpha})."
                    )

        # Snapshot current state so failures leave the segmenter completely unchanged
        lora_backup = {k: current_sd[k].detach().clone() for k in matched_keys}
        prev_alpha = self.lora_alpha
        prev_module_alphas = [(mod, mod.alpha) for _name, mod in named_lora]
        decoder_backup = (
            {k: v.detach().clone() for k, v in self.decoder.state_dict().items()}
            if decoder_sd is not None
            else None
        )

        try:
            with torch.no_grad():
                for key in matched_keys:
                    current_sd[key].copy_(
                        lora_sd[key].to(
                            device=current_sd[key].device,
                            dtype=current_sd[key].dtype,
                        )
                    )

            for mod, new_alpha in module_alpha_updates:
                mod.alpha = new_alpha
            if saved_alpha is not None and not missing_lora_keys:
                self.lora_alpha = saved_alpha

            if decoder_sd is not None:
                dec_result = self.decoder.load_state_dict(decoder_sd, strict=strict)
                missing_keys.extend(f"decoder.{k}" for k in dec_result.missing_keys)
                unexpected_keys.extend(
                    f"decoder.{k}" for k in dec_result.unexpected_keys
                )
        except BaseException:
            with torch.no_grad():
                for key, orig_tensor in lora_backup.items():
                    current_sd[key].copy_(orig_tensor)
            self.lora_alpha = prev_alpha
            for mod, orig_alpha in prev_module_alphas:
                mod.alpha = orig_alpha
            if decoder_backup is not None:
                self.decoder.load_state_dict(decoder_backup, strict=True)
            raise

        return {
            "missing_keys": missing_keys,
            "unexpected_keys": unexpected_keys,
        }


def load_foundation_model(
    name: str,
    pretrained: bool = True,
    backend: Optional[str] = None,
    wrap: bool = False,
    **kwargs: Any,
) -> Any:
    """Load a foundation model backbone via TerraTorch or a native adapter.

    Downloads pre-trained weights from HuggingFace (when ``pretrained=True``)
    and returns a ``torch.nn.Module`` ready for inference or fine-tuning.
    When ``backend`` is specified (one of ``"timm"``, ``"dinov3"``,
    ``"prithvi"``, ``"universat"``, ``"terratorch"``) or ``wrap=True``, a
    unified :class:`GeoFoundationBackbone` adapter is returned. Prefix syntax
    such as ``"timm:resnet18"`` or ``"dinov3:dinov3_vitl16"`` is also
    supported.

    Args:
        name: Registry key for the model (e.g. ``"prithvi-eo-2.0-300m"``),
            or a backend-specific model identifier when ``backend`` or a
            ``"<backend>:<model_name>"`` prefix is used.
        pretrained: If True (default), download and load pre-trained weights.
            Set to False to get a randomly initialised backbone with the
            correct architecture.
        backend: Optional explicit backend adapter name: ``"timm"``,
            ``"dinov3"``, ``"prithvi"``, ``"universat"``, or ``"terratorch"``.
        wrap: If True, return a :class:`GeoFoundationBackbone` adapter even
            when loading through the default TerraTorch registry path.
        **kwargs: Additional keyword arguments forwarded to the backend
            constructor (e.g. ``num_frames``, ``in_chans``, ``in_channels``).

    Returns:
        A ``torch.nn.Module`` backbone (or :class:`GeoFoundationBackbone` when
        using an adapter backend or ``wrap=True``).

    Raises:
        ValueError: If ``name`` is not in the registry or ``backend`` is unknown.
        NotImplementedError: If the model does not yet have loader support.
        ImportError: If the required backend package (such as TerraTorch) is
            not installed.
        RuntimeError: If the backend backbone build fails.

    Example:
        >>> import geoai
        >>> model = geoai.load_foundation_model("prithvi-eo-2.0-300m")
        >>> backbone = geoai.load_foundation_model("resnet18", backend="timm", pretrained=False)
    """
    resolved_backend = backend.lower() if backend is not None else None
    resolved_name = name

    if resolved_backend is None and ":" in name:
        prefix, rest = name.split(":", 1)
        if prefix.lower() in ("timm", "dinov3", "prithvi", "universat", "terratorch"):
            resolved_backend = prefix.lower()
            resolved_name = rest

    if resolved_backend is not None:
        if resolved_backend == "timm":
            return TimmBackboneAdapter(
                model_name=resolved_name, pretrained=pretrained, **kwargs
            )
        if resolved_backend == "dinov3":
            return DINOv3BackboneAdapter(
                model_name=resolved_name, pretrained=pretrained, **kwargs
            )
        if resolved_backend == "prithvi":
            return PrithviBackboneAdapter(
                model_name=resolved_name, pretrained=pretrained, **kwargs
            )
        if resolved_backend == "universat":
            return UniverSatBackboneAdapter(
                model_name=resolved_name, pretrained=pretrained, **kwargs
            )
        if resolved_backend == "terratorch":
            return TerraTorchBackboneAdapter(
                model_name=resolved_name, pretrained=pretrained, **kwargs
            )
        raise ValueError(
            f"Unknown backend '{backend}'. Valid options: "
            "timm, dinov3, prithvi, universat, terratorch"
        )

    if name not in FOUNDATION_MODELS:
        available = ", ".join(sorted(FOUNDATION_MODELS.keys()))
        raise ValueError(
            f"Unknown foundation model '{name}'. Available models: {available}"
        )

    info = FOUNDATION_MODELS[name]

    if not info["terratorch_supported"]:
        if name == "universat":
            return UniverSatBackboneAdapter(
                model_name=info.get("huggingface_id") or "g-astruc/UniverSat",
                pretrained=pretrained,
                **kwargs,
            )
        ref = info["huggingface_id"] or info["code_url"] or "see paper"
        raise NotImplementedError(
            f"'{name}' ({info['name']}) does not yet have TerraTorch support. "
            f"Load it directly from: {ref}"
        )

    if not check_terratorch_available():
        raise ImportError(
            "TerraTorch is required to load foundation models. "
            "Install it with: pip install geoai-py[terratorch]"
        )

    backbone_key = info["terratorch_key"]

    try:
        import terratorch.models.backbones  # noqa: F401
        from terratorch.models.backbones.registry import BACKBONE_REGISTRY

        model = BACKBONE_REGISTRY.build(backbone_key, pretrained=pretrained, **kwargs)
        logger.info("Loaded '%s' via TerraTorch backbone key '%s'.", name, backbone_key)
        if wrap:
            return TerraTorchBackboneAdapter(model_name=name, model=model)
        return model
    except Exception as exc:
        raise RuntimeError(
            f"TerraTorch failed to build backbone '{backbone_key}' for model "
            f"'{name}': {exc}. "
            "Check https://torchgeo.github.io/terratorch for supported "
            "backbone configurations."
        ) from exc
