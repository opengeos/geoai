"""Module for working with geospatial embedding datasets from TorchGeo.

This module provides a unified, easy-to-use interface for loading, exploring,
visualizing, and analyzing pre-computed Earth embedding datasets introduced
in TorchGeo v0.9.0. These embeddings are pre-computed representations from
geospatial foundation models that encode satellite imagery into compact
vector representations.

Two types of embedding datasets are supported:

- **Patch-based (NonGeoDataset)**: Each sample is a single embedding vector
  for a geographic patch (e.g., ClayEmbeddings, MajorTOMEmbeddings).
  Data is stored in GeoParquet files.

- **Pixel-based (RasterDataset)**: Each pixel contains an embedding vector,
  stored as multi-band GeoTIFF rasters (e.g., GoogleSatelliteEmbedding,
  TesseraEmbeddings).

Example usage:

    >>> import geoai
    >>> # List available embedding datasets
    >>> geoai.list_embedding_datasets()
    >>> # Load a patch-based dataset
    >>> ds = geoai.load_embedding_dataset("clay", root="path/to/data.parquet")
    >>> # Load a pixel-based dataset
    >>> ds = geoai.load_embedding_dataset("google_satellite", paths="path/to/data")
"""

import logging
import os
import uuid
import warnings
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

logger = logging.getLogger(__name__)

__all__ = [
    "list_embedding_datasets",
    "load_embedding_dataset",
    "get_embedding_info",
    "extract_patch_embeddings",
    "extract_pixel_embeddings",
    "visualize_embeddings",
    "plot_embedding_vector",
    "plot_embedding_raster",
    "cluster_embeddings",
    "embedding_similarity",
    "train_embedding_classifier",
    "compare_embeddings",
    "embedding_to_geotiff",
    "EMBEDDING_DATASETS",
    "download_google_satellite_embedding",
    "GeoEmbeddingIndex",
]

# ---------------------------------------------------------------------------
# Embedding dataset registry
# ---------------------------------------------------------------------------

EMBEDDING_DATASETS: Dict[str, Dict[str, Any]] = {
    "clay": {
        "class_name": "ClayEmbeddings",
        "kind": "patch",
        "base": "NonGeoDataset",
        "spatial_extent": "Global*",
        "spatial_resolution": "5.12 km",
        "temporal_extent": "2018-2023*",
        "dimensions": 768,
        "dtype": "float32",
        "license": "ODC-By-1.0",
        "description": (
            "Clay v0 and v1.5 embeddings from the Clay Foundation Model. "
            "Stored as GeoParquet files."
        ),
        "paper": "https://clay-foundation.github.io/model/",
        "data_source": "https://source.coop/clay/clay-model-v0-embeddings",
    },
    "major_tom": {
        "class_name": "MajorTOMEmbeddings",
        "kind": "patch",
        "base": "NonGeoDataset",
        "spatial_extent": "Global",
        "spatial_resolution": "2.14-3.56 km",
        "temporal_extent": "2015-2024*",
        "dimensions": 2048,
        "dtype": "float32",
        "license": "CC-BY-SA-4.0",
        "description": (
            "Major TOM (Terrestrial Observation Metaset) embeddings created "
            "from Major TOM Core using foundation models."
        ),
        "paper": "https://arxiv.org/abs/2412.05600",
        "data_source": "https://huggingface.co/Major-TOM",
    },
    "earth_index": {
        "class_name": "EarthIndexEmbeddings",
        "kind": "patch",
        "base": "NonGeoDataset",
        "spatial_extent": "Global",
        "spatial_resolution": "320 m",
        "temporal_extent": "2024",
        "dimensions": 384,
        "dtype": "float32",
        "license": "CC-BY-4.0",
        "description": (
            "Earth Index v2 embeddings from Sentinel-2 mosaics using the "
            "SoftCon model. Stored as GeoParquet."
        ),
        "paper": "https://source.coop/earthgenome/earthindexembeddings",
        "data_source": "https://source.coop/earthgenome/earthindexembeddings",
    },
    "earth_embeddings": {
        "class_name": "EarthEmbeddings",
        "kind": "patch",
        "base": "NonGeoDataset",
        "spatial_extent": "Global*",
        "spatial_resolution": "2.24-3.84 km",
        "temporal_extent": "2015-2024*",
        "dimensions": "256-1152",
        "dtype": "float16, float32",
        "license": "CC-BY-SA-4.0",
        "description": (
            "Pre-computed embeddings of MajorTOM-Core-S2L2A imagery using "
            "SatCLIP, FarSLIP, DINOv2, and SigLIP models."
        ),
        "paper": "https://huggingface.co/datasets/ML4Sustain/EarthEmbeddings",
        "data_source": "https://huggingface.co/datasets/ML4Sustain/EarthEmbeddings",
    },
    "copernicus_embed": {
        "class_name": "CopernicusEmbed",
        "kind": "pixel",
        "base": "RasterDataset",
        "spatial_extent": "Global",
        "spatial_resolution": "0.25 deg",
        "temporal_extent": "2021",
        "dimensions": 768,
        "dtype": "float32",
        "license": "CC-BY-4.0",
        "description": (
            "Copernicus-Embed aggregates all available Copernicus satellite "
            "modalities into a 0.25 deg grid of 768-D embedding vectors."
        ),
        "paper": "https://arxiv.org/abs/2503.11849",
        "data_source": "https://github.com/zhu-xlab/Copernicus-FM",
    },
    "presto": {
        "class_name": "PrestoEmbeddings",
        "kind": "pixel",
        "base": "RasterDataset",
        "spatial_extent": "Togo",
        "spatial_resolution": "10 m",
        "temporal_extent": "2019-2020",
        "dimensions": 128,
        "dtype": "uint16",
        "license": "CC-BY-4.0",
        "description": (
            "Presto geospatial embeddings for Togo at 10m resolution, compressing "
            "a year of Sentinel-1, Sentinel-2, ERA5, and SRTM data into 128-D vectors."
        ),
        "paper": "https://arxiv.org/abs/2511.02923",
        "data_source": "https://huggingface.co/datasets/izvonkov/Togo_Presto_Embeddings",
    },
    "tessera": {
        "class_name": "TesseraEmbeddings",
        "kind": "pixel",
        "base": "RasterDataset",
        "spatial_extent": "Global",
        "spatial_resolution": "10 m",
        "temporal_extent": "2017-2025*",
        "dimensions": 128,
        "dtype": "int8 -> float32",
        "license": "CC0-1.0",
        "description": (
            "Tessera foundation model embeddings from Sentinel-1 and Sentinel-2 "
            "imagery. 128-channel representations at 10m resolution."
        ),
        "paper": "https://arxiv.org/abs/2506.20380",
        "data_source": "https://github.com/ucam-eo/geotessera",
    },
    "google_satellite": {
        "class_name": "GoogleSatelliteEmbedding",
        "kind": "pixel",
        "base": "RasterDataset",
        "spatial_extent": "Global",
        "spatial_resolution": "10 m",
        "temporal_extent": "2017-2025",
        "dimensions": 64,
        "dtype": "int8 -> float64",
        "license": "CC-BY-4.0",
        "description": (
            "Google / AlphaEarth Foundations satellite embeddings. "
            "Unit-length 64-D embeddings from optical, radar, LiDAR, and more."
        ),
        "paper": "https://arxiv.org/abs/2507.22291",
        "data_source": (
            "https://developers.google.com/earth-engine/datasets/catalog/"
            "GOOGLE_SATELLITE_EMBEDDING_V1_ANNUAL"
        ),
    },
    "embedded_seamless": {
        "class_name": "EmbeddedSeamlessData",
        "kind": "pixel",
        "base": "RasterDataset",
        "spatial_extent": "Global",
        "spatial_resolution": "30 m",
        "temporal_extent": "2000-2024",
        "dimensions": 12,
        "dtype": "uint16 -> float32",
        "license": "CC-BY-4.0",
        "description": (
            "Embedded Seamless Data (ESD) compresses Landsat, MODIS, and NASADEM "
            "observations into 12-D embeddings at 30m resolution."
        ),
        "paper": "https://arxiv.org/abs/2601.11183",
        "data_source": "https://data-starcloud.pcl.ac.cn/iearthdata/64",
    },
}


def list_embedding_datasets(
    kind: Optional[str] = None,
    as_dataframe: bool = True,
    verbose: bool = True,
) -> Union[pd.DataFrame, Dict[str, Dict[str, Any]]]:
    """List all available embedding datasets from TorchGeo v0.9.0.

    Args:
        kind: Filter by dataset kind. One of ``"patch"`` (NonGeoDataset) or
            ``"pixel"`` (RasterDataset). If None, list all datasets.
        as_dataframe: If True, return a pandas DataFrame. Otherwise return
            a dictionary.
        verbose: If True, print a summary table to the console.

    Returns:
        A DataFrame or dictionary describing the available datasets.

    Example:
        >>> import geoai
        >>> df = geoai.list_embedding_datasets()
        >>> df = geoai.list_embedding_datasets(kind="patch")
    """
    datasets = EMBEDDING_DATASETS
    if kind is not None:
        kind = kind.lower()
        if kind not in ("patch", "pixel"):
            raise ValueError(f"kind must be 'patch' or 'pixel', got '{kind}'")
        datasets = {k: v for k, v in datasets.items() if v["kind"] == kind}

    if not as_dataframe:
        return datasets

    rows = []
    for name, info in datasets.items():
        rows.append(
            {
                "name": name,
                "class": info["class_name"],
                "kind": info["kind"],
                "spatial_extent": info["spatial_extent"],
                "resolution": info["spatial_resolution"],
                "temporal_extent": info["temporal_extent"],
                "dimensions": info["dimensions"],
                "dtype": info["dtype"],
                "license": info["license"],
            }
        )
    df = pd.DataFrame(rows)
    if verbose:
        logger.info("\n%s", df.to_string(index=False))
    return df


def _get_dataset_class(name: str) -> Any:
    """Import and return the torchgeo dataset class by registry name.

    Args:
        name: Registry name (key from EMBEDDING_DATASETS).

    Returns:
        The torchgeo dataset class.

    Raises:
        ValueError: If name is not found in the registry.
        ImportError: If torchgeo >= 0.9.0 is not installed.
    """
    if name not in EMBEDDING_DATASETS:
        available = ", ".join(sorted(EMBEDDING_DATASETS.keys()))
        raise ValueError(f"Unknown embedding dataset '{name}'. Available: {available}")

    class_name = EMBEDDING_DATASETS[name]["class_name"]

    try:
        import torchgeo.datasets as tgd

        cls = getattr(tgd, class_name, None)
        if cls is None:
            raise ImportError(
                f"torchgeo.datasets.{class_name} not found. "
                "Please upgrade torchgeo to >= 0.9.0: pip install -U torchgeo"
            )
        return cls
    except ImportError:
        raise ImportError(
            "torchgeo >= 0.9.0 is required for embedding datasets. "
            "Install with: pip install -U torchgeo"
        )


def load_embedding_dataset(
    name: str,
    root: Optional[str] = None,
    paths: Optional[Union[str, List[str]]] = None,
    transforms: Optional[Callable] = None,
    **kwargs: Any,
) -> Any:
    """Load an embedding dataset by name.

    This is a unified factory function that instantiates the correct
    torchgeo embedding dataset class based on the name.

    For **patch-based** datasets (``kind="patch"``), pass the ``root``
    parameter pointing to a GeoParquet file. For **pixel-based** datasets
    (``kind="pixel"``), pass the ``paths`` parameter pointing to a
    directory of GeoTIFF files.

    Args:
        name: Registry name of the dataset (e.g., ``"clay"``,
            ``"google_satellite"``). Use :func:`list_embedding_datasets` to
            see all available names.
        root: Root directory or file path (used by patch-based datasets).
        paths: One or more directories containing GeoTIFF files (used by
            pixel-based datasets).
        transforms: Optional transform function applied to each sample.
        **kwargs: Additional keyword arguments passed to the dataset
            constructor (e.g., ``crs``, ``res``, ``bands``, ``cache``,
            ``download``, ``time_series``).

    Returns:
        A torchgeo dataset instance.

    Raises:
        ValueError: If required arguments are missing or name is unknown.

    Example:
        >>> import geoai
        >>> # Patch-based dataset
        >>> ds = geoai.load_embedding_dataset(
        ...     "clay", root="path/to/clay_embeddings.parquet"
        ... )
        >>> sample = ds[0]
        >>> print(sample["embedding"].shape)
        >>> # Pixel-based dataset
        >>> ds = geoai.load_embedding_dataset(
        ...     "google_satellite", paths="path/to/geotiffs/"
        ... )
    """
    if name not in EMBEDDING_DATASETS:
        available = ", ".join(sorted(EMBEDDING_DATASETS.keys()))
        raise ValueError(f"Unknown embedding dataset '{name}'. Available: {available}")

    info = EMBEDDING_DATASETS[name]
    cls = _get_dataset_class(name)
    kind = info["kind"]

    if kind == "patch":
        if root is None:
            raise ValueError(
                f"Patch-based dataset '{name}' requires the 'root' parameter "
                "pointing to a GeoParquet file."
            )
        return cls(root=root, transforms=transforms, **kwargs)
    else:
        if paths is None and root is not None:
            paths = root
        if paths is None:
            raise ValueError(
                f"Pixel-based dataset '{name}' requires the 'paths' parameter "
                "pointing to a directory of GeoTIFF files."
            )
        return cls(paths=paths, transforms=transforms, **kwargs)


def get_embedding_info(name: str) -> Dict[str, Any]:
    """Get detailed information about an embedding dataset.

    Args:
        name: Registry name of the dataset.

    Returns:
        Dictionary with dataset metadata.

    Raises:
        ValueError: If name is not found in the registry.

    Example:
        >>> import geoai
        >>> info = geoai.get_embedding_info("google_satellite")
        >>> print(info["description"])
    """
    if name not in EMBEDDING_DATASETS:
        available = ", ".join(sorted(EMBEDDING_DATASETS.keys()))
        raise ValueError(f"Unknown embedding dataset '{name}'. Available: {available}")
    return EMBEDDING_DATASETS[name].copy()


# ---------------------------------------------------------------------------
# Embedding extraction utilities
# ---------------------------------------------------------------------------


def extract_patch_embeddings(
    dataset: Any,
    max_samples: Optional[int] = None,
    device: Optional[str] = None,
) -> Dict[str, np.ndarray]:
    """Extract embeddings, coordinates, and timestamps from a patch-based dataset.

    Iterates over a patch-based (NonGeoDataset) embedding dataset and
    collects all embedding vectors along with their spatial and temporal
    metadata into NumPy arrays.

    Args:
        dataset: A patch-based embedding dataset (e.g., ClayEmbeddings).
        max_samples: Maximum number of samples to extract. If None, extract
            all samples.
        device: Device for tensor operations (unused, kept for API symmetry).

    Returns:
        Dictionary with keys:

        - ``"embeddings"``: ndarray of shape ``(N, D)``
        - ``"x"``: ndarray of shape ``(N,)`` with longitudes
        - ``"y"``: ndarray of shape ``(N,)`` with latitudes
        - ``"t"``: ndarray of shape ``(N,)`` with timestamps (if available)

    Example:
        >>> import geoai
        >>> ds = geoai.load_embedding_dataset("clay", root="data.parquet")
        >>> data = geoai.extract_patch_embeddings(ds, max_samples=1000)
        >>> print(data["embeddings"].shape)
    """
    n = len(dataset)
    if max_samples is not None:
        n = min(n, max_samples)

    embeddings = []
    xs = []
    ys = []
    ts = []

    for i in range(n):
        sample = dataset[i]
        embeddings.append(sample["embedding"].numpy())
        if "x" in sample:
            xs.append(sample["x"].item())
        if "y" in sample:
            ys.append(sample["y"].item())
        if "t" in sample:
            ts.append(sample["t"].item())

    result = {"embeddings": np.stack(embeddings)}
    if xs:
        result["x"] = np.array(xs)
    if ys:
        result["y"] = np.array(ys)
    if ts:
        result["t"] = np.array(ts)

    return result


def extract_pixel_embeddings(
    dataset: Any,
    sampler: Any = None,
    num_samples: int = 100,
    size: float = 256,
    flatten: bool = True,
) -> Dict[str, Any]:
    """Extract embeddings from a pixel-based (RasterDataset) embedding dataset.

    Uses a TorchGeo sampler to draw spatial patches and returns the
    embedding tensors. If ``flatten=True``, pixels are reshaped to
    ``(N_total_pixels, D)``.

    Args:
        dataset: A pixel-based embedding dataset (e.g., GoogleSatelliteEmbedding).
        sampler: A torchgeo sampler instance. If None, a RandomGeoSampler is
            created with the given ``num_samples`` and ``size``.
        num_samples: Number of random samples to draw (used only when
            ``sampler`` is None).
        size: Patch size in dataset CRS units (used only when ``sampler``
            is None).
        flatten: If True, flatten spatial dimensions so that the result
            has shape ``(N, D)`` where N is the total number of pixels.

    Returns:
        Dictionary with keys:

        - ``"embeddings"``: ndarray of shape ``(N, D)`` if flattened, or
          list of arrays of shape ``(C, H, W)``
        - ``"bounds"``: list of bounding box tensors for each sample

    Example:
        >>> import geoai
        >>> ds = geoai.load_embedding_dataset(
        ...     "google_satellite", paths="data/"
        ... )
        >>> data = geoai.extract_pixel_embeddings(ds, num_samples=50)
        >>> print(data["embeddings"].shape)
    """
    from torchgeo.samplers import RandomGeoSampler

    if sampler is None:
        sampler = RandomGeoSampler(dataset, size=size, length=num_samples)

    all_embeddings = []
    all_bounds = []

    for query in sampler:
        sample = dataset[query]
        image = sample["image"]  # (C, H, W)
        all_bounds.append(sample.get("bounds"))

        if flatten:
            # (C, H, W) -> (H*W, C)
            c, h, w = image.shape
            pixels = image.permute(1, 2, 0).reshape(-1, c)
            all_embeddings.append(pixels.numpy())
        else:
            all_embeddings.append(image.numpy())

    result: Dict[str, Any] = {"bounds": all_bounds}
    if flatten:
        result["embeddings"] = np.concatenate(all_embeddings, axis=0)
    else:
        result["embeddings"] = all_embeddings

    return result


# ---------------------------------------------------------------------------
# Visualization utilities
# ---------------------------------------------------------------------------


def visualize_embeddings(
    embeddings: np.ndarray,
    labels: Optional[np.ndarray] = None,
    label_names: Optional[List[str]] = None,
    method: str = "pca",
    n_components: int = 2,
    figsize: Tuple[int, int] = (8, 8),
    cmap: str = "tab10",
    alpha: float = 0.6,
    s: int = 5,
    title: Optional[str] = None,
    save_path: Optional[str] = None,
    **kwargs: Any,
) -> plt.Figure:
    """Visualize high-dimensional embeddings in 2D using dimensionality reduction.

    Supports PCA, t-SNE, and UMAP for projecting embedding vectors into a
    2D scatter plot.

    Args:
        embeddings: Array of shape ``(N, D)`` containing embedding vectors.
        labels: Optional integer labels of shape ``(N,)`` for coloring points.
        label_names: Optional list of label names for the legend.
        method: Dimensionality reduction method. One of ``"pca"``, ``"tsne"``,
            or ``"umap"``.
        n_components: Number of components for the projection (2 or 3).
        figsize: Figure size in inches.
        cmap: Matplotlib colormap name.
        alpha: Point transparency.
        s: Point size.
        title: Plot title. If None, an automatic title is generated.
        save_path: If provided, save the figure to this path.
        **kwargs: Additional keyword arguments passed to the reducer
            (e.g., ``perplexity`` for t-SNE, ``n_neighbors`` for UMAP).

    Returns:
        A matplotlib Figure.

    Raises:
        ValueError: If an unsupported method is specified.
        ImportError: If required libraries are not installed.

    Example:
        >>> import geoai
        >>> fig = geoai.visualize_embeddings(
        ...     embeddings, labels=labels, method="pca"
        ... )
    """
    method = method.lower()
    if method not in ("pca", "tsne", "umap"):
        raise ValueError(f"method must be 'pca', 'tsne', or 'umap', got '{method}'")

    # Dimensionality reduction
    if method == "pca":
        from sklearn.decomposition import PCA

        pca_kwargs = {"n_components": n_components, "whiten": True}
        pca_kwargs.update(kwargs)
        reducer = PCA(**pca_kwargs)
        reduced = reducer.fit_transform(embeddings)
        explained = reducer.explained_variance_ratio_.sum()
        default_title = f"PCA of Embeddings (explained variance: {explained:.1%})"
    elif method == "tsne":
        from sklearn.manifold import TSNE

        tsne_kwargs = {"n_components": n_components, "random_state": 42}
        tsne_kwargs.update(kwargs)
        reducer = TSNE(**tsne_kwargs)
        reduced = reducer.fit_transform(embeddings)
        default_title = "t-SNE of Embeddings"
    else:  # umap
        try:
            import umap

            umap_kwargs = {"n_components": n_components, "random_state": 42}
            umap_kwargs.update(kwargs)
            reducer = umap.UMAP(**umap_kwargs)
            reduced = reducer.fit_transform(embeddings)
            default_title = "UMAP of Embeddings"
        except ImportError:
            raise ImportError(
                "umap-learn is required for UMAP visualization. "
                "Install with: pip install umap-learn"
            )

    title = title or default_title

    fig, ax = plt.subplots(figsize=figsize)
    scatter_kwargs = dict(s=s, alpha=alpha)
    if labels is not None:
        scatter_kwargs["c"] = labels
        scatter_kwargs["cmap"] = cmap
    scatter = ax.scatter(
        reduced[:, 0],
        reduced[:, 1],
        **scatter_kwargs,
    )

    if labels is not None:
        handles, _ = scatter.legend_elements()
        if label_names is not None:
            ax.legend(handles, label_names, title="Classes", loc="best")
        else:
            ax.legend(*scatter.legend_elements(), title="Classes", loc="best")

    ax.set_title(title)
    ax.set_xlabel("Component 1")
    ax.set_ylabel("Component 2")
    fig.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        logger.info(f"Figure saved to {save_path}")

    return fig


def plot_embedding_vector(
    embedding: Union[np.ndarray, torch.Tensor],
    title: Optional[str] = "Embedding Vector",
    figsize: Tuple[int, int] = (10, 3),
    save_path: Optional[str] = None,
) -> plt.Figure:
    """Plot a single embedding vector as a line chart.

    Args:
        embedding: 1D array or tensor of shape ``(D,)``.
        title: Plot title.
        figsize: Figure size.
        save_path: If provided, save the figure to this path.

    Returns:
        A matplotlib Figure.

    Example:
        >>> import geoai
        >>> ds = geoai.load_embedding_dataset("clay", root="data.parquet")
        >>> sample = ds[0]
        >>> fig = geoai.plot_embedding_vector(sample["embedding"])
    """
    if isinstance(embedding, torch.Tensor):
        embedding = embedding.numpy()

    fig, ax = plt.subplots(figsize=figsize)
    ax.plot(embedding)
    ax.set_xlabel("Dimension")
    ax.set_ylabel("Value")
    if title:
        ax.set_title(title)
    fig.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")

    return fig


def plot_embedding_raster(
    image: Union[np.ndarray, torch.Tensor],
    method: str = "pca",
    figsize: Tuple[int, int] = (8, 8),
    title: Optional[str] = "Embedding Visualization",
    save_path: Optional[str] = None,
) -> plt.Figure:
    """Visualize a pixel-based embedding raster using PCA to create an RGB image.

    Projects high-dimensional embedding bands into 3 principal components
    for RGB visualization.

    Args:
        image: Embedding tensor of shape ``(C, H, W)`` or ``(H, W, C)``.
        method: Projection method. Currently only ``"pca"`` is supported.
        figsize: Figure size.
        title: Plot title.
        save_path: If provided, save the figure to this path.

    Returns:
        A matplotlib Figure.

    Example:
        >>> import geoai
        >>> ds = geoai.load_embedding_dataset(
        ...     "google_satellite", paths="data/"
        ... )
        >>> from torchgeo.samplers import RandomGeoSampler
        >>> sampler = RandomGeoSampler(ds, size=256, length=1)
        >>> sample = ds[next(iter(sampler))]
        >>> fig = geoai.plot_embedding_raster(sample["image"])
    """
    if isinstance(image, torch.Tensor):
        image = image.numpy()

    # Ensure (C, H, W) format
    if image.ndim == 3 and image.shape[2] < image.shape[0]:
        # Likely (H, W, C) format
        image = np.transpose(image, (2, 0, 1))

    c, h, w = image.shape
    # Reshape to (H*W, C) for PCA
    pixels = image.reshape(c, -1).T  # (H*W, C)

    from sklearn.decomposition import PCA

    pca = PCA(n_components=3)
    rgb = pca.fit_transform(pixels)

    # Normalize to [0, 1]
    rgb -= rgb.min(axis=0, keepdims=True)
    maxvals = rgb.max(axis=0, keepdims=True)
    maxvals[maxvals == 0] = 1
    rgb /= maxvals
    rgb = rgb.reshape(h, w, 3)

    fig, ax = plt.subplots(figsize=figsize)
    ax.imshow(rgb)
    ax.axis("off")
    if title:
        ax.set_title(title)
    fig.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")

    return fig


# ---------------------------------------------------------------------------
# Analysis utilities
# ---------------------------------------------------------------------------


def cluster_embeddings(
    embeddings: np.ndarray,
    n_clusters: int = 10,
    method: str = "kmeans",
    random_state: int = 42,
    **kwargs: Any,
) -> Dict[str, Any]:
    """Cluster embedding vectors using unsupervised methods.

    Args:
        embeddings: Array of shape ``(N, D)``.
        n_clusters: Number of clusters.
        method: Clustering method. One of ``"kmeans"``, ``"spectral"``,
            or ``"dbscan"``.
        random_state: Random seed for reproducibility.
        **kwargs: Additional keyword arguments passed to the clustering
            algorithm.

    Returns:
        Dictionary with keys:

        - ``"labels"``: ndarray of cluster assignments of shape ``(N,)``
        - ``"model"``: the fitted clustering model
        - ``"n_clusters"``: effective number of clusters found

    Raises:
        ValueError: If an unsupported method is specified.

    Example:
        >>> import geoai
        >>> result = geoai.cluster_embeddings(embeddings, n_clusters=5)
        >>> labels = result["labels"]
    """
    method = method.lower()

    if method == "kmeans":
        from sklearn.cluster import KMeans

        kwargs.setdefault("n_init", 10)
        model = KMeans(n_clusters=n_clusters, random_state=random_state, **kwargs)
        labels = model.fit_predict(embeddings)
    elif method == "spectral":
        from sklearn.cluster import SpectralClustering

        model = SpectralClustering(
            n_clusters=n_clusters, random_state=random_state, **kwargs
        )
        labels = model.fit_predict(embeddings)
    elif method == "dbscan":
        from sklearn.cluster import DBSCAN

        model = DBSCAN(**kwargs)
        labels = model.fit_predict(embeddings)
        n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
    else:
        raise ValueError(
            f"method must be 'kmeans', 'spectral', or 'dbscan', got '{method}'"
        )

    return {
        "labels": labels,
        "model": model,
        "n_clusters": n_clusters if method == "dbscan" else n_clusters,
    }


def embedding_similarity(
    query: np.ndarray,
    embeddings: np.ndarray,
    metric: str = "cosine",
    top_k: int = 10,
) -> Dict[str, np.ndarray]:
    """Find the most similar embeddings to a query vector.

    Args:
        query: Query embedding of shape ``(D,)`` or ``(1, D)``.
        embeddings: Database of embeddings of shape ``(N, D)``.
        metric: Similarity metric. One of ``"cosine"`` or ``"euclidean"``.
        top_k: Number of most similar results to return.

    Returns:
        Dictionary with keys:

        - ``"indices"``: indices of the top-k most similar embeddings
        - ``"scores"``: similarity scores (higher is more similar for
          cosine, lower for euclidean)

    Example:
        >>> import geoai
        >>> results = geoai.embedding_similarity(
        ...     query=embeddings[0], embeddings=embeddings, top_k=5
        ... )
        >>> print(results["indices"])
    """
    query = np.asarray(query)
    if query.ndim == 1:
        query = query.reshape(1, -1)

    metric = metric.lower()
    if metric == "cosine":
        from sklearn.metrics.pairwise import cosine_similarity

        scores = cosine_similarity(query, embeddings).ravel()
        indices = np.argsort(-scores)[:top_k]
        return {"indices": indices, "scores": scores[indices]}
    elif metric == "euclidean":
        from sklearn.metrics.pairwise import euclidean_distances

        distances = euclidean_distances(query, embeddings).ravel()
        indices = np.argsort(distances)[:top_k]
        return {"indices": indices, "scores": distances[indices]}
    else:
        raise ValueError(f"metric must be 'cosine' or 'euclidean', got '{metric}'")


def train_embedding_classifier(
    train_embeddings: np.ndarray,
    train_labels: np.ndarray,
    val_embeddings: Optional[np.ndarray] = None,
    val_labels: Optional[np.ndarray] = None,
    method: str = "knn",
    label_names: Optional[List[str]] = None,
    verbose: bool = True,
    **kwargs: Any,
) -> Dict[str, Any]:
    """Train a lightweight classifier on pre-computed embeddings.

    This function trains a simple classifier (k-NN, Random Forest, or
    Logistic Regression) on embedding vectors, providing a quick baseline
    without requiring GPU fine-tuning.

    Args:
        train_embeddings: Training embeddings of shape ``(N_train, D)``.
        train_labels: Training labels of shape ``(N_train,)``.
        val_embeddings: Optional validation embeddings of shape ``(N_val, D)``.
        val_labels: Optional validation labels of shape ``(N_val,)``.
        method: Classifier type. One of ``"knn"``, ``"random_forest"``,
            or ``"logistic_regression"``.
        label_names: Optional list of human-readable class names.
        verbose: If True, print classification report for validation set.
        **kwargs: Additional keyword arguments passed to the classifier
            (e.g., ``n_neighbors`` for k-NN).

    Returns:
        Dictionary with keys:

        - ``"model"``: the fitted classifier
        - ``"train_accuracy"``: training accuracy
        - ``"val_accuracy"``: validation accuracy (if val data provided)
        - ``"val_predictions"``: predictions on validation set
        - ``"classification_report"``: string report (if val data provided)

    Example:
        >>> import geoai
        >>> result = geoai.train_embedding_classifier(
        ...     train_embeddings, train_labels,
        ...     val_embeddings, val_labels,
        ...     method="knn", n_neighbors=5,
        ... )
        >>> print(f"Validation accuracy: {result['val_accuracy']:.2%}")
    """
    method = method.lower()

    if method == "knn":
        from sklearn.neighbors import KNeighborsClassifier

        n_neighbors = kwargs.pop("n_neighbors", 5)
        model = KNeighborsClassifier(n_neighbors=n_neighbors, **kwargs)
    elif method == "random_forest":
        from sklearn.ensemble import RandomForestClassifier

        kwargs.setdefault("n_estimators", 100)
        kwargs.setdefault("random_state", 42)
        model = RandomForestClassifier(**kwargs)
    elif method == "logistic_regression":
        from sklearn.linear_model import LogisticRegression

        kwargs.setdefault("max_iter", 1000)
        kwargs.setdefault("random_state", 42)
        model = LogisticRegression(**kwargs)
    else:
        raise ValueError(
            f"method must be 'knn', 'random_forest', or "
            f"'logistic_regression', got '{method}'"
        )

    model.fit(train_embeddings, train_labels)

    result: Dict[str, Any] = {
        "model": model,
        "train_accuracy": model.score(train_embeddings, train_labels),
    }

    if val_embeddings is not None and val_labels is not None:
        val_preds = model.predict(val_embeddings)
        result["val_predictions"] = val_preds
        result["val_accuracy"] = model.score(val_embeddings, val_labels)

        from sklearn.metrics import classification_report

        report = classification_report(
            val_labels,
            val_preds,
            target_names=label_names,
            digits=3,
            zero_division=0,
        )
        result["classification_report"] = report

        if verbose:
            logger.info("\n%s", report)

    return result


def compare_embeddings(
    embeddings_a: np.ndarray,
    embeddings_b: np.ndarray,
    metric: str = "cosine",
) -> np.ndarray:
    """Compute pairwise similarity between two sets of embeddings.

    Useful for change detection between embeddings from different time
    periods or different sensors.

    Args:
        embeddings_a: First set of embeddings of shape ``(N, D)``.
        embeddings_b: Second set of embeddings of shape ``(N, D)``.
            Must have the same number of samples as ``embeddings_a``.
        metric: Similarity metric. One of ``"cosine"``, ``"dot"``, or
            ``"euclidean"``.

    Returns:
        Array of shape ``(N,)`` with element-wise similarity scores.

    Example:
        >>> import geoai
        >>> similarity = geoai.compare_embeddings(emb_2020, emb_2024)
    """
    if embeddings_a.shape != embeddings_b.shape:
        raise ValueError(
            f"Shape mismatch: {embeddings_a.shape} vs {embeddings_b.shape}"
        )

    metric = metric.lower()
    if metric == "cosine":
        # Cosine similarity per row
        dot = np.sum(embeddings_a * embeddings_b, axis=1)
        norm_a = np.linalg.norm(embeddings_a, axis=1)
        norm_b = np.linalg.norm(embeddings_b, axis=1)
        return dot / (norm_a * norm_b + 1e-8)
    elif metric == "dot":
        return np.sum(embeddings_a * embeddings_b, axis=1)
    elif metric == "euclidean":
        return np.linalg.norm(embeddings_a - embeddings_b, axis=1)
    else:
        raise ValueError(
            f"metric must be 'cosine', 'dot', or 'euclidean', got '{metric}'"
        )


def embedding_to_geotiff(
    embeddings: np.ndarray,
    bounds: Tuple[float, float, float, float],
    output_path: str,
    crs: str = "EPSG:4326",
) -> str:
    """Save embedding vectors as a multi-band GeoTIFF.

    Each embedding dimension becomes a separate band in the output raster.

    Args:
        embeddings: Array of shape ``(H, W, D)`` or ``(D, H, W)``.
        bounds: Geographic bounds as ``(west, south, east, north)``.
        output_path: Path to save the GeoTIFF file.
        crs: Coordinate reference system string.

    Returns:
        The output file path.

    Example:
        >>> import geoai
        >>> geoai.embedding_to_geotiff(
        ...     embeddings, bounds=(-122, 37, -121, 38),
        ...     output_path="embeddings.tif"
        ... )
    """
    import rasterio
    from rasterio.transform import from_bounds

    if embeddings.ndim != 3:
        raise ValueError(f"Expected 3D array, got shape {embeddings.shape}")

    # Ensure (D, H, W) format
    if embeddings.shape[0] > embeddings.shape[2]:
        # Likely (H, W, D)
        embeddings = np.transpose(embeddings, (2, 0, 1))

    bands, height, width = embeddings.shape
    west, south, east, north = bounds

    transform = from_bounds(west, south, east, north, width, height)

    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)

    with rasterio.open(
        output_path,
        "w",
        driver="GTiff",
        height=height,
        width=width,
        count=bands,
        dtype=embeddings.dtype,
        crs=crs,
        transform=transform,
    ) as dst:
        dst.write(embeddings)

    logger.info(f"Saved {bands}-band GeoTIFF to {output_path}")
    return output_path


# ---------------------------------------------------------------------------
# Google Satellite Embedding download
# ---------------------------------------------------------------------------

_AEF_BASE_URL = "https://data.source.coop/tge-labs/aef/v1/annual"
_AEF_INDEX_URL = f"{_AEF_BASE_URL}/aef_index.parquet"

# Years present in aef_index.parquet. This guard only catches typos early; the
# index itself is the source of truth, and a year with no tiles is reported per
# year further down. Verify with:
#   SELECT DISTINCT year FROM read_parquet('<_AEF_INDEX_URL>') ORDER BY year
_AEF_AVAILABLE_YEARS = list(range(2017, 2026))
_AEF_LATEST_YEAR = max(_AEF_AVAILABLE_YEARS)


def _merge_tiles(
    tile_arrays: List[Dict[str, Any]],
) -> Tuple[np.ndarray, Tuple[float, float, float, float]]:
    """Merge multiple tile arrays into a single mosaic.

    Takes a list of tile dictionaries (each with 'data', 'bounds', 'crs' keys)
    and merges them into a single contiguous array using rasterio's merge.

    For a single tile, returns the data directly without any merging overhead.

    Args:
        tile_arrays: List of dicts with keys:
            - 'data': numpy array of shape (bands, height, width)
            - 'bounds': tuple (west, south, east, north) in CRS units
            - 'crs': rasterio CRS object

    Returns:
        Tuple of (mosaic_data, mosaic_bounds) where mosaic_data has shape
        (bands, height, width) and mosaic_bounds is (west, south, east, north).
    """
    from rasterio.transform import array_bounds, from_bounds as transform_from_bounds

    if len(tile_arrays) == 1:
        return tile_arrays[0]["data"], tile_arrays[0]["bounds"]

    from rasterio.io import MemoryFile
    from rasterio.merge import merge as rasterio_merge

    merge_crs = tile_arrays[0]["crs"]
    crs_set = {str(ta["crs"]) for ta in tile_arrays}
    if len(crs_set) > 1:
        raise ValueError(
            f"All tiles must share the same CRS, got {len(crs_set)} distinct CRS values: {crs_set}"
        )

    mem_datasets = []
    mem_files = []
    try:
        for ta in tile_arrays:
            t_data = ta["data"]
            t_west, t_south, t_east, t_north = ta["bounds"]
            t_transform = transform_from_bounds(
                t_west,
                t_south,
                t_east,
                t_north,
                t_data.shape[2],
                t_data.shape[1],
            )
            memfile = MemoryFile()
            mem_files.append(memfile)
            ds = memfile.open(
                driver="GTiff",
                height=t_data.shape[1],
                width=t_data.shape[2],
                count=t_data.shape[0],
                dtype=t_data.dtype,
                crs=merge_crs,
                transform=t_transform,
            )
            ds.write(t_data)
            mem_datasets.append(ds)

        mosaic, mosaic_transform = rasterio_merge(mem_datasets)
        mosaic_bounds = array_bounds(mosaic.shape[1], mosaic.shape[2], mosaic_transform)
    finally:
        for ds in mem_datasets:
            ds.close()
        for mf in mem_files:
            mf.close()

    return mosaic, mosaic_bounds


def _dequantize(values: np.ndarray) -> np.ndarray:
    """De-quantize int8 embedding values to float64.

    Applies the mapping: ``sign(x) * (x / 127.5)^2`` which maps the
    signed 8-bit range [-127, 127] to approximately [-1, 1].

    Args:
        values: Array of raw int8 pixel values. NoData is -128.

    Returns:
        De-quantized float64 array with NoData pixels set to NaN.
    """
    arr = values.astype(np.float64)
    nodata_mask = values == -128
    result = np.sign(arr) * (arr / 127.5) ** 2
    result[nodata_mask] = np.nan
    return result


def download_google_satellite_embedding(
    bbox: Tuple[float, float, float, float],
    output_dir: str = ".",
    years: Optional[Union[int, List[int]]] = None,
    bands: Optional[List[str]] = None,
    resolution: Optional[float] = None,
    crs: str = "EPSG:4326",
    dequantize: bool = True,
    overwrite: bool = False,
) -> List[str]:
    """Download Google/AlphaEarth satellite embeddings for a region.

    Downloads pre-computed 64-D satellite embedding vectors at 10 m
    resolution from `Source Cooperative
    <https://source.coop/tge-labs/aef>`_. The embeddings are annual
    composites available from 2017 to 2025 and cover the entire globe.

    The function uses the spatial index to identify which Cloud-Optimized
    GeoTIFF tiles intersect the bounding box, performs windowed reads
    over HTTPS (no full tile download required), reprojects to the
    requested CRS, and merges the results into a single GeoTIFF per year.

    Args:
        bbox: Bounding box as ``(min_lon, min_lat, max_lon, max_lat)``
            in WGS84 (EPSG:4326) coordinates.
        output_dir: Directory to save downloaded GeoTIFF files.
            Created if it does not exist.
        years: Year or list of years to download. Available years are
            2017-2025. If ``None``, downloads only the latest year (2025).
        bands: List of band names to download (e.g., ``["A00", "A01"]``).
            If ``None``, all 64 bands (A00-A63) are downloaded.
        resolution: Output pixel resolution in CRS units. Defaults to
            10.0 (meters for UTM, degrees for EPSG:4326 — see ``crs``).
        crs: Output coordinate reference system. Defaults to
            ``"EPSG:4326"``. Set to ``None`` to keep the native UTM CRS.
        dequantize: If ``True`` (default), apply de-quantization to
            convert int8 values to float64 in the range [-1, 1]. If
            ``False``, keep raw int8 values.
        overwrite: If ``True``, overwrite existing output files.

    Returns:
        List of output file paths (one per year).

    Raises:
        ImportError: If ``rasterio`` or ``geopandas`` is not installed.
        ValueError: If invalid years or bands are specified.

    Example:
        >>> import geoai
        >>> files = geoai.download_google_satellite_embedding(
        ...     bbox=(-122.5, 37.7, -122.4, 37.8),
        ...     output_dir="aef_data",
        ...     years=[2020, 2024],
        ... )
        >>> print(files)
    """
    import geopandas as gpd
    import rasterio
    from rasterio.transform import from_bounds as transform_from_bounds
    from rasterio.warp import Resampling, calculate_default_transform, reproject
    from rasterio.windows import Window
    from shapely.geometry import box

    # --- Validate years ---
    if years is None:
        years = [_AEF_LATEST_YEAR]
    elif isinstance(years, int):
        years = [years]
    for y in years:
        if y not in _AEF_AVAILABLE_YEARS:
            raise ValueError(
                f"Year {y} not available. " f"Available years: {_AEF_AVAILABLE_YEARS}"
            )

    # --- Validate bands ---
    all_band_names = [f"A{i:02d}" for i in range(64)]
    if bands is not None:
        for b in bands:
            if b not in all_band_names:
                raise ValueError(f"Unknown band '{b}'. Valid bands: A00-A63")
        band_indices = [all_band_names.index(b) + 1 for b in bands]
    else:
        band_indices = list(range(1, 65))

    os.makedirs(output_dir, exist_ok=True)

    # --- Download spatial index ---
    cache_dir = os.path.join(os.path.expanduser("~"), ".cache", "geoai")
    os.makedirs(cache_dir, exist_ok=True)
    index_path = os.path.join(cache_dir, "aef_index.parquet")

    if not os.path.exists(index_path):
        logger.info("Downloading spatial index (aef_index.parquet, ~68 MB)...")
        import requests

        # Send an explicit User-Agent: data.source.coop rejects urllib's
        # default "Python-urllib/x.y" with HTTP 403.
        with requests.get(
            _AEF_INDEX_URL,
            stream=True,
            timeout=60,
            headers={"User-Agent": "geoai"},
        ) as response:
            response.raise_for_status()
            # Write to a temporary path first so an interrupted download
            # cannot leave a truncated index cached for every later call.
            # The unique suffix keeps concurrent downloads from interleaving
            # chunks into a shared temporary file.
            tmp_path = f"{index_path}.{uuid.uuid4().hex}.part"
            try:
                with open(tmp_path, "wb") as f:
                    for chunk in response.iter_content(chunk_size=1024 * 1024):
                        f.write(chunk)
                os.replace(tmp_path, index_path)
            except BaseException:
                if os.path.exists(tmp_path):
                    os.remove(tmp_path)
                raise
        logger.info(f"Spatial index saved to {index_path}")

    # --- Load index and find intersecting tiles ---
    min_lon, min_lat, max_lon, max_lat = bbox
    query_geom = box(min_lon, min_lat, max_lon, max_lat)

    index_gdf = gpd.read_parquet(index_path)
    intersecting = index_gdf[index_gdf.intersects(query_geom)]

    output_files = []

    for year in years:
        output_path = os.path.join(output_dir, f"aef_{year}.tif")
        if not overwrite and os.path.exists(output_path):
            logger.info(f"Skipping existing file: {output_path}")
            output_files.append(output_path)
            continue

        year_tiles = intersecting[intersecting["year"] == year]
        if year_tiles.empty:
            logger.warning(f"No tiles found for year {year} in the given bbox.")
            continue

        logger.info(f"Year {year}: {len(year_tiles)} intersecting tile(s)")

        # --- Read each tile via windowed COG access ---
        # The COGs have "bottom-up" orientation (positive y-resolution)
        # which requires manual window computation and vertical flipping.
        tile_arrays = []
        tile_crs = None

        for _, tile_row in year_tiles.iterrows():
            s3_path = tile_row["path"]
            https_url = s3_path.replace(
                "s3://us-west-2.opendata.source.coop",
                "https://data.source.coop",
            )
            vsi_url = f"/vsicurl/{https_url}"
            tile_crs_str = tile_row["crs"]

            try:
                with rasterio.open(vsi_url) as src:
                    tile_crs = src.crs
                    origin_x = src.transform.c
                    origin_y = src.transform.f
                    res_x = src.transform.a
                    res_y = src.transform.e

                    # Transform target bbox to tile CRS
                    from pyproj import Transformer

                    t = Transformer.from_crs("EPSG:4326", tile_crs_str, always_xy=True)
                    utm_x1, utm_y1 = t.transform(min_lon, min_lat)
                    utm_x2, utm_y2 = t.transform(max_lon, max_lat)
                    utm_west = min(utm_x1, utm_x2)
                    utm_south = min(utm_y1, utm_y2)
                    utm_east = max(utm_x1, utm_x2)
                    utm_north = max(utm_y1, utm_y2)

                    # Clip to tile extent
                    tile_west = origin_x
                    tile_south = origin_y
                    tile_east = origin_x + src.width * res_x
                    tile_north = origin_y + src.height * res_y

                    read_west = max(utm_west, tile_west)
                    read_south = max(utm_south, tile_south)
                    read_east = min(utm_east, tile_east)
                    read_north = min(utm_north, tile_north)

                    if read_west >= read_east or read_south >= read_north:
                        continue

                    # Compute pixel window for bottom-up TIFF
                    col_off = int((read_west - origin_x) / res_x)
                    row_off = int((read_south - origin_y) / res_y)
                    n_cols = int((read_east - read_west) / res_x) + 1
                    n_rows = int((read_north - read_south) / res_y) + 1

                    col_off = max(0, min(col_off, src.width - 1))
                    row_off = max(0, min(row_off, src.height - 1))
                    n_cols = min(n_cols, src.width - col_off)
                    n_rows = min(n_rows, src.height - row_off)

                    window = Window(col_off, row_off, n_cols, n_rows)

                    # Read bands with progress bar
                    try:
                        from .progress import tqdm

                        band_arrays = []
                        desc = f"Year {year}"
                        for bi in tqdm(band_indices, desc=desc, unit="band"):
                            band_arrays.append(src.read(bi, window=window))
                        data = np.stack(band_arrays)
                    except ImportError:
                        data = src.read(indexes=band_indices, window=window)

                    # Flip vertically (bottom-up -> top-down)
                    data = np.flip(data, axis=1)

                    # Compute actual UTM bounds of the read window
                    actual_west = origin_x + col_off * res_x
                    actual_south = origin_y + row_off * res_y
                    actual_east = actual_west + n_cols * res_x
                    actual_north = actual_south + n_rows * res_y

                    tile_arrays.append(
                        {
                            "data": data,
                            "bounds": (
                                actual_west,
                                actual_south,
                                actual_east,
                                actual_north,
                            ),
                            "crs": tile_crs,
                        }
                    )
                    logger.info(
                        f"  Read tile: {data.shape[1]}x{data.shape[2]} " f"pixels"
                    )

            except Exception as e:
                logger.warning(f"Could not read tile: {e}")

        if not tile_arrays:
            logger.warning(f"No data for year {year}.")
            continue

        # --- Combine tiles into output ---
        merge_crs = tile_arrays[0]["crs"]
        mosaic, mosaic_bounds = _merge_tiles(tile_arrays)
        if len(tile_arrays) > 1:
            logger.info(
                f"  Merged {len(tile_arrays)} tiles into "
                f"{mosaic.shape[1]}x{mosaic.shape[2]} mosaic"
            )

        # De-quantize int8 -> float64
        if dequantize:
            mosaic = _dequantize(mosaic)
            out_dtype = "float64"
        else:
            out_dtype = mosaic.dtype.name

        out_bands = mosaic.shape[0]
        m_west, m_south, m_east, m_north = mosaic_bounds

        # Build a standard top-down transform
        mosaic_transform = transform_from_bounds(
            m_west,
            m_south,
            m_east,
            m_north,
            mosaic.shape[2],
            mosaic.shape[1],
        )

        # --- Reproject to target CRS if needed ---
        if crs is not None and str(merge_crs) != crs:
            transform_kwargs: Dict[str, Any] = {}
            if resolution is not None:
                transform_kwargs["resolution"] = resolution
            dst_transform, dst_width, dst_height = calculate_default_transform(
                merge_crs,
                crs,
                mosaic.shape[2],
                mosaic.shape[1],
                *mosaic_bounds,
                **transform_kwargs,
            )

            fill_value = np.nan if dequantize else -128
            dst_mosaic = np.full(
                (out_bands, dst_height, dst_width), fill_value, dtype=out_dtype
            )

            reproject(
                source=mosaic,
                destination=dst_mosaic,
                src_transform=mosaic_transform,
                src_crs=merge_crs,
                src_nodata=fill_value,
                dst_transform=dst_transform,
                dst_crs=crs,
                dst_nodata=fill_value,
                resampling=Resampling.nearest,
            )
            mosaic = dst_mosaic
            mosaic_transform = dst_transform
            out_crs = crs
        else:
            out_crs = merge_crs

        # --- Write output GeoTIFF ---
        out_profile = {
            "driver": "GTiff",
            "dtype": out_dtype,
            "width": mosaic.shape[2],
            "height": mosaic.shape[1],
            "count": out_bands,
            "crs": out_crs,
            "transform": mosaic_transform,
            "compress": "lzw",
            "tiled": True,
        }
        if dequantize:
            out_profile["nodata"] = np.nan
        else:
            out_profile["nodata"] = -128

        # Publish only after GDAL has finished writing and closed the dataset.
        tmp_path = f"{output_path}.{uuid.uuid4().hex}.part"
        try:
            with rasterio.open(tmp_path, "w", **out_profile) as dst:
                dst.write(mosaic)
                out_band_names = [all_band_names[i - 1] for i in band_indices]
                for i, name in enumerate(out_band_names, start=1):
                    dst.set_band_description(i, name)
            os.replace(tmp_path, output_path)
        except BaseException:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)
            raise

        logger.info(f"Saved {output_path} ({mosaic.shape})")
        output_files.append(output_path)

    return output_files


# ===========================================================================
# Spatial-Embedding Search (GeoEmbeddingIndex)
# ===========================================================================


class GeoEmbeddingIndex:
    """Spatial and semantic vector index for geospatial embeddings.

    Combines geospatial geometry filtering (bounding box, polygon intersection,
    CRS alignment) and attribute filtering with vector similarity search
    (cosine, L2, dot product) backed by NumPy, optional FAISS, or optional
    DuckDB, with GeoParquet persistence.

    Args:
        embeddings: Optional initial embedding matrix of shape ``(N, D)``.
        geometries: Optional sequence of Shapely geometries matching ``embeddings``.
        ids: Optional sequence of unique item identifiers.
        metadata: Optional metadata as a DataFrame, list of dicts, or dict of sequences.
        crs: Coordinate reference system for geometries. Defaults to ``"EPSG:4326"``.
        normalize: If True (default), L2-normalize stored embedding vectors.
        backend: Vector search backend. One of ``"auto"``, ``"numpy"``,
            ``"faiss"``, or ``"duckdb"``. Falls back gracefully to ``"numpy"``
            when an optional backend is not installed.
    """

    _VALID_BACKENDS = frozenset({"auto", "numpy", "faiss", "duckdb"})
    _VALID_METRICS = frozenset({"cosine", "l2", "euclidean", "dot", "ip"})

    def __init__(
        self,
        embeddings: Optional[Any] = None,
        geometries: Optional[Sequence[Any]] = None,
        ids: Optional[Sequence[Any]] = None,
        metadata: Optional[
            Union[pd.DataFrame, List[Dict[str, Any]], Dict[str, Sequence[Any]]]
        ] = None,
        crs: Any = "EPSG:4326",
        normalize: bool = True,
        backend: str = "auto",
    ) -> None:
        backend_key = backend.lower()
        if backend_key not in self._VALID_BACKENDS:
            valid = ", ".join(sorted(self._VALID_BACKENDS))
            raise ValueError(f"Unknown backend '{backend}'. Valid options: {valid}")

        self.requested_backend = backend_key
        self.backend = self._resolve_backend(backend_key)
        self.normalize = bool(normalize)
        self.crs = crs
        self._dim: Optional[int] = None
        self._embeddings: np.ndarray = np.empty((0, 0), dtype=np.float32)
        self._gdf: Optional[Any] = None
        self._faiss_cache: Dict[str, Any] = {}

        if embeddings is not None:
            if geometries is None:
                raise ValueError(
                    "geometries must be provided when initializing with embeddings."
                )
            self.add(
                embeddings=embeddings,
                geometries=geometries,
                ids=ids,
                metadata=metadata,
                crs=crs,
            )

    @staticmethod
    def _resolve_backend(backend: str) -> str:
        """Resolve requested backend with graceful fallback to NumPy."""
        if backend == "numpy":
            return "numpy"
        if backend == "auto":
            try:
                import faiss  # noqa: F401

                return "faiss"
            except ImportError:
                return "numpy"
        if backend == "faiss":
            try:
                import faiss  # noqa: F401

                return "faiss"
            except ImportError:
                logger.warning(
                    "FAISS is not installed; falling back to 'numpy' backend for "
                    "GeoEmbeddingIndex."
                )
                return "numpy"
        if backend == "duckdb":
            try:
                import duckdb  # noqa: F401

                return "duckdb"
            except ImportError:
                logger.warning(
                    "DuckDB is not installed; falling back to 'numpy' backend for "
                    "GeoEmbeddingIndex."
                )
                return "numpy"
        return "numpy"

    @staticmethod
    def _l2_normalize(vectors: np.ndarray) -> np.ndarray:
        """L2-normalize rows of a 2D array while leaving zero vectors unchanged."""
        arr64 = np.asarray(vectors, dtype=np.float64)
        norms = np.linalg.norm(arr64, axis=-1, keepdims=True)
        out = np.zeros_like(arr64, dtype=np.float64)
        nonzero = (norms > 0.0) & np.isfinite(norms)
        np.divide(arr64, norms, out=out, where=nonzero)
        return out.astype(np.float32)

    @staticmethod
    def _to_embedding_matrix(embeddings: Any) -> np.ndarray:
        """Convert embeddings input into a contiguous 2D float32 array."""
        if isinstance(embeddings, torch.Tensor):
            arr = embeddings.detach().cpu().numpy()
        else:
            arr = np.asarray(embeddings)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        if arr.ndim != 2:
            raise ValueError(
                f"Expected 2D embeddings array of shape (N, D), got shape {arr.shape}"
            )
        return np.ascontiguousarray(arr, dtype=np.float32)

    @property
    def dim(self) -> Optional[int]:
        """Embedding vector dimensionality, or None if the index is empty."""
        return self._dim

    def __len__(self) -> int:
        return 0 if self._gdf is None else len(self._gdf)

    def __repr__(self) -> str:
        return (
            f"GeoEmbeddingIndex(count={len(self)}, dim={self._dim}, "
            f"crs={self.crs!r}, backend={self.backend!r})"
        )

    def add(
        self,
        embeddings: Any,
        geometries: Sequence[Any],
        ids: Optional[Sequence[Any]] = None,
        metadata: Optional[
            Union[pd.DataFrame, List[Dict[str, Any]], Dict[str, Sequence[Any]]]
        ] = None,
        crs: Any = None,
    ) -> "GeoEmbeddingIndex":
        """Add embeddings, geometries, and optional metadata to the index.

        Args:
            embeddings: Array or tensor of shape ``(N, D)``.
            geometries: Sequence of ``N`` Shapely geometries.
            ids: Optional sequence of ``N`` unique item identifiers.
            metadata: Optional metadata table (DataFrame, list of dicts, or dict).
            crs: Optional CRS of ``geometries``. Defaults to ``None`` (inherits
                the index CRS). When provided and different from the index CRS,
                geometries are reprojected automatically to the index CRS.

        Returns:
            ``self`` for method chaining.
        """
        import geopandas as gpd

        emb = self._to_embedding_matrix(embeddings)
        n_items, dim = emb.shape
        if n_items == 0:
            return self

        geom_list = list(geometries)
        if len(geom_list) != n_items:
            raise ValueError(
                f"Number of geometries ({len(geom_list)}) must match number of "
                f"embeddings ({n_items})."
            )

        if self._dim is not None and dim != self._dim:
            raise ValueError(
                f"Embedding dimension mismatch: index expects {self._dim}, got {dim}."
            )

        if self.normalize:
            emb = self._l2_normalize(emb)
        else:
            emb = np.array(emb, dtype=np.float32, copy=True, order="C")

        existing_ids = set(self._gdf["id"].tolist()) if self._gdf is not None else set()
        if ids is None:
            id_list: List[Any] = []
            counter = len(self)
            while len(id_list) < n_items:
                candidate = f"item_{counter}"
                counter += 1
                if candidate not in existing_ids:
                    id_list.append(candidate)
                    existing_ids.add(candidate)
        else:
            id_list = list(ids)
            if len(id_list) != n_items:
                raise ValueError(
                    f"Number of ids ({len(id_list)}) must match number of "
                    f"embeddings ({n_items})."
                )
            seen_batch: set = set()
            duplicates: List[Any] = []
            for item_id in id_list:
                if item_id in existing_ids or item_id in seen_batch:
                    duplicates.append(item_id)
                seen_batch.add(item_id)
            if duplicates:
                raise ValueError(
                    f"Duplicate item IDs are not allowed: {duplicates[:5]}"
                )

        if metadata is None:
            meta_df = pd.DataFrame(index=range(n_items))
        elif isinstance(metadata, pd.DataFrame):
            meta_df = metadata.reset_index(drop=True).copy()
        else:
            meta_df = pd.DataFrame(metadata).reset_index(drop=True)

        if len(meta_df) != n_items:
            raise ValueError(
                f"Metadata row count ({len(meta_df)}) must match number of "
                f"embeddings ({n_items})."
            )

        for reserved in ("geometry", "id"):
            if reserved in meta_df.columns:
                meta_df = meta_df.drop(columns=[reserved])

        for output_col in ("score", "distance"):
            if output_col in meta_df.columns:
                logger.warning(
                    "Metadata column '%s' will be overwritten by search() output values.",
                    output_col,
                )

        incoming_crs = crs if crs is not None else self.crs
        geom_series = gpd.GeoSeries(geom_list, crs=incoming_crs)

        if self._gdf is None:
            target_crs = self.crs
            if target_crs is None and incoming_crs is not None:
                target_crs = incoming_crs
            elif (
                target_crs is not None
                and incoming_crs is not None
                and geom_series.crs != gpd.GeoSeries([], crs=target_crs).crs
            ):
                geom_series = geom_series.to_crs(target_crs)
        else:
            target_crs = self.crs
            if target_crs is None and incoming_crs is not None:
                raise ValueError(
                    "Cannot append geometries with a CRS to an existing unreferenced "
                    "index (crs=None). Assign a CRS to the index before appending "
                    "referenced geometries, or pass crs=None."
                )
            if (
                target_crs is not None
                and incoming_crs is not None
                and geom_series.crs != self._gdf.crs
            ):
                geom_series = geom_series.to_crs(target_crs)

        meta_df.insert(0, "id", id_list)
        new_gdf = gpd.GeoDataFrame(meta_df, geometry=geom_series.values, crs=target_crs)

        if self._gdf is None:
            merged_gdf = new_gdf.reset_index(drop=True)
            merged_emb = np.ascontiguousarray(emb, dtype=np.float32)
            self._gdf = merged_gdf
            self.crs = merged_gdf.crs
            self._embeddings = merged_emb
            self._dim = dim
        else:
            merged_gdf = gpd.GeoDataFrame(
                pd.concat([self._gdf, new_gdf], ignore_index=True),
                geometry="geometry",
                crs=target_crs,
            )
            merged_emb = np.ascontiguousarray(
                np.vstack([self._embeddings, emb]), dtype=np.float32
            )
            self._gdf = merged_gdf
            self.crs = merged_gdf.crs
            self._embeddings = merged_emb

        self._faiss_cache.clear()
        return self

    def _filter_candidates(
        self,
        bbox: Optional[Tuple[float, float, float, float]] = None,
        geometry: Optional[Any] = None,
        filter_expr: Optional[
            Union[str, Dict[str, Any], Callable[[pd.DataFrame], Any]]
        ] = None,
        crs: Any = None,
    ) -> np.ndarray:
        """Return integer row positions matching spatial and metadata filters."""
        import geopandas as gpd
        from shapely.geometry import box

        if self._gdf is None or len(self._gdf) == 0:
            return np.array([], dtype=np.int64)

        mask = np.ones(len(self._gdf), dtype=bool)

        def _align_geom(geom: Any) -> Any:
            if crs is not None and self.crs is not None:
                gs = gpd.GeoSeries([geom], crs=crs)
                if gs.crs != self._gdf.crs:
                    return gs.to_crs(self.crs).iloc[0]
            return geom

        if bbox is not None:
            if len(bbox) != 4:
                raise ValueError(
                    f"bbox must be a 4-tuple (minx, miny, maxx, maxy), got {bbox}"
                )
            bbox_geom = _align_geom(box(*bbox))
            sindex_hits = np.asarray(
                list(self._gdf.sindex.intersection(bbox_geom.bounds)), dtype=np.int64
            )
            bbox_mask = np.zeros(len(self._gdf), dtype=bool)
            if sindex_hits.size > 0:
                exact = (
                    self._gdf.geometry.iloc[sindex_hits]
                    .intersects(bbox_geom)
                    .to_numpy()
                )
                bbox_mask[sindex_hits[exact]] = True
            mask &= bbox_mask

        if geometry is not None:
            if hasattr(geometry, "unary_union"):
                query_geom = geometry.unary_union
            elif hasattr(geometry, "union_all"):
                query_geom = geometry.union_all()
            else:
                query_geom = geometry
            query_geom = _align_geom(query_geom)
            sindex_hits = np.asarray(
                list(self._gdf.sindex.intersection(query_geom.bounds)), dtype=np.int64
            )
            geom_mask = np.zeros(len(self._gdf), dtype=bool)
            if sindex_hits.size > 0:
                exact = (
                    self._gdf.geometry.iloc[sindex_hits]
                    .intersects(query_geom)
                    .to_numpy()
                )
                geom_mask[sindex_hits[exact]] = True
            mask &= geom_mask

        if filter_expr is not None:
            if isinstance(filter_expr, str):
                matched_idx = self._gdf.query(filter_expr).index.to_numpy()
                expr_mask = np.zeros(len(self._gdf), dtype=bool)
                expr_mask[matched_idx] = True
                mask &= expr_mask
            elif isinstance(filter_expr, dict):
                for col, val in filter_expr.items():
                    if col not in self._gdf.columns:
                        raise KeyError(f"Metadata column '{col}' not found in index.")
                    if isinstance(val, (list, tuple, set)):
                        cond = (
                            self._gdf[col]
                            .isin(val)
                            .to_numpy(dtype=bool, na_value=False)
                        )
                    else:
                        cond = (self._gdf[col] == val).to_numpy(
                            dtype=bool, na_value=False
                        )
                    mask &= cond
            elif callable(filter_expr):
                raw_cond = filter_expr(self._gdf.copy())
                if isinstance(raw_cond, pd.Series):
                    if len(raw_cond) != len(self._gdf):
                        raise ValueError(
                            "Callable filter_expr must return a boolean array matching index length."
                        )
                    if raw_cond.index.equals(self._gdf.index):
                        cond = raw_cond.to_numpy(dtype=bool, na_value=False)
                    elif raw_cond.index.is_unique and set(raw_cond.index) == set(
                        self._gdf.index
                    ):
                        cond = raw_cond.reindex(
                            self._gdf.index, fill_value=False
                        ).to_numpy(dtype=bool, na_value=False)
                    else:
                        cond = raw_cond.to_numpy(dtype=bool, na_value=False)
                else:
                    cond = np.asarray(raw_cond, dtype=bool)
                if cond.shape != (len(self._gdf),):
                    raise ValueError(
                        "Callable filter_expr must return a boolean array matching index length."
                    )
                mask &= cond
            else:
                raise TypeError(
                    "filter_expr must be a query string, dict, or callable."
                )

        return np.flatnonzero(mask)

    def _search_numpy(
        self,
        query: np.ndarray,
        candidates: np.ndarray,
        top_k: int,
        metric: str,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Vectorized NumPy nearest-neighbor search over candidate rows."""
        subset = self._embeddings[candidates]
        if metric == "cosine":
            q_unit = self._l2_normalize(query.reshape(1, -1))[0]
            sub_unit = subset if self.normalize else self._l2_normalize(subset)
            scores = sub_unit @ q_unit
            scores = np.clip(scores, -1.0, 1.0).astype(np.float32)
            order = np.argsort(-scores, kind="stable")[:top_k]
            top_scores = scores[order]
            top_distances = (1.0 - top_scores).astype(np.float32)
            return candidates[order], top_scores, top_distances

        if metric in ("dot", "ip"):
            scores = (subset @ query).astype(np.float32)
            order = np.argsort(-scores, kind="stable")[:top_k]
            top_scores = scores[order]
            top_distances = (-top_scores).astype(np.float32)
            return candidates[order], top_scores, top_distances

        # l2 / euclidean
        diff = subset - query.reshape(1, -1)
        distances = np.linalg.norm(diff, axis=1).astype(np.float32)
        order = np.argsort(distances, kind="stable")[:top_k]
        top_distances = distances[order]
        top_scores = (1.0 / (1.0 + top_distances)).astype(np.float32)
        return candidates[order], top_scores, top_distances

    def _search_faiss(
        self,
        query: np.ndarray,
        candidates: np.ndarray,
        top_k: int,
        metric: str,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """FAISS flat-index search over candidate rows."""
        import faiss

        is_full = len(candidates) == len(self)
        q = query.reshape(1, -1).astype(np.float32)
        if metric == "cosine":
            q = self._l2_normalize(q)
            cache_key = "cosine"
            if is_full and cache_key in self._faiss_cache:
                index = self._faiss_cache[cache_key]
            else:
                mat = (
                    self._embeddings[candidates]
                    if self.normalize
                    else self._l2_normalize(self._embeddings[candidates])
                )
                index = faiss.IndexFlatIP(self._dim)
                index.add(np.ascontiguousarray(mat, dtype=np.float32))
                if is_full:
                    self._faiss_cache[cache_key] = index
            raw_scores, rel_idx = index.search(q, top_k)
            valid = rel_idx[0] >= 0
            rel_idx = rel_idx[0][valid]
            top_scores = np.clip(raw_scores[0][valid], -1.0, 1.0).astype(np.float32)
            top_distances = (1.0 - top_scores).astype(np.float32)
            return candidates[rel_idx], top_scores, top_distances

        if metric in ("dot", "ip"):
            cache_key = "dot"
            if is_full and cache_key in self._faiss_cache:
                index = self._faiss_cache[cache_key]
            else:
                mat = np.ascontiguousarray(
                    self._embeddings[candidates], dtype=np.float32
                )
                index = faiss.IndexFlatIP(self._dim)
                index.add(mat)
                if is_full:
                    self._faiss_cache[cache_key] = index
            raw_scores, rel_idx = index.search(q, top_k)
            valid = rel_idx[0] >= 0
            rel_idx = rel_idx[0][valid]
            top_scores = raw_scores[0][valid].astype(np.float32)
            top_distances = (-top_scores).astype(np.float32)
            return candidates[rel_idx], top_scores, top_distances

        cache_key = "l2"
        if is_full and cache_key in self._faiss_cache:
            index = self._faiss_cache[cache_key]
        else:
            mat = np.ascontiguousarray(self._embeddings[candidates], dtype=np.float32)
            index = faiss.IndexFlatL2(self._dim)
            index.add(mat)
            if is_full:
                self._faiss_cache[cache_key] = index
        sq_dists, rel_idx = index.search(q, top_k)
        valid = rel_idx[0] >= 0
        rel_idx = rel_idx[0][valid]
        top_distances = np.sqrt(np.maximum(sq_dists[0][valid], 0.0)).astype(np.float32)
        top_scores = (1.0 / (1.0 + top_distances)).astype(np.float32)
        return candidates[rel_idx], top_scores, top_distances

    def _search_duckdb(
        self,
        query: np.ndarray,
        candidates: np.ndarray,
        top_k: int,
        metric: str,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """DuckDB in-memory list similarity query over candidate rows."""
        import duckdb

        subset = self._embeddings[candidates]
        if metric == "cosine":
            # Use L2-normalized dot product so zero vectors score 0.0 consistently
            # with the NumPy and FAISS backends.
            q_vec = self._l2_normalize(query.reshape(1, -1))[0]
            sub_mat = subset if self.normalize else self._l2_normalize(subset)
        else:
            q_vec = query.astype(np.float32)
            sub_mat = subset

        table_df = pd.DataFrame(
            {
                "row_idx": candidates.astype(np.int64),
                "emb": [row.tolist() for row in sub_mat],
            }
        )
        q_list = q_vec.astype(np.float32).tolist()

        con = duckdb.connect(":memory:")
        try:
            con.register("emb_table", table_df)
            if metric == "cosine":
                sql = (
                    "SELECT row_idx, list_dot_product(emb, ?) AS val "
                    "FROM emb_table ORDER BY val DESC, row_idx ASC LIMIT ?"
                )
                rows = con.execute(sql, [q_list, int(top_k)]).fetchall()
                hit_idx = np.array([r[0] for r in rows], dtype=np.int64)
                top_scores = np.clip(
                    np.array([r[1] for r in rows], dtype=np.float32), -1.0, 1.0
                )
                top_distances = (1.0 - top_scores).astype(np.float32)
                return hit_idx, top_scores, top_distances

            if metric in ("dot", "ip"):
                sql = (
                    "SELECT row_idx, list_dot_product(emb, ?) AS val "
                    "FROM emb_table ORDER BY val DESC, row_idx ASC LIMIT ?"
                )
                rows = con.execute(sql, [q_list, int(top_k)]).fetchall()
                hit_idx = np.array([r[0] for r in rows], dtype=np.int64)
                top_scores = np.array([r[1] for r in rows], dtype=np.float32)
                top_distances = (-top_scores).astype(np.float32)
                return hit_idx, top_scores, top_distances

            sql = (
                "SELECT row_idx, list_distance(emb, ?) AS val "
                "FROM emb_table ORDER BY val ASC, row_idx ASC LIMIT ?"
            )
            rows = con.execute(sql, [q_list, int(top_k)]).fetchall()
            hit_idx = np.array([r[0] for r in rows], dtype=np.int64)
            top_distances = np.array([r[1] for r in rows], dtype=np.float32)
            top_scores = (1.0 / (1.0 + top_distances)).astype(np.float32)
            return hit_idx, top_scores, top_distances
        finally:
            con.close()

    def search(
        self,
        query_embedding: Any,
        top_k: int = 10,
        metric: str = "cosine",
        bbox: Optional[Tuple[float, float, float, float]] = None,
        geometry: Optional[Any] = None,
        filter_expr: Optional[
            Union[str, Dict[str, Any], Callable[[pd.DataFrame], Any]]
        ] = None,
        crs: Any = None,
    ) -> Any:
        """Search for the most similar geospatial embeddings.

        Args:
            query_embedding: 1D query vector of shape ``(D,)`` (or ``(1, D)``).
            top_k: Maximum number of results to return.
            metric: Similarity/distance metric: ``"cosine"``, ``"l2"``
                (or ``"euclidean"``), or ``"dot"`` (or ``"ip"``).
            bbox: Optional bounding box ``(minx, miny, maxx, maxy)`` spatial filter.
            geometry: Optional Shapely geometry spatial intersection filter.
            filter_expr: Optional metadata filter as a pandas query string,
                column-value dict, or callable returning a boolean mask aligned
                to the index rows. Note: string expressions are evaluated with
                ``DataFrame.query`` and must only be used with trusted inputs;
                prefer dict or callable filters for untrusted user inputs.
            crs: Optional CRS of ``bbox`` / ``geometry``. Reprojected to index
                CRS when needed.

        Returns:
            ``geopandas.GeoDataFrame`` sorted by relevance with ``score`` and
            ``distance`` columns (which overwrite any metadata columns sharing
            those names).
        """
        import geopandas as gpd

        metric_key = metric.lower()
        if metric_key not in self._VALID_METRICS:
            valid = ", ".join(sorted(self._VALID_METRICS))
            raise ValueError(f"Unknown metric '{metric}'. Valid options: {valid}")
        if top_k <= 0:
            raise ValueError(f"top_k must be positive, got {top_k}")

        if self._gdf is None or len(self._gdf) == 0:
            return gpd.GeoDataFrame(
                columns=["id", "score", "distance", "geometry"], crs=self.crs
            )

        q = self._to_embedding_matrix(query_embedding)
        if q.shape[0] != 1:
            raise ValueError(
                f"query_embedding must be a single vector, got shape {q.shape}"
            )
        if q.shape[1] != self._dim:
            raise ValueError(
                f"Query embedding dimension ({q.shape[1]}) does not match "
                f"index dimension ({self._dim})."
            )
        q_vec = q[0]

        candidates = self._filter_candidates(
            bbox=bbox, geometry=geometry, filter_expr=filter_expr, crs=crs
        )
        if candidates.size == 0:
            empty_cols = list(self._gdf.columns) + [
                c for c in ("score", "distance") if c not in self._gdf.columns
            ]
            return gpd.GeoDataFrame(
                columns=empty_cols, geometry="geometry", crs=self.crs
            )

        k = min(int(top_k), int(candidates.size))
        if self.backend == "faiss":
            hit_idx, scores, distances = self._search_faiss(
                q_vec, candidates, k, metric_key
            )
        elif self.backend == "duckdb":
            hit_idx, scores, distances = self._search_duckdb(
                q_vec, candidates, k, metric_key
            )
        else:
            hit_idx, scores, distances = self._search_numpy(
                q_vec, candidates, k, metric_key
            )

        result = self._gdf.iloc[hit_idx].copy().reset_index(drop=True)
        result["score"] = scores
        result["distance"] = distances
        return result

    def to_geodataframe(self, embedding_col: str = "embedding") -> Any:
        """Export the full index as a GeoDataFrame containing embeddings and geometries."""
        import geopandas as gpd

        if self._gdf is None or len(self._gdf) == 0:
            if embedding_col in ("id", "geometry"):
                raise ValueError(
                    f"embedding_col '{embedding_col}' conflicts with a reserved index column."
                )
            return gpd.GeoDataFrame(
                columns=["id", embedding_col, "geometry"], crs=self.crs
            )
        if embedding_col in self._gdf.columns:
            raise ValueError(
                f"embedding_col '{embedding_col}' already exists in index columns "
                f"{list(self._gdf.columns)}. Choose a distinct embedding_col name."
            )
        gdf = self._gdf.copy().reset_index(drop=True)
        gdf[embedding_col] = [row.tolist() for row in self._embeddings]
        return gdf

    def export_geoparquet(self, path: str, embedding_col: str = "embedding") -> str:
        """Persist the index to a GeoParquet file.

        Args:
            path: Destination ``.parquet`` file path.
            embedding_col: Column name for embedding vectors.

        Returns:
            Output file path.
        """
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        gdf = self.to_geodataframe(embedding_col=embedding_col)
        gdf.to_parquet(path, index=False)
        logger.info("Saved GeoEmbeddingIndex (%d items) to %s", len(self), path)
        return path

    def save(self, path: str, embedding_col: str = "embedding") -> str:
        """Alias for :meth:`export_geoparquet`."""
        return self.export_geoparquet(path, embedding_col=embedding_col)

    @classmethod
    def from_geodataframe(
        cls,
        gdf: Any,
        embedding_col: str = "embedding",
        id_col: Optional[str] = "id",
        normalize: bool = True,
        backend: str = "auto",
    ) -> "GeoEmbeddingIndex":
        """Build a :class:`GeoEmbeddingIndex` from an existing GeoDataFrame.

        Args:
            gdf: GeoDataFrame with geometry and embedding vector column.
            embedding_col: Column storing 1D embedding vectors (list or ndarray).
            id_col: Optional column storing item identifiers.
            normalize: Whether to L2-normalize stored embeddings.
            backend: Search backend name.

        Returns:
            Populated :class:`GeoEmbeddingIndex`.
        """
        if embedding_col not in gdf.columns:
            raise KeyError(
                f"Embedding column '{embedding_col}' not found in GeoDataFrame."
            )

        index = cls(crs=gdf.crs, normalize=normalize, backend=backend)
        if len(gdf) == 0:
            return index

        embeddings = np.vstack(
            [np.asarray(v, dtype=np.float32) for v in gdf[embedding_col].tolist()]
        )
        ids = gdf[id_col].tolist() if (id_col and id_col in gdf.columns) else None
        geom_col = gdf.geometry.name
        drop_cols = {embedding_col, geom_col}
        if id_col and id_col in gdf.columns:
            drop_cols.add(id_col)
        meta_cols = [c for c in gdf.columns if c not in drop_cols]
        metadata = gdf[meta_cols].reset_index(drop=True) if meta_cols else None

        index.add(
            embeddings=embeddings,
            geometries=gdf.geometry.tolist(),
            ids=ids,
            metadata=metadata,
            crs=gdf.crs,
        )
        return index

    @classmethod
    def load(
        cls,
        path: str,
        embedding_col: str = "embedding",
        id_col: Optional[str] = "id",
        normalize: bool = False,
        backend: str = "auto",
    ) -> "GeoEmbeddingIndex":
        """Load a :class:`GeoEmbeddingIndex` from a GeoParquet file.

        Args:
            path: Path to the GeoParquet file written by :meth:`save`.
            embedding_col: Column containing embedding vectors.
            id_col: Optional column containing item IDs.
            normalize: Whether to re-normalize vectors upon loading (defaults to
                False so saved vectors are preserved verbatim).
            backend: Search backend name.

        Returns:
            Loaded :class:`GeoEmbeddingIndex`.
        """
        import geopandas as gpd

        gdf = gpd.read_parquet(path)
        return cls.from_geodataframe(
            gdf,
            embedding_col=embedding_col,
            id_col=id_col,
            normalize=normalize,
            backend=backend,
        )

    @staticmethod
    def _cells_to_geometries(
        rows: np.ndarray,
        cols: np.ndarray,
        r_ends: np.ndarray,
        c_ends: np.ndarray,
        transform: Any,
    ) -> np.ndarray:
        """Build vectorized Shapely polygons for raster cells from all four corners."""
        import shapely

        a = float(transform.a)
        b = float(transform.b)
        c = float(transform.c)
        d = float(transform.d)
        e = float(transform.e)
        f = float(transform.f)

        r0 = rows.astype(np.float64)
        c0 = cols.astype(np.float64)
        r1 = r_ends.astype(np.float64)
        c1 = c_ends.astype(np.float64)

        if b == 0.0 and d == 0.0:
            x0 = a * c0 + c
            x1 = a * c1 + c
            y0 = e * r0 + f
            y1 = e * r1 + f
            return shapely.box(
                np.minimum(x0, x1),
                np.minimum(y0, y1),
                np.maximum(x0, x1),
                np.maximum(y0, y1),
            )

        xs = np.stack(
            [
                a * c0 + b * r0 + c,
                a * c1 + b * r0 + c,
                a * c1 + b * r1 + c,
                a * c0 + b * r1 + c,
                a * c0 + b * r0 + c,
            ],
            axis=1,
        )
        ys = np.stack(
            [
                d * c0 + e * r0 + f,
                d * c1 + e * r0 + f,
                d * c1 + e * r1 + f,
                d * c0 + e * r1 + f,
                d * c0 + e * r0 + f,
            ],
            axis=1,
        )
        coords = np.stack([xs, ys], axis=2)
        return shapely.polygons(coords)

    @classmethod
    def from_raster(
        cls,
        embedding_raster_path: str,
        grid_size: Optional[int] = None,
        stride: Optional[int] = None,
        nodata: Optional[float] = None,
        normalize: bool = True,
        backend: str = "auto",
    ) -> "GeoEmbeddingIndex":
        """Index cells or tiles from a multi-band embedding GeoTIFF raster.

        Args:
            embedding_raster_path: Path to a ``(D, H, W)`` embedding GeoTIFF.
            grid_size: Optional cell window size in pixels (e.g. ``16``). When
                ``None``, each valid pixel is indexed individually.
            stride: Step size in pixels between windows when ``grid_size`` is
                set. Defaults to ``grid_size`` (non-overlapping tiles). Cannot
                be specified when ``grid_size`` is ``None``.
            nodata: Optional nodata sentinel value override. When ``None``,
                per-band GeoTIFF validity masks and the raster's nodata
                metadata are honored.
            normalize: Whether to L2-normalize stored embedding vectors.
            backend: Search backend name.

        Returns:
            Populated :class:`GeoEmbeddingIndex` in the raster's CRS.
        """
        import rasterio

        if grid_size is not None and grid_size <= 0:
            raise ValueError(f"grid_size must be positive, got {grid_size}")
        if stride is not None and stride <= 0:
            raise ValueError(f"stride must be positive, got {stride}")
        if grid_size is None and stride is not None:
            raise ValueError("stride can only be specified when grid_size is set.")

        with rasterio.open(embedding_raster_path) as src:
            data = src.read().astype(np.float32)  # (D, H, W)
            crs = src.crs
            transform = src.transform
            band_masks = src.read_masks() if nodata is None else None
            eff_nodata = nodata if nodata is not None else src.nodata

        _, height, width = data.shape
        valid = np.all(np.isfinite(data), axis=0)
        if band_masks is not None:
            valid &= np.all(band_masks > 0, axis=0)
        if eff_nodata is not None and not np.isnan(eff_nodata):
            valid &= ~np.any(data == eff_nodata, axis=0)

        source_name = os.path.basename(embedding_raster_path)
        index = cls(crs=crs, normalize=normalize, backend=backend)

        if grid_size is None:
            valid_rows, valid_cols = np.nonzero(valid)
            n_valid = int(valid_rows.size)
            if n_valid == 0:
                return index
            if n_valid > 500_000:
                logger.warning(
                    "Indexing %d individual pixels from '%s' with grid_size=None. "
                    "Consider setting grid_size (for example grid_size=16) to reduce "
                    "memory usage.",
                    n_valid,
                    source_name,
                )
            embeddings_arr = np.ascontiguousarray(
                data[:, valid_rows, valid_cols].T, dtype=np.float32
            )
            geoms = cls._cells_to_geometries(
                valid_rows, valid_cols, valid_rows + 1, valid_cols + 1, transform
            )
            ids = [f"r{int(r)}_c{int(c)}" for r, c in zip(valid_rows, valid_cols)]
            meta_df = pd.DataFrame(
                {
                    "row": valid_rows.astype(np.int64),
                    "col": valid_cols.astype(np.int64),
                    "valid_fraction": np.ones(n_valid, dtype=np.float64),
                    "source": source_name,
                }
            )
            index.add(
                embeddings=embeddings_arr,
                geometries=geoms,
                ids=ids,
                metadata=meta_df,
                crs=crs,
            )
            return index

        cell_h = int(grid_size)
        cell_w = int(grid_size)
        step = cell_h if stride is None else int(stride)

        vectors: List[np.ndarray] = []
        cell_rows: List[int] = []
        cell_cols: List[int] = []
        cell_r_ends: List[int] = []
        cell_c_ends: List[int] = []
        valid_fracs: List[float] = []
        ids_grid: List[str] = []

        for row in range(0, height, step):
            r_end = min(row + cell_h, height)
            for col in range(0, width, step):
                c_end = min(col + cell_w, width)
                sub_valid = valid[row:r_end, col:c_end]
                valid_count = int(np.sum(sub_valid))
                if valid_count == 0:
                    continue
                sub_data = data[:, row:r_end, col:c_end]
                vec = sub_data[:, sub_valid].mean(axis=1)
                vectors.append(vec)
                cell_rows.append(row)
                cell_cols.append(col)
                cell_r_ends.append(r_end)
                cell_c_ends.append(c_end)
                valid_fracs.append(float(valid_count / sub_valid.size))
                ids_grid.append(f"r{row}_c{col}")

        if vectors:
            rows_arr = np.asarray(cell_rows, dtype=np.int64)
            cols_arr = np.asarray(cell_cols, dtype=np.int64)
            r_ends_arr = np.asarray(cell_r_ends, dtype=np.int64)
            c_ends_arr = np.asarray(cell_c_ends, dtype=np.int64)
            geoms = cls._cells_to_geometries(
                rows_arr, cols_arr, r_ends_arr, c_ends_arr, transform
            )
            meta_df = pd.DataFrame(
                {
                    "row": rows_arr,
                    "col": cols_arr,
                    "valid_fraction": np.asarray(valid_fracs, dtype=np.float64),
                    "source": source_name,
                }
            )
            index.add(
                embeddings=np.stack(vectors, axis=0),
                geometries=geoms,
                ids=ids_grid,
                metadata=meta_df,
                crs=crs,
            )
        return index
