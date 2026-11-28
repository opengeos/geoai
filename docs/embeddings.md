# embeddings module

Generates, indexes, and analyzes geospatial embeddings from satellite and aerial imagery. This module combines TorchGeo-based embedding dataset utilities, Google Satellite Embedding downloads, clustering and classification helpers, and `GeoEmbeddingIndex` for spatial and semantic vector similarity search.

## Spatial and Semantic Embedding Search (`GeoEmbeddingIndex`)

`GeoEmbeddingIndex` indexes dense embedding vectors alongside geometries and tabular metadata for hybrid spatial + similarity queries:

- **Flexible ingestion**: Build an index incrementally with `add()`, directly from a multi-band embedding GeoTIFF via `GeoEmbeddingIndex.from_raster()`, or from an existing GeoDataFrame via `GeoEmbeddingIndex.from_geodataframe()`.
- **Hybrid vector and spatial search**: Call `search(query_embedding, top_k=10, metric="cosine", bbox=..., geometry=..., filter_expr=...)` to retrieve the most similar locations constrained by a bounding box, polygon geometry, or attribute filter.
- **Cloud-native persistence**: Save and reload indexes as GeoParquet using `export_geoparquet()` / `save()` and `GeoEmbeddingIndex.load()`, or convert to a GeoDataFrame with `to_geodataframe()`.

```python
from geoai.embeddings import GeoEmbeddingIndex

# Build a spatial embedding index from a multi-band embedding GeoTIFF
index = GeoEmbeddingIndex.from_raster("embeddings_2024.tif", grid_size=16)

# Use an embedding from the index (or any vector of length index.dim) as a query
query_vector = index.to_geodataframe()["embedding"].iloc[0]

# Query by embedding vector within an optional bounding box
results = index.search(query_vector, top_k=10, metric="cosine")

# Persist and reload as GeoParquet
index.export_geoparquet("embeddings_index.parquet")
reloaded = GeoEmbeddingIndex.load("embeddings_index.parquet")
```

For multi-temporal change analysis on paired embedding rasters, see `embedding_change_detection()` in the [change_detection module](change_detection.md).

!!! example "Related Examples"
    - [Geo Embedding Search and Change](examples/geo_embedding_search_and_change.md)
    - [TorchGeo Embeddings](examples/torchgeo_embeddings.md)
    - [Google Satellite Embedding](examples/google_satellite_embedding.md)

::: geoai.embeddings
