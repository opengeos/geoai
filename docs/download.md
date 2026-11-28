# download module

Provides functions for downloading geospatial data from various sources, including NAIP aerial imagery, Sentinel-2 satellite imagery, Landsat data, Overture Maps features, Microsoft Planetary Computer datasets, and provider-agnostic STAC catalogs. This module handles authentication, URL signing, spatial queries, windowed AOI clipping, and format conversion to simplify data acquisition for analysis workflows.

## Provider-Agnostic STAC Search and Windowed AOI Clipping

Use `stac_search()` and `stac_download_aoi()` to query any STAC API catalog and download only the pixels intersecting your area of interest via windowed Cloud Optimized GeoTIFF (COG) reads:

- **Built-in provider aliases (`STAC_ENDPOINTS`)**: `"planetary_computer"`, `"earth_search"`, `"nasa_cmr"`, and `"usgs_landsat"`, or pass any custom STAC API URL directly as `endpoint`.
- **Automatic URL signing**: Planetary Computer assets are signed automatically when `endpoint="planetary_computer"` (or override with `sign_urls=True`/`False`).
- **On-the-fly reprojection and clipping**: `stac_download_aoi()` supports bounding boxes, Shapely geometries, GeoJSON dicts, or vector file paths as `aoi`, with optional `dst_crs`, `resolution`, `clip_to_aoi=True`, and COG output (`cog=True`).

```python
from geoai.download import stac_download_aoi, stac_search

aoi = [-84.0, 35.9, -83.9, 36.0]  # [minx, miny, maxx, maxy] in EPSG:4326

items = stac_search(
    endpoint="earth_search",
    collection="sentinel-2-l2a",
    bbox=aoi,
    time_range="2024-06-01/2024-08-31",
    query={"eo:cloud_cover": {"lt": 15}},
    max_items=3,
)

downloaded = stac_download_aoi(
    items=items,
    aoi=aoi,
    output_dir="./s2_aoi",
    assets=["red", "green", "blue", "nir"],
    clip_to_aoi=True,
    cog=True,
)
```

!!! example "Related Examples"
    - [STAC AOI and Pipeline Workflows](examples/stac_aoi_and_pipeline_workflows.md)
    - [Download Data](examples/download_data.md)
    - [Download Sentinel-2](examples/download_sentinel2.md)
    - [Download NAIP](examples/download_naip.md)
    - [Planetary Computer](examples/planetary_computer.md)

::: geoai.download
