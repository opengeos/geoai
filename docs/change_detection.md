# change_detection module

Implements bi-temporal geospatial change detection using both the ChangeStar deep learning architecture (`ChangeStarDetection`, `changestar_detect`) and model-agnostic multi-temporal embedding comparison (`embedding_change_detection`). Compare paired satellite or aerial imagery or dense geospatial embedding rasters to identify newly constructed, demolished, or modified features, with optional change mask thresholding and vector polygon export.

## Missing data

Pixels that have no data in either input image are marked as missing in the output rasters, so they are not mistaken for "no change". The stored pixel values are not altered: the information is kept in an internal GDAL mask band, which GDAL-based software can read. No mask band is written when every pixel is valid. In Python, read the outputs with `masked=True` to leave missing pixels out of statistics:

```python
import rasterio

with rasterio.open("change_mask.tif") as src:
    change = src.read(1, masked=True)

changed_fraction = (change > 0).mean()
```

!!! example "Related Examples"
    - [Geo Embedding Search and Change](examples/geo_embedding_search_and_change.md)
    - [Change Detection](examples/change_detection.md)
    - [ChangeStar](examples/changestar.md)

::: geoai.change_detection
