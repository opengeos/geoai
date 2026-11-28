# change_detection module

Implements bi-temporal geospatial change detection using both the ChangeStar deep learning architecture (`ChangeStarDetection`, `changestar_detect`) and model-agnostic multi-temporal embedding comparison (`embedding_change_detection`). Compare paired satellite or aerial imagery or dense geospatial embedding rasters to identify newly constructed, demolished, or modified features, with optional change mask thresholding and vector polygon export.

!!! example "Related Examples"
    - [Geo Embedding Search and Change](examples/geo_embedding_search_and_change.md)
    - [Change Detection](examples/change_detection.md)
    - [ChangeStar](examples/changestar.md)

::: geoai.change_detection
