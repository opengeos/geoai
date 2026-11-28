# utils module

The `geoai.utils` package organizes shared geospatial I/O, device management, metrics, geometry regularization, normalization, sampling, spatial splitting, dataset auditing, and visualization utilities into focused submodules. All public symbols are re-exported from `geoai.utils` (and `geoai`).

## Key Additions

- **Unified multi-sensor normalization (`geoai.utils.normalization`)**: Compute per-band statistics across arbitrary raster stacks (`compute_raster_normalization_stats`), persist sidecar JSON files (`save_normalization_stats`, `load_normalization_stats`, `resolve_normalization_stats`), and normalize arrays consistently across training, streaming inference, and ONNX export (`apply_normalization`).
- **Spatial train/val/test splitting (`geoai.utils.training` and `geoai.utils.sampling`)**: Partition georeferenced chips into spatially separated train, validation, and test sets with class stratification via `spatial_train_val_test_split()` (pass `buffer_distance > 0` to exclude boundary-overlapping chips for zero leakage across split boundaries), or compute non-overlapping spatial ROIs for TorchGeo samplers with `create_spatial_splits()`.
- **Pre-training dataset quality audit (`geoai.utils.training`)**: Run `validate_training_dataset()` before training to detect missing pairs, CRS/transform mismatches, excessive NoData chips, and severe class imbalance.
- **Cloud-native geospatial writers (`geoai.utils.raster` and `geoai.utils.vector`)**: Write tiled, overview-enabled Cloud Optimized GeoTIFFs with `write_cog()` and GeoParquet/FlatGeobuf/GeoPackage/GeoJSON outputs with `write_vector()`.

!!! example "Related Examples"
    - [Spatial Split and Dataset Audit](examples/spatial_split_and_dataset_audit.md)
    - [STAC AOI and Pipeline Workflows](examples/stac_aoi_and_pipeline_workflows.md)
    - [Streaming Tiled Inference](examples/streaming_tiled_inference.md)

::: geoai.utils.conversion

::: geoai.utils.device

::: geoai.utils.download

::: geoai.utils.geometry

::: geoai.utils.metrics

::: geoai.utils.models

::: geoai.utils.normalization

::: geoai.utils.raster

::: geoai.utils.sampling

::: geoai.utils.training

::: geoai.utils.vector

::: geoai.utils.visualization
