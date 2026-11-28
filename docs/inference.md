# inference module

Provides memory-efficient tiled inference with blending, test-time augmentation (TTA), out-of-core row-strip streaming, uncertainty mapping, and active-learning tile ranking for large geospatial rasters. This module processes imagery in overlapping tiles with smooth blending at boundaries, reducing memory usage and eliminating seam artifacts when running segmentation, regression, or detection models on high-resolution imagery.

## Streaming Tiled Inference (`TiledRasterPredictor`)

For rasters too large to fit into memory, use `TiledRasterPredictor` or the convenience wrapper `stream_predict_geotiff`:

- **Row-strip out-of-core streaming**: Accumulates only a bounded band of tile rows in memory at a time and flushes finalized rows directly to the output GeoTIFF (with configurable `compress`, `block_size`, and `bigtiff`).
- **Smooth blending and D4 TTA**: Supports cosine, Gaussian, linear, and uniform weight masks (`BlendMode`) plus optional dihedral D4 test-time augmentation (`tta=True`, `4`, or `8`) and automatic mixed precision (`use_amp=True`).
- **NoData propagation**: Preserves source NoData pixels cleanly in output rasters and uncertainty maps without bleeding artifacts across tile boundaries.
- **Checkpoint and resume**: Pass `checkpoint_path` and `resume=True` to `TiledRasterPredictor.predict()` to resume interrupted runs on large scenes from the last completed strip.
- **Pixel uncertainty and active learning**: Pass `uncertainty_path` to export per-pixel prediction uncertainty (predictive entropy or TTA variance), then call `rank_uncertain_tiles()` to prioritize the highest-uncertainty tiles for human review or active-learning annotation.

```python
from geoai.inference import TiledRasterPredictor, rank_uncertain_tiles

predictor = TiledRasterPredictor(
    model=model,
    tile_size=512,
    overlap=128,
    batch_size=4,
    num_classes=2,
    blend_mode="cosine",
    tta=True,
    use_amp=True,
)

predictor.predict(
    input_raster="large_scene.tif",
    output_raster="prediction.tif",
    uncertainty_path="uncertainty.tif",
    checkpoint_path="prediction.ckpt.json",
    resume=True,
)

top_tiles = rank_uncertain_tiles(
    uncertainty_path="uncertainty.tif",
    tile_size=512,
    top_k=20,
    metric="mean",
    output_path="review_tiles.geojson",
)
```

!!! example "Related Examples"
    - [Streaming Tiled Inference](examples/streaming_tiled_inference.md)
    - [Smooth Inference](examples/smooth_inference.md)

::: geoai.inference
