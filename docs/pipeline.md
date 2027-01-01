# pipeline module

The `geoai.pipeline` module provides a batch processing framework for chaining geospatial AI steps (STAC downloads, file discovery, cloud masking, temporal compositing, inference, post-processing, vectorization, regularization, smoothing, and mosaicking) with thread-based parallelism, YAML/JSON configuration files, pre-run validation, dry-run planning, and step-level checkpoint/resume support.

!!! example "Related Examples"
    - [STAC AOI and Pipeline Workflows](examples/stac_aoi_and_pipeline_workflows.md)

## Quickstart

### Python API

```python
from geoai.pipeline import (
    GlobStep,
    Pipeline,
    RasterToVectorStep,
    RegularizeVectorStep,
    SemanticSegmentationStep,
)

pipe = Pipeline(
    name="building_segmentation",
    steps=[
        GlobStep(extensions=[".tif", ".tiff"]),
        SemanticSegmentationStep(
            model_path="path/to/model.pth",
            architecture="unet",
            encoder_name="resnet34",
            num_channels=3,
            num_classes=2,
            window_size=512,
            overlap=256,
        ),
        RasterToVectorStep(output_format=".geojson", simplify_tolerance=1.0),
        RegularizeVectorStep(parallel_threshold=1.0, simplify_tolerance=0.5),
    ],
    max_workers=2,
    on_error="skip",
    checkpoint_dir="./checkpoints",
)

# Validate pipeline structure and step configuration before running
report = pipe.validate()
assert report["valid"], report["errors"]

# Preview what will run vs. skip without loading models
plan = pipe.run(input_dir="./data/images", output_dir="./data/results", dry_run=True)

# Execute the pipeline
result = pipe.run(input_dir="./data/images", output_dir="./data/results")
print(result.summary)

# Pipelines made of registered steps can be exported to YAML/JSON and reloaded later
pipe.to_yaml("building_segmentation.yaml")
```

Reload an exported configuration with `load_pipeline()` (note that `to_yaml()` and `to_json()` omit `checkpoint_dir` and any custom `item_key_fn`, so pass them explicitly as keyword arguments to `load_pipeline()` if you want resume support with those settings):

```python
from geoai.pipeline import load_pipeline

pipe = load_pipeline(
    "building_segmentation.yaml",
    max_workers=4,
    checkpoint_dir="./checkpoints",
)
result = pipe.run(input_dir="./data/images", output_dir="./data/results")
```

For quick ad-hoc Python transformations, wrap any callable taking and returning an item `dict` with `FunctionStep` (note that `FunctionStep` callables cannot round-trip through YAML or JSON configs because `FunctionStep` is not registered for config deserialization):

```python
from geoai.pipeline import FunctionStep, Pipeline


def tag_item(item):
    item["processed"] = True
    return item


custom_pipe = Pipeline(steps=[FunctionStep("tag", tag_item)])
result = custom_pipe.run(items=[{"input_path": "scene_01.tif"}])
```

### YAML and JSON Configuration Files

Pipelines composed of registered step types can be declared in YAML (requires PyYAML, `pip install pyyaml`) or JSON and executed from Python or the [CLI](cli.md).

#### YAML Example

```yaml
name: semantic_segmentation
max_workers: 2
executor_type: thread
on_error: skip

steps:
  - type: GlobStep
    name: find_images
    extensions:
      - ".tif"
      - ".tiff"

  - type: SemanticSegmentationStep
    name: segment
    model_path: "path/to/model.pth"
    architecture: unet
    encoder_name: resnet34
    num_channels: 3
    num_classes: 2
    window_size: 512
    overlap: 256
    batch_size: 4
    suffix: "_mask"

  - type: RasterToVectorStep
    name: vectorize
    output_format: ".geojson"
    input_key: output_path
    output_key: vector_path
```

#### JSON Example

```json
{
  "name": "batch_vectorize",
  "max_workers": 4,
  "executor_type": "thread",
  "on_error": "skip",
  "steps": [
    {
      "type": "GlobStep",
      "name": "find_masks",
      "extensions": [".tif"]
    },
    {
      "type": "RasterToVectorStep",
      "name": "vectorize",
      "output_format": ".gpkg",
      "input_key": "input_path",
      "output_key": "vector_path"
    }
  ]
}
```

Inspect, validate, dry-run, or execute config files from the command line:

```bash
geoai pipeline list-steps
geoai pipeline validate semantic_segmentation.yaml
geoai pipeline show semantic_segmentation.yaml
geoai pipeline run semantic_segmentation.yaml -i ./data/images -o ./data/results --dry-run
geoai pipeline run semantic_segmentation.yaml -i ./data/images -o ./data/results -c ./checkpoints -w 4
```

## Validation and Dry Run

Before starting a long batch job, validate configuration integrity and inspect the execution plan:

- **`pipe.validate()`**: Validates pipeline structure, worker counts, step-specific constraints (`step.validate()`), key flow across steps, and checkpoint settings. Returns a dictionary with `valid`, `errors`, `warnings`, and ordered `steps`.
- **`pipe.run(..., dry_run=True)`**: Validates the pipeline, expands input items, and inspects existing checkpoint state to report which items and steps would execute versus skip, without calling `step.setup()` or loading models.
- **CLI parity**: Use `geoai pipeline list-steps`, `geoai pipeline validate CONFIG`, and `geoai pipeline run CONFIG --dry-run` (all supporting `--json`).

## Built-in Step Types

All 18 built-in steps below are pre-registered in the config step registry and can be referenced in YAML/JSON configs by their class name:

| Step Class | Config `type` | Purpose |
| ---------- | ------------- | ------- |
| `GlobStep` | `GlobStep` | Expand `input_dir` or `input_pattern` into per-file work items (default extensions: `.tif`, `.tiff`, `.jp2`, `.img`). |
| `STACDownloadStep` | `STACDownloadStep` | Search and download AOI-clipped STAC assets for each item via `geoai.download.stac_search` and `stac_download_aoi` (supports `endpoint`, `collection`, `assets`, `aoi`, `time_range`, `dst_crs`, `resolution`, `cog`). |
| `CloudMaskStep` | `CloudMaskStep` | Run OmniCloudMask cloud and shadow detection on a raster via `geoai.tools.cloudmask` (configurable `red_band`, `green_band`, `nir_band`, `patch_size`, `inference_dtype`). |
| `TemporalCompositeStep` | `TemporalCompositeStep` | Create a pixel-wise temporal composite (`median`, `mean`, `min`, `max`, etc.) from multiple aligned rasters with optional cloud masking. |
| `TemporalGapFillStep` | `TemporalGapFillStep` | Interpolate cloud and NoData gaps across an `input_paths` stack via `geoai.tools.timeseries.interpolate_temporal_stack` (`linear` or `nearest`, optional `cloud_mask_paths` and `dates`). |
| `SpeckleFilterStep` | `SpeckleFilterStep` | Apply a Lee, refined Lee, median, or boxcar speckle filter to a SAR raster via `geoai.tools.sar.speckle_filter`. |
| `SARFloodStep` | `SARFloodStep` | Map flood extent from SAR rasters via `geoai.tools.sar.detect_sar_flood`, with optional pre-flood, VH, DEM, and permanent water inputs and GeoPackage export. |
| `SemanticSegmentationStep` | `SemanticSegmentationStep` | Load an SMP model once in `setup()` and run sliding-window semantic segmentation via `geoai.train.semantic_segmentation`. |
| `ONNXInferenceStep` | `ONNXInferenceStep` | Load an ONNX model once in `setup()` and run tiled inference via `geoai.onnx.ONNXGeoModel`. |
| `CanopyHeightStep` | `CanopyHeightStep` | Load a canopy height model once in `setup()` and predict vegetation height via `geoai.canopy.CanopyHeightEstimation`. |
| `CleanMaskStep` | `CleanMaskStep` | Post-process segmentation masks with morphological cleaning via `geoai.tools.multiclean.clean_raster`. |
| `RasterToVectorStep` | `RasterToVectorStep` | Convert raster masks to vector polygons (`.geojson`, `.gpkg`, etc.) with optional geometry simplification. |
| `RegularizeVectorStep` | `RegularizeVectorStep` | Regularize building or polygon footprints (parallel/perpendicular/45-degree edge alignment and circle preservation) via `geoai.utils.regularize`. |
| `SmoothVectorStep` | `SmoothVectorStep` | Smooth jagged polygon edges with Chaikin smoothing via `geoai.utils.smooth_vector`. |
| `MosaicStep` | `MosaicStep` | Mosaic multiple GeoTIFF rasters into a single GeoTIFF or Cloud Optimized GeoTIFF (`cog=True`). |
| `AccuracyAssessmentStep` | `AccuracyAssessmentStep` | Compare `prediction_path` with `ground_truth_path` (raster or vector) via `geoai.utils.metrics` and write a JSON report. |
| `PansharpenStep` | `PansharpenStep` | Fuse a multispectral raster (`input_path`) with a higher-resolution panchromatic band (`pan_path`) via `geoai.tools.pansharpen.pansharpen_image` (`brovey`, `ihs`, `pca`, `gram_schmidt`). |
| `PansharpenEvaluateStep` | `PansharpenEvaluateStep` | Evaluate spectral and spatial fidelity (`SAM`, `ERGAS`, `RMSE`, `PSNR`, `CC`, `Q`, `SSIM`) via `geoai.tools.pansharpen.evaluate_pansharpening` and write a JSON report. |

> **Note:** `GlobStep` directory discovery does not pair MS/PAN or fused/reference files — pass explicit item dicts containing the required paths. For Wald's protocol, `PansharpenEvaluateStep` expects a fused image made from **degraded** MS and PAN inputs compared against the original untouched MS image, so the full-resolution output of `PansharpenStep` cannot be passed straight to it.

In Python code, you can also use `FunctionStep` for plain callables or subclass `PipelineStep` and decorate it with `@register_step` to make custom steps loadable from YAML/JSON configs.

## Checkpointing and Step-Level Resume

Pass `checkpoint_dir` to `Pipeline` (or `-c` / `--checkpoint-dir` on the CLI) to enable fine-grained resume support for long-running batch jobs:

- Progress is persisted atomically to `<checkpoint_dir>/<name>_checkpoint.json` as items and individual steps finish, as well as when the run completes or aborts.
- Each item is keyed by `item["input_path"]` by default (customizable via `item_key_fn`). Pipelines with a `TemporalGapFillStep` are keyed by the whole raster stack, and items without an input path by their full contents. Pass `item_key_fn` when items share an `input_path` but differ in other inputs, such as `pre_flood_path`.
- **Step-level resume**: `CheckpointManager` records each completed step (`completed_steps`) and persists sanitized intermediate item state (`item_state`) after each step via `mark_step_completed()`. If a multi-step item fails or is interrupted partway through, re-running the pipeline restores the saved intermediate item state and skips already-completed steps for that item instead of restarting from step 1.
- Items already marked `completed` are skipped automatically and recorded in `result.skipped`.
- A hash of the pipeline name, step types, and public step attributes is stored in the checkpoint. If a registered step's public configuration changes, existing checkpoint progress is reset automatically so stale outputs are not reused. Note that private attributes (such as a `FunctionStep`'s underlying `_fn` callable) and the runtime `output_dir` are not included in `_config_hash()` or the default item key, so clear the checkpoint file or choose a new checkpoint directory/pipeline name whenever you modify callable behavior or change `output_dir`.

## Error Handling and Execution

`Pipeline` executes items using a thread pool (`executor_type="thread"`, controlled by `max_workers`) so GPU models loaded in `setup()` can be shared safely without cross-process pickling. Two error policies are supported via `on_error` (or `--on-error`):

- **`"skip"` (`ErrorPolicy.SKIP`, default)**: Logs the error, records `(item, error_message)` in `result.failed`, marks the item as failed in the checkpoint, and continues processing the remaining items.
- **`"fail"` (`ErrorPolicy.FAIL`)**: Saves the checkpoint and raises a `RuntimeError` on the first failed item. When running with multiple workers (`max_workers > 1`), pending tasks are cancelled while already-running worker threads finish (and may still write outputs) before the exception propagates.

## Example Pipeline Configurations

Ready-to-use sample configurations are available in the repository under [`docs/examples/pipelines/`](https://github.com/opengeos/geoai/tree/main/docs/examples/pipelines):

- [`semantic_segmentation.yaml`](https://github.com/opengeos/geoai/blob/main/docs/examples/pipelines/semantic_segmentation.yaml): Glob GeoTIFFs, run U-Net semantic segmentation, and export GeoJSON polygons.
- [`building_extraction.yaml`](https://github.com/opengeos/geoai/blob/main/docs/examples/pipelines/building_extraction.yaml): Multi-worker building footprint extraction with GeoPackage output and geometry simplification.
- [`batch_vectorize.json`](https://github.com/opengeos/geoai/blob/main/docs/examples/pipelines/batch_vectorize.json): Parallel raster-to-GeoPackage vectorization for pre-computed masks.
- [`glob_only.json`](https://github.com/opengeos/geoai/blob/main/docs/examples/pipelines/glob_only.json): Minimal file-discovery pipeline template.

## API Reference

::: geoai.pipeline
