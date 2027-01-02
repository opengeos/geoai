# cli module

GeoAI provides a command-line interface (`geoai`) installed via the `geoai-py` package for environment diagnostics, model and embedding discovery, raster and vector operations, data downloads, segmentation, detection, classification, change detection, and batch processing pipelines.

!!! example "Related Examples"
    - [Workflow Agent and CLI](examples/workflow_agent_and_cli.md)

## CLI Usage Guide

### Version and Help

Check the installed version or list available command groups:

```bash
geoai --version
geoai --help
```

### Environment Diagnostics (`geoai doctor`)

Inspect Python, GeoAI version, compute device (CUDA/MPS/CPU), key optional dependencies (`torch`, `gdal`, `rasterio`, `geopandas`, `onnxruntime`, `timm`, `transformers`, `mcp`, `strands`), disk usage, and `GEOAI_*` environment variables:

```bash
geoai doctor
geoai doctor --json
```

| Option | Description |
| ------ | ----------- |
| `--json` | Output diagnostics report as strict JSON. |

### Inspect Files (`geoai info`)

Display metadata for a raster (`.tif`, `.tiff`, `.img`, `.jp2`, `.vrt`, `.nc`, `.hdf`) or vector (`.geojson`, `.json`, `.shp`, `.gpkg`, `.parquet`, `.geoparquet`, `.fgb`, `.kml`) file:

```bash
geoai info path/to/image.tif
geoai info path/to/buildings.geojson --json
```

| Option | Description |
| ------ | ----------- |
| `--json` | Output file metadata as formatted JSON. |

If a file has an unrecognized extension, `geoai info` attempts to read it as a raster first and falls back to vector inspection.

### Download Geospatial Data (`geoai download`)

Download imagery or vector data from `naip`, `overture`, or `stac` (Microsoft Planetary Computer):

```bash
geoai download SOURCE --bbox MINX,MINY,MAXX,MAXY -o OUTPUT [OPTIONS]
```

#### Common Options

| Option | Required | Description |
| ------ | -------- | ----------- |
| `SOURCE` | Yes | Data source: `naip`, `overture`, or `stac` (case-insensitive). |
| `--bbox TEXT` | Yes | Bounding box as `minx,miny,maxx,maxy` in EPSG:4326. |
| `-o`, `--output TEXT` | Yes | Output file or directory path. |

#### Source-Specific Options

| Option | Source | Default | Description |
| ------ | ------ | ------- | ----------- |
| `--year INTEGER` | `naip` | `None` | Year of NAIP imagery to download. |
| `--overture-type TEXT` | `overture` | `building` | Overture Maps data type (for example `building`, `place`, `segment`). |
| `--collection TEXT` | `stac` | `sentinel-2-l2a` | STAC collection ID. |
| `--time-range TEXT` | `stac` | `None` | STAC time range as `start/end` (for example `2024-06-01/2024-08-31`). |
| `--assets TEXT` | `stac` | `None` | Comma-separated STAC asset keys to download (for example `B04,B03,B02`). |
| `--max-items INTEGER` | `stac` | `1` | Maximum number of STAC items to download (minimum `1`). |

#### Examples

```bash
# Download NAIP aerial imagery
geoai download naip --bbox -84.0,35.9,-83.9,36.0 -o ./naip_data --year 2023

# Download Overture Maps building footprints
geoai download overture --bbox -84.0,35.9,-83.9,36.0 -o buildings.geojson --overture-type building

# Download Sentinel-2 imagery via STAC
geoai download stac --bbox -84.0,35.9,-83.9,36.0 -o ./s2_data \
    --collection sentinel-2-l2a \
    --time-range 2024-06-01/2024-08-31 \
    --assets B04,B03,B02 \
    --max-items 2
```

### Raster Operations (`geoai raster`)

Inspect, clip, mosaic, pansharpen, and vectorize geospatial rasters:

| Subcommand | Description | Key Options |
| ---------- | ----------- | ----------- |
| `geoai raster info FILEPATH` | Display metadata for a raster file. | `--json` |
| `geoai raster clip INPUT_RASTER` | Clip a raster to a bounding box. | `-o`/`--output`, `--bbox MINX,MINY,MAXX,MAXY`, `--json` |
| `geoai raster mosaic INPUT_DIR` | Mosaic GeoTIFF files in a directory into a single GeoTIFF. | `-o`/`--output`, `--json` |
| `geoai raster to-vector INPUT_PATH` | Convert a raster mask to vector polygons. | `-o`/`--output`, `--threshold FLOAT` (default `0`), `--min-area FLOAT` (default `0`), `--simplify FLOAT`, `--json` |
| `geoai raster pansharpen MS_PATH` | Fuse a multispectral GeoTIFF with a higher-resolution panchromatic band. | `--pan`, `-o`/`--output`, `--method` (`brovey`/`ihs`/`pca`/`gram_schmidt`), `--bands`, `--pan-band`, `--weights`, `--resampling`, `--no-match-histogram`, `--window-size`, `--nodata`, `--output-nodata`, `--output-dtype`, `--clip-range`, `--json` |
| `geoai raster pansharpen-eval FUSED_PATH` | Evaluate spectral and spatial fidelity of a pansharpened GeoTIFF (`SAM`, `ERGAS`, `RMSE`, `PSNR`, `CC`, `Q`, `SSIM`). | `-r`/`--reference`, `--resolution-ratio FLOAT` (default `4.0`), `--bands`, `--data-range`, `--no-ssim`, `-o`/`--output`, `--json` |

```bash
geoai raster info scene.tif --json
geoai raster clip scene.tif -o clipped.tif --bbox -84.0,35.9,-83.9,36.0
geoai raster mosaic ./tiles -o mosaic.tif
geoai raster to-vector mask.tif -o buildings.geojson --min-area 20 --simplify 1.0
geoai raster pansharpen ms.tif --pan pan.tif -o fused.tif --method gram_schmidt --weights landsat8_rgbn
geoai raster pansharpen-eval fused_degraded.tif --reference ms_orig.tif --resolution-ratio 2.0 -o eval.json --json
```

### Vector Operations (`geoai vector`)

Inspect, enrich, regularize, and smooth vector datasets:

| Subcommand | Description | Key Options |
| ---------- | ----------- | ----------- |
| `geoai vector info FILEPATH` | Display metadata for a vector file. | `--json` |
| `geoai vector properties INPUT_PATH` | Compute geometric properties (area, length, compactness, etc.). | `-o`/`--output`, `--area-unit TEXT` (default `m2`), `--length-unit TEXT` (default `m`), `--json` |
| `geoai vector regularize INPUT_PATH` | Regularize polygon footprints (e.g., buildings). | `-o`/`--output`, `--parallel-threshold FLOAT` (default `1.0`), `--simplify-tolerance FLOAT` (default `0.5`), `--json` |
| `geoai vector smooth INPUT_PATH` | Smooth vector polygon boundaries with Chaikin iterations. | `-o`/`--output`, `--iterations INTEGER` (default `3`), `--json` |

```bash
geoai vector info buildings.geojson --json
geoai vector properties buildings.geojson -o buildings_props.gpkg --area-unit m2 --length-unit m
geoai vector regularize buildings.geojson -o buildings_reg.geojson --parallel-threshold 1.0 --simplify-tolerance 0.5
geoai vector smooth buildings.geojson -o buildings_smooth.geojson --iterations 3
```

### Segmentation (`geoai segment`)

Run pretrained, semantic, or Segment Anything segmentation and clean output masks:

| Subcommand | Description | Key Options |
| ---------- | ----------- | ----------- |
| `geoai segment auto INPUT_PATH` | Run segmentation using `AutoGeoModel`. | `-o`/`--output`, `-m`/`--model` (required), `--task`, `--output-vector`, `--threshold FLOAT` (default `0.5`), `--prompt`, `--tile-size INT` (default `1024`), `--overlap INT` (default `128`), `--device`, `--json` |
| `geoai segment semantic INPUT_PATH` | Run sliding-window semantic segmentation with a trained checkpoint. | `-m`/`--model` (required), `-o`/`--output` (required), `--architecture` (default `unet`), `--encoder-name` (default `resnet34`), `--num-channels INT` (default `3`), `--num-classes INT` (default `2`), `--window-size INT` (default `512`), `--overlap INT` (default `256`), `--batch-size INT` (default `4`), `--device`, `--json` |
| `geoai segment sam INPUT_PATH` | Run automatic Segment Anything (`SamGeo`) segmentation. | `-o`/`--output` (required), `-m`/`--model` (default `facebook/sam-vit-huge`), `--no-foreground`, `--no-unique`, `--min-size INT` (default `0`), `--max-size INT`, `--device`, `--json` |
| `geoai segment clean INPUT_PATH` | Clean a raster segmentation mask (filter noise, fill holes, smooth). | `-o`/`--output` (required), `--min-area INT` (default `0`), `--fill-holes`/`--no-fill-holes` (default `--fill-holes`), `--smooth`/`--no-smooth` (default `--no-smooth`), `--json` |

```bash
geoai segment auto image.tif -m giswqs/building-footprints -o mask.tif --output-vector buildings.geojson
geoai segment semantic image.tif -m model.pth -o mask.tif --architecture unet --encoder-name resnet34
geoai segment sam image.tif -o sam_mask.tif --min-size 50
geoai segment clean mask.tif -o cleaned_mask.tif --min-area 25 --fill-holes
```

### Object Detection (`geoai detect`)

Detect objects in geospatial imagery using TorchVision/Mask R-CNN, RF-DETR, or Moondream VLM:

| Subcommand | Description | Key Options |
| ---------- | ----------- | ----------- |
| `geoai detect objects INPUT_PATH` | Run Mask R-CNN / TorchVision object detection on a raster. | `-m`/`--model` (required), `-o`/`--output` (required), `--num-classes INT` (default `2`), `--num-channels INT` (default `3`), `--window-size INT` (default `512`), `--overlap INT` (default `256`), `--confidence FLOAT` (default `0.5`), `--batch-size INT` (default `4`), `--device`, `--json` |
| `geoai detect rfdetr INPUT_PATH` | Run RF-DETR object detection on a raster. | `-o`/`--output` (required), `--model-variant` (default `base`), `--pretrain-weights`, `--confidence FLOAT` (default `0.5`), `--window-size INT` (default `512`), `--overlap INT` (default `128`), `--batch-size INT` (default `4`), `--device`, `--json` |
| `geoai detect moondream INPUT_PATH` | Detect objects by text prompt using Moondream VLM. | `-p`/`--prompt` (required), `-o`/`--output`, `-m`/`--model` (default `vikhyatk/moondream2`), `--device`, `--json` |

```bash
geoai detect objects image.tif -m detector.pth -o detections.tif --confidence 0.5
geoai detect rfdetr image.tif -o detections.geojson --model-variant base --confidence 0.5
geoai detect moondream image.tif -p "building" -o buildings.geojson --json
```

### Image Classification (`geoai classify`)

Classify rasters with a trained classification checkpoint:

| Subcommand | Description | Key Options |
| ---------- | ----------- | ----------- |
| `geoai classify predict INPUT_PATH` | Classify a raster image with a trained model. | `-m`/`--model` (required), `-o`/`--output` (required), `--chip-size INT` (default `256`), `--overlap INT` (default `0`), `--batch-size INT` (default `16`), `--json` |

```bash
geoai classify predict image.tif -m classifier.ckpt -o classified.tif --chip-size 256 --batch-size 16
```

### Change Detection (`geoai change`)

Detect changes between two co-registered temporal images with ChangeStar:

| Subcommand | Description | Key Options |
| ---------- | ----------- | ----------- |
| `geoai change detect IMAGE1 IMAGE2` | Detect changes between two co-registered temporal rasters. | `-o`/`--output` (required), `--output-vector`, `--tile-size INT` (default `512`), `--overlap INT` (default `64`), `--threshold FLOAT` (default `0.5`), `--device`, `--json` |

```bash
geoai change detect before.tif after.tif -o change_map.tif --output-vector changes.geojson --threshold 0.5
```

### Embedding Datasets (`geoai embeddings`)

Discover registered geospatial embedding datasets:

| Subcommand | Description | Key Options |
| ---------- | ----------- | ----------- |
| `geoai embeddings list` | List available geospatial embedding datasets. | `--kind [patch\|pixel]`, `--json` |
| `geoai embeddings info NAME` | Display metadata for an embedding dataset. | `--json` |

```bash
geoai embeddings list --kind pixel --json
geoai embeddings info clay
```

### Foundation Models (`geoai models`)

Discover registered geospatial foundation models:

| Subcommand | Description | Key Options |
| ---------- | ----------- | ----------- |
| `geoai models list` | List registered foundation models with optional filters. | `--category`, `--modality`, `--task`, `--terratorch-only`, `--huggingface-only`, `--json` |
| `geoai models info NAME` | Display detailed metadata for a foundation model. | `--json` |

```bash
geoai models list --modality multispectral --terratorch-only
geoai models info prithvi-eo-2.0 --json
```

### Batch Pipelines (`geoai pipeline`)

List registered steps, validate configurations, inspect pipeline plans, and execute batch processing pipelines defined in JSON or YAML files. YAML configs require PyYAML (`pip install pyyaml`). See the [pipeline module](pipeline.md) guide for full configuration details.

#### List Registered Steps (`geoai pipeline list-steps`)

Display all registered pipeline step types and their parameters:

```bash
geoai pipeline list-steps
geoai pipeline list-steps --json
```

#### Validate a Pipeline (`geoai pipeline validate`)

Validate a JSON or YAML pipeline configuration file without executing any steps or loading models:

```bash
geoai pipeline validate segmentation.yaml
geoai pipeline validate segmentation.yaml --json
```

#### Inspect a Pipeline (`geoai pipeline show`)

Display the name, worker count, error policy, and ordered steps of a pipeline configuration file:

```bash
geoai pipeline show segmentation.yaml
```

#### Run a Pipeline (`geoai pipeline run`)

```bash
geoai pipeline run CONFIG_PATH [OPTIONS]
```

| Option | Description |
| ------ | ----------- |
| `-i`, `--input-dir TEXT` | Input directory (overrides config). |
| `-o`, `--output-dir TEXT` | Output directory (overrides config). |
| `-w`, `--max-workers INTEGER` | Number of parallel worker threads. |
| `-c`, `--checkpoint-dir TEXT` | Checkpoint directory for resume support. |
| `--on-error [skip\|fail]` | Error handling policy (`skip` continues on failed items; `fail` aborts on the first failure, cancelling pending tasks while already-running worker threads finish and may still write outputs). |
| `--dry-run` | Validate config and print the execution plan (including matched item count when `-i` is provided) without invoking models. |
| `-q`, `--quiet` | Suppress progress bars. |
| `--json` | Output run summary (or dry-run plan) as JSON. |

```bash
geoai pipeline run segmentation.yaml -i ./data -o ./results --dry-run --json
geoai pipeline run segmentation.yaml -i ./data -o ./results -w 4 -c ./checkpoints
geoai pipeline run batch_config.json -i ./masks -o ./vectors --on-error skip --json
```

## API Reference

::: geoai.cli
