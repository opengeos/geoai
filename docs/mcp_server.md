# MCP Server and Agent CLI

GeoAI includes two companion tools for connecting geospatial AI workflows to LLM applications and AI coding agents:

- **GeoAI MCP Server (`geoai-mcp-server`)**: A locally hosted Model Context Protocol (MCP) server for conversational AI clients such as Claude Desktop, featuring bounded LRU model caching, GPU concurrency gating, async background jobs, and workspace resources.
- **Agent CLI Harness (`cli-anything-geoai`)**: A structured command-line harness (with interactive REPL and `--json` output) designed for AI coding agents such as Claude Code and automated workflows.

!!! example "Related Examples"
    - [Workflow Agent and CLI](examples/workflow_agent_and_cli.md)

## GeoAI MCP Server (`geoai-mcp-server`)

Located in the repository's [`geoai-mcp-server/`](https://github.com/opengeos/geoai/tree/main/geoai-mcp-server) directory, the MCP server exposes GeoAI's segmentation, detection, change detection, STAC/Overture data retrieval, foundation model, canopy height, vision-language, batch pipeline, and asynchronous job management capabilities through a sandboxed MCP interface.

### Installation

```bash
git clone https://github.com/opengeos/geoai.git
cd geoai/geoai-mcp-server
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
pip install -e .
cp .env.example .env
```

Edit `.env` to set your preferred input and output directories. You can also launch the server directly with:

```bash
python -m geoai_mcp_server.server
```

### MCP Client Configuration (Claude Desktop)

Add the server to your Claude Desktop configuration file:

- **Linux**: `~/.config/Claude/claude_desktop_config.json`
- **macOS**: `~/Library/Application Support/Claude/claude_desktop_config.json`
- **Windows**: `%APPDATA%\Claude\claude_desktop_config.json`

```json
{
  "mcpServers": {
    "geoai": {
      "command": "/path/to/geoai/geoai-mcp-server/.venv/bin/python",
      "args": ["-m", "geoai_mcp_server.server"],
      "cwd": "/path/to/geoai/geoai-mcp-server",
      "env": {
        "GEOAI_INPUT_DIR": "/path/to/your/input/data",
        "GEOAI_OUTPUT_DIR": "/path/to/your/output/results",
        "GEOAI_LOG_LEVEL": "INFO",
        "GEOAI_MODEL_CACHE_SIZE": "3",
        "GEOAI_MAX_CONCURRENT_GPU": "1"
      }
    }
  }
}
```

Use the absolute path to the virtual environment's Python interpreter (on Windows, `C:\\path\\to\\geoai\\geoai-mcp-server\\.venv\\Scripts\\python.exe`), because Claude Desktop launches MCP servers outside your activated shell environment. Restart Claude Desktop after saving the configuration to load the GeoAI tools.

### Available MCP Tools

| Category | Tool | Description |
| -------- | ---- | ----------- |
| Segmentation | `segment_objects_with_prompts` | Segment objects in imagery using natural language text prompts (GroundedSAM or CLIPSeg). |
| Segmentation | `auto_segment_image` | Automatically segment objects in an image without prompts (SAM/SAM2). |
| Detection & Classification | `detect_and_classify_features` | Detect and classify features such as buildings, vehicles, and ships. |
| Detection & Classification | `classify_land_cover` | Perform pixel-wise land cover classification. |
| Change Detection | `detect_temporal_changes` | Compare two co-registered images to identify temporal changes. |
| Data & Training | `search_stac_imagery` | Search Microsoft Planetary Computer STAC collections (read-only) with cloud cover and date filters. |
| Data & Training | `download_satellite_imagery` | Download NAIP, Sentinel-2, or Landsat imagery for a bounding box (WGS84). |
| Data & Training | `download_overture_data` | Download Overture Maps vector features (`building`, `place`, `segment`, `water`, etc.) as GeoJSON, GeoPackage, Shapefile, or Parquet. |
| Data & Training | `prepare_training_data` | Export tiled training datasets from imagery and labels. |
| Foundation Models & VLM | `extract_features_with_foundation_model` | Extract embeddings or features with DINOv3 or Prithvi. |
| Foundation Models & VLM | `estimate_canopy_height` | Estimate vegetation canopy height from RGB imagery. |
| Foundation Models & VLM | `analyze_with_vision_language_model` | Caption, query, or detect objects with a vision-language model. |
| Pipelines | `list_pipeline_steps` | List all registered GeoAI batch pipeline step types and their parameter schemas. |
| Pipelines | `run_pipeline_config` | Validate (`dry_run=True`, default) or execute a sandboxed YAML/JSON GeoAI pipeline config in the workspace. |
| Async Background Jobs | `submit_job` | Submit an allowlisted long-running MCP tool (segmentation, detection, download, pipeline, etc.) as an asynchronous background job and return a `job_id`. |
| Async Background Jobs | `get_job_status` | Poll status (`queued`, `running`, `cancelling`, `completed`, `failed`, `cancelled`), progress percentage, result payload, or error for a `job_id`. |
| Async Background Jobs | `cancel_job` | Cancel a queued job immediately or request cooperative cancellation for a running job. |
| Async Background Jobs | `list_jobs` | List tracked background jobs ordered newest first, with optional `status` filter and `limit`. |
| Utilities & Inspection | `clean_segmentation_results` | Post-process and clean segmentation masks or vectors. |
| Utilities & Inspection | `list_available_files` | List files in the sandboxed input or output directories. |
| Utilities & Inspection | `inspect_raster` | Read-only inspection of raster metadata (CRS, bounds, resolution, NoData, bands) with optional per-band statistics. |
| Utilities & Inspection | `inspect_vector` | Read-only inspection of vector metadata (feature count, CRS, geometry types, bounds, attribute columns). |

### MCP Workspace Resources

In addition to tools, the server exposes four read-only JSON MCP resources so clients can inspect workspace state directly:

| Resource URI | Name | Description |
| ------------ | ---- | ----------- |
| `geoai://workspace/files` | `workspace_files` | Listing of input and output files in the active sandboxed workspace, including relative path, size (MB), and modified time. |
| `geoai://workspace/config` | `workspace_config` | Sanitized active server configuration (`input_dir`, `output_dir`, `timeout`, `max_memory_gb`, `device`, `resolved_device`, `model_cache_size`, `max_concurrent_gpu`). |
| `geoai://workspace/jobs` | `workspace_jobs` | Snapshot of active and recent asynchronous background jobs tracked by `AsyncJobManager`. |
| `geoai://workspace/models` | `workspace_models` | Cached ML model inventory, LRU hit/miss/eviction statistics, GPU concurrency gate status, and CUDA device metadata. |

### Runtime Controls and Architecture

The runtime layer (`geoai_mcp_server.runtime`) provides thread-safe concurrency and resource management for long-running ML workloads:

- **Bounded LRU Model Cache (`ModelCache`)**: Keeps up to `GEOAI_MODEL_CACHE_SIZE` (default `3`) loaded models in memory, deduplicates concurrent cold loads for the same model key, and runs `gc.collect()` plus `torch.cuda.empty_cache()` whenever an entry is evicted.
- **GPU Concurrency Gate (`GPUConcurrencyGate`)**: Limits simultaneous GPU-bound operations to `GEOAI_MAX_CONCURRENT_GPU` (default `1`) using worker-scoped `GPUPermit` handles that remain held until the worker thread exits, preventing VRAM oversubscription even if an RPC call times out or is cancelled.
- **Async Job Store (`AsyncJobManager`)**: Runs long-running allowlisted tools asynchronously via `submit_job`, streams progress updates into job records, tracks in-flight worker threads during cancellation, and retains up to 200 finished job records in memory.
- **STDIO-Safe Worker Routing**: Blocking GeoAI calls execute on worker threads whose stdout writes are routed to `stderr`, protecting MCP JSON-RPC framing on `stdout`.

### Configuration and Security

All file operations are sandboxed to `GEOAI_INPUT_DIR` and `GEOAI_OUTPUT_DIR` with path-traversal protection, symlink containment checks, atomic output publication for staged outputs, and glob validation. For `run_pipeline_config`, pipeline configuration path parameters are validated before execution: local relative read/model paths (including `model_path` strings or checkpoint lists, `CanopyHeightStep.checkpoint_path`, `mask_file`, and string `STACDownloadStep.aoi` paths) are canonically resolved against `GEOAI_INPUT_DIR` while remote HuggingFace model IDs or remote checkpoint filenames absent locally are preserved; relative output paths, `output_filename` values, and top-level `checkpoint_dir` are confined to `GEOAI_OUTPUT_DIR` (or the requested `output_subdir`), and `suffix` / `output_format` components reject path separators or traversal. Any absolute or symlink-resolved config path escaping the allowed workspace directories is rejected. Checkpoint files stored inside the output workspace for pipeline resume should be treated as trusted workspace state. Supported environment variables:

| Variable | Description | Default |
| -------- | ----------- | ------- |
| `GEOAI_INPUT_DIR` | Sandboxed directory for input files | `./input` |
| `GEOAI_OUTPUT_DIR` | Sandboxed directory for output results | `./output` |
| `GEOAI_TIMEOUT` | Operation timeout in seconds (10 to 3600) | `300` |
| `GEOAI_MAX_MEMORY_GB` | Maximum memory budget in GB | `8` |
| `GEOAI_DEVICE` | Compute device (`auto`, `cuda`, `mps`, `cpu`) | `auto` |
| `GEOAI_LOG_LEVEL` | Server log level (`DEBUG`, `INFO`, `WARNING`, `ERROR`, `CRITICAL`) | `INFO` |
| `GEOAI_LOG_FILE` | Optional log file path | `None` (stderr only) |
| `GEOAI_MODEL_CACHE_SIZE` | Maximum number of models retained in the LRU `ModelCache` (minimum `1`) | `3` |
| `GEOAI_MAX_CONCURRENT_GPU` | Maximum simultaneous GPU operations admitted by `GPUConcurrencyGate` (minimum `1`) | `1` |

## Agent CLI Harness (`cli-anything-geoai`)

Located in [`agent-harness/`](https://github.com/opengeos/geoai/tree/main/agent-harness), `cli-anything-geoai` provides a comprehensive, agent-friendly CLI wrapper around GeoAI with both an interactive REPL and one-shot JSON commands.

### Installation

Install GeoAI first (`pip install geoai-py`), then install the harness:

```bash
cd agent-harness
pip install -e .
cli-anything-geoai --version
```

### Interactive REPL and One-Shot Commands

Start an interactive session with no arguments:

```bash
cli-anything-geoai
```

Or run one-shot commands directly:

```bash
# Inspect raster metadata and band statistics
cli-anything-geoai raster info image.tif
cli-anything-geoai raster stats image.tif --band 1

# Run SAM or text-prompted Grounded-SAM segmentation
cli-anything-geoai segment sam image.tif -o mask.tif
cli-anything-geoai segment grounded-sam image.tif -o mask.tif -p "buildings"

# Run object detection and change detection
cli-anything-geoai detect run image.tif -m model.pth -n 5 -ov detections.geojson
cli-anything-geoai change detect before.tif after.tif -o changes.tif

# Search and download imagery
cli-anything-geoai data search --bbox "-84.0,35.9,-83.9,36.0" -c sentinel-2-l2a
cli-anything-geoai data download naip --bbox "-84.0,35.9,-83.9,36.0" -o naip.tif
```

### Structured JSON Output and Project State

Pass `--json` before any subcommand for machine-readable output suited to AI agents:

```bash
# Chain structured JSON commands
cli-anything-geoai --json raster info satellite.tif
cli-anything-geoai --json segment grounded-sam satellite.tif -o buildings_mask.tif -p "buildings"
cli-anything-geoai --json raster vectorize buildings_mask.tif -o buildings.geojson
cli-anything-geoai --json vector info buildings.geojson
```

To track files, results, and undo/redo history in a workspace project, run project mutations and `project save` within the same interactive REPL session (project modifications and undo/redo history are session-local until saved):

```bash
# Create a project file, then open an interactive REPL session bound to it
cli-anything-geoai project new -n "my_analysis" -o project.json
cli-anything-geoai --project project.json
```

Inside the REPL session:

```text
project add-file image.tif
project list-files
project save
session history
```

### Command Groups

| Group | Commands | Description |
| ----- | -------- | ----------- |
| `project` | `new`, `open`, `save`, `info`, `add-file`, `list-files`, `list-results` | Workspace project management |
| `raster` | `info`, `stats`, `vectorize`, `tile` | Raster inspection and operations |
| `vector` | `info`, `rasterize` | Vector inspection and operations |
| `data` | `search`, `download`, `sources` | Data discovery and downloads |
| `segment` | `sam`, `grounded-sam`, `semantic`, `train`, `list-models`, `list-architectures` | Image segmentation |
| `detect` | `run`, `train`, `list-models` | Object detection |
| `classify` | `train`, `predict` | Image classification |
| `change` | `detect`, `list-methods` | Change detection |
| `pipeline` | `run`, `show` | Batch pipeline execution |
| `session` | `status`, `undo`, `redo`, `history` | Session state management |
| `system-info` | (standalone) | System and GPU diagnostics |

### Using with Coding Agents (Claude Code)

After installing `cli-anything-geoai`, locate the bundled `SKILL.md` command reference so coding agents can discover all flags automatically:

```bash
python -c "from pathlib import Path; import cli_anything.geoai; print(Path(cli_anything.geoai.__file__).parent / 'skills' / 'SKILL.md')"
```

You can reference that command in your project `CLAUDE.md` or agent instructions and instruct the agent to run `cli-anything-geoai --json` for geospatial tasks.
