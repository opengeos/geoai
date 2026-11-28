# agents module

The `geoai.agents` package provides LLM-powered geospatial AI agents built on [Strands Agents](https://strandsagents.com) for interactive mapping, STAC imagery discovery, data catalog search, sandboxed raster/vector processing, and end-to-end batch pipeline orchestration.

Install the optional `agents` dependency group to use this package:

```bash
pip install "geoai-py[agents]"
```

## Overview

### Agents and Model Providers

- **`GeoAgent`**: General-purpose geospatial AI agent combining interactive map visualization (`MapTools`) and geospatial workflows.
- **`GeoAIWorkflowAgent`**: Composable multi-tool geospatial AI workflow agent (defined in `geoai.agents.geo_agents` and exported from `geoai.agents`) that unifies `DataTools`, `STACTools`, `PipelineTools`, and optional `MapTools` inside a sandboxed `workspace_dir` so an LLM can discover imagery, inspect files, build/validate pipelines, and run dry-run or full workflows.
- **`STACAgent`**: Specialized agent for searching and exploring STAC catalogs such as Microsoft Planetary Computer (`STACTools`).
- **`CatalogAgent`**: Specialized agent for discovering geospatial datasets across data catalogs (`CatalogTools`).
- **Model provider factories**: `create_ollama_model`, `create_anthropic_model`, `create_openai_model`, `create_gemini_model`, `create_bedrock_model`, `create_minimax_model`, and `create_vllm_model`.

See the [geo_agents module](geo_agents.md) and [map_tools module](map_tools.md) pages for full details on agent classes (including `GeoAIWorkflowAgent`), UI callbacks, and interactive map controls.

### Tool Suites

- **`PipelineTools`** (`geoai.agents.pipeline_tools`): Sandboxed agent-callable tools (`list_available_steps`, `validate_pipeline`, `build_pipeline_config`, `run_pipeline`) for discovering registered GeoAI pipeline steps, constructing and validating JSON/YAML pipeline configurations, and executing or dry-running pipelines strictly inside `workspace_dir` (and optional `allowed_roots`) with path-traversal and symlink-escape protection.
- **`DataTools`** (`geoai.agents.data_tools`): Agent-callable tools for `inspect_raster`, `inspect_vector`, `clip_raster`, `raster_to_vector`, and `list_files`. Supports directory sandboxing via `workspace_dir` and `allowed_roots`: relative paths resolve inside `workspace_dir`, symlinks are normalized with `os.path.realpath`, and any read, listing, or write made through `DataTools` outside approved roots is denied with a `ValueError`. Note that this restriction applies only to `DataTools` calls and does not sandbox other tool suites such as `MapTools`.
- **`STACTools`** (`geoai.agents.stac_tools`): Search STAC collections and items, resolve locations, and return structured `STACSearchResult` metadata (`geoai.agents.stac_models`).
- **`CatalogTools`** (`geoai.agents.catalog_tools`): Query geospatial dataset catalogs and return structured `CatalogSearchResult` metadata (`geoai.agents.catalog_models`).
- **`MapTools`** (`geoai.agents.map_tools`): Control Leafmap/MapLibre interactive maps (basemaps, layers, zoom, pan, and bounds).

## Quickstart

### Sandboxed Data and Pipeline Tools

```python
from geoai.agents import DataTools, PipelineTools

# Sandboxed file operations inside a workspace directory
data_tools = DataTools(workspace_dir="./geospatial_workspace")
print(data_tools.list_files("."))

# Discover registered pipeline steps, build/validate configs, and dry-run safely
pipe_tools = PipelineTools(workspace_dir="./geospatial_workspace")
print(pipe_tools.list_available_steps())

config_json = pipe_tools.build_pipeline_config(
    name="vectorize_masks",
    steps=[
        {"type": "GlobStep", "extensions": [".tif"]},
        {"type": "RasterToVectorStep", "output_format": ".geojson"},
    ],
    output_path="configs/vectorize.yaml",
)
print(pipe_tools.run_pipeline("configs/vectorize.yaml", input_dir="masks", dry_run=True))
```

### Multi-Tool Workflow Agent (`GeoAIWorkflowAgent`)

```python
from geoai.agents import GeoAIWorkflowAgent, create_ollama_model

# Create an agent backed by a local Ollama model (or OpenAI, Anthropic, Gemini, Bedrock, vLLM)
model = create_ollama_model(model_id="llama3.1")
workflow_agent = GeoAIWorkflowAgent(
    model=model,
    workspace_dir="./geospatial_workspace",
    include_map_tools=False,
)

response = workflow_agent.ask(
    "List available pipeline steps and validate configs/vectorize.yaml."
)
print(response)
```

For end-to-end interactive notebooks, see:

- [Workflow Agent and CLI](examples/workflow_agent_and_cli.md)
- [AI Agents](examples/AI_agents.md)
- [STAC Agents](examples/STAC_agents.md)
- [Catalog Search Agent](examples/catalog_search_agent.md)

## API Reference

::: geoai.agents

### `geoai.agents.pipeline_tools`

::: geoai.agents.pipeline_tools

### `geoai.agents.catalog_models`

::: geoai.agents.catalog_models

### `geoai.agents.catalog_tools`

::: geoai.agents.catalog_tools

### `geoai.agents.data_tools`

::: geoai.agents.data_tools

### `geoai.agents.stac_models`

::: geoai.agents.stac_models

### `geoai.agents.stac_tools`

::: geoai.agents.stac_tools
