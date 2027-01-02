"""Command-line interface for geoai."""

import importlib.metadata
import importlib.util
import inspect
import json
import math
import os
import platform
import shutil
import sys
from pathlib import Path

import click


def _to_json_value(value):
    """Recursively normalize values for strict JSON output."""
    if value is None or isinstance(value, (bool, str)):
        return value
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, Path):
        return str(value)
    if (
        hasattr(value, "left")
        and hasattr(value, "bottom")
        and hasattr(value, "right")
        and hasattr(value, "top")
    ):
        return {
            "left": _to_json_value(value.left),
            "bottom": _to_json_value(value.bottom),
            "right": _to_json_value(value.right),
            "top": _to_json_value(value.top),
        }
    if (
        hasattr(value, "a")
        and hasattr(value, "b")
        and hasattr(value, "c")
        and hasattr(value, "d")
        and hasattr(value, "e")
        and hasattr(value, "f")
        and hasattr(value, "to_gdal")
    ):
        return [_to_json_value(v) for v in value]
    if hasattr(value, "to_string") and type(value).__name__ == "CRS":
        return value.to_string()
    if type(value).__module__.startswith("numpy"):
        import numpy as np

        if isinstance(value, np.ma.core.MaskedConstant):
            return None
        if isinstance(value, np.bool_):
            return bool(value)
        if isinstance(value, np.integer):
            return int(value)
        if isinstance(value, np.floating):
            fval = float(value)
            return fval if math.isfinite(fval) else None
        if isinstance(value, np.ndarray):
            return [_to_json_value(v) for v in value.tolist()]
    if type(value).__name__ == "NAType":
        return None
    if isinstance(value, dict):
        return {str(k): _to_json_value(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_to_json_value(v) for v in value]
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")


def _emit_json(payload):
    """Print payload as formatted strict JSON."""
    serializable = _to_json_value(payload)
    click.echo(json.dumps(serializable, indent=2, allow_nan=False))


def _emit_info(info_dict, as_json):
    """Print raster or vector info in plain text or JSON format."""
    if as_json:
        _emit_json(info_dict)
    else:
        for key, value in info_dict.items():
            click.echo(f"{key}: {value}")


def _parse_bbox(bbox_str):
    """Parse a comma-separated minx,miny,maxx,maxy bounding box string."""
    try:
        coords = [float(x.strip()) for x in bbox_str.split(",")]
        if len(coords) != 4:
            raise ValueError
        return coords
    except ValueError:
        click.echo(
            "Error: --bbox must be four comma-separated numbers: minx,miny,maxx,maxy",
            err=True,
        )
        sys.exit(1)


def _paths_refer_to_same_file(dest, source):
    """Return True if dest and source resolve to the same path or inode."""
    if os.path.normcase(os.path.realpath(dest)) == os.path.normcase(
        os.path.realpath(source)
    ):
        return True
    try:
        return (
            os.path.exists(dest)
            and os.path.exists(source)
            and os.path.samefile(dest, source)
        )
    except OSError:
        return False


def _parse_int_list(raw, option_name):
    """Parse a comma-separated list of positive 1-based integers."""
    if raw is None:
        return None
    parts = [p.strip() for p in raw.split(",")]
    if not parts or any(not p for p in parts):
        click.echo(
            f"Error: {option_name} must be comma-separated positive integers.",
            err=True,
        )
        sys.exit(1)
    try:
        values = [int(p) for p in parts]
    except ValueError:
        click.echo(
            f"Error: {option_name} must be comma-separated positive integers.",
            err=True,
        )
        sys.exit(1)
    if any(v < 1 for v in values):
        click.echo(
            f"Error: {option_name} entries must be >= 1.",
            err=True,
        )
        sys.exit(1)
    return values


def _parse_weights(raw):
    """Parse a weight preset name or comma-separated non-negative floats."""
    if raw is None:
        return None
    text = raw.strip()
    if not text:
        click.echo("Error: --weights cannot be empty.", err=True)
        sys.exit(1)
    if "," not in text:
        # Either a preset name (e.g., "landsat8_rgbn", "uniform") or a single float.
        try:
            float(text)
        except ValueError:
            return text
    try:
        values = [float(p.strip()) for p in text.split(",")]
    except ValueError:
        click.echo(
            "Error: --weights must be a preset name or comma-separated numbers.",
            err=True,
        )
        sys.exit(1)
    if not values or any(not math.isfinite(v) or v < 0.0 for v in values):
        click.echo(
            "Error: --weights numeric entries must be finite and >= 0.",
            err=True,
        )
        sys.exit(1)
    if sum(values) <= 0.0:
        click.echo("Error: --weights must have a positive sum.", err=True)
        sys.exit(1)
    return values


def _parse_clip_range(raw):
    """Parse a comma-separated min,max clip range."""
    if raw is None:
        return None
    try:
        parts = [float(p.strip()) for p in raw.split(",")]
        if len(parts) != 2 or not all(math.isfinite(v) for v in parts):
            raise ValueError
        if parts[0] > parts[1]:
            raise ValueError
        return (parts[0], parts[1])
    except ValueError:
        click.echo(
            "Error: --clip-range must be two finite numbers 'min,max' with min <= max.",
            err=True,
        )
        sys.exit(1)


def _check_dependency(module_name, dist_names=None):
    """Check whether an optional dependency is installed without heavy imports."""
    dist_names = dist_names or [module_name]
    spec = None
    try:
        spec = importlib.util.find_spec(module_name)
    except (ImportError, ValueError, ModuleNotFoundError):
        spec = None

    version = None
    for dist_name in dist_names:
        try:
            version = importlib.metadata.version(dist_name)
            break
        except importlib.metadata.PackageNotFoundError:
            continue

    installed = spec is not None or version is not None
    if installed and version is None and module_name == "osgeo.gdal":
        try:
            from osgeo import gdal

            version = gdal.__version__
        except Exception:
            version = None

    return {"installed": installed, "version": version}


def collect_doctor_report():
    """Collect environment, compute, dependency, disk, and config diagnostics.

    Returns:
        Dictionary summarizing system and GeoAI environment health.
    """
    try:
        pkg_version = importlib.metadata.version("geoai-py")
    except importlib.metadata.PackageNotFoundError:
        try:
            import geoai

            pkg_version = getattr(geoai, "__version__", "unknown")
        except Exception:
            pkg_version = "unknown"

    compute = {
        "device": "cpu",
        "device_error": None,
        "torch_available": False,
        "torch_version": None,
        "cuda_available": False,
        "mps_available": False,
    }
    try:
        import torch

        compute["torch_available"] = True
        compute["torch_version"] = getattr(torch, "__version__", None)
        cuda_avail = bool(torch.cuda.is_available())
        mps_avail = bool(
            hasattr(torch.backends, "mps") and torch.backends.mps.is_available()
        )
        compute["cuda_available"] = cuda_avail
        compute["mps_available"] = mps_avail
        if cuda_avail:
            compute["cuda_device_count"] = int(torch.cuda.device_count())
            compute["cuda_device_name"] = str(torch.cuda.get_device_name(0))
            props = torch.cuda.get_device_properties(0)
            compute["cuda_memory_gb"] = round(props.total_memory / (1024**3), 2)
        try:
            from geoai.utils.device import get_device

            compute["device"] = str(get_device())
        except Exception as exc:
            compute["device_error"] = str(exc)
            compute["device"] = None
            if cuda_avail:
                compute["fallback_device"] = "cuda"
            elif mps_avail:
                compute["fallback_device"] = "mps"
            else:
                compute["fallback_device"] = "cpu"
    except ImportError:
        pass

    dependencies = {
        "torch": _check_dependency("torch", ["torch"]),
        "gdal": _check_dependency("osgeo.gdal", ["GDAL", "gdal"]),
        "rasterio": _check_dependency("rasterio", ["rasterio"]),
        "geopandas": _check_dependency("geopandas", ["geopandas"]),
        "onnxruntime": _check_dependency(
            "onnxruntime", ["onnxruntime", "onnxruntime-gpu"]
        ),
        "timm": _check_dependency("timm", ["timm"]),
        "transformers": _check_dependency("transformers", ["transformers"]),
        "mcp": _check_dependency("mcp", ["mcp"]),
        "strands": _check_dependency("strands", ["strands-agents", "strands"]),
    }

    cwd = os.getcwd()
    try:
        usage = shutil.disk_usage(cwd)
        disk = {
            "path": cwd,
            "total_gb": round(usage.total / (1024**3), 2),
            "used_gb": round(usage.used / (1024**3), 2),
            "free_gb": round(usage.free / (1024**3), 2),
        }
    except OSError:
        disk = {"path": cwd, "total_gb": None, "used_gb": None, "free_gb": None}

    env_vars = {
        key: os.environ.get(key)
        for key in (
            "GEOAI_DEVICE",
            "GEOAI_INPUT_DIR",
            "GEOAI_OUTPUT_DIR",
            "GEOAI_MODEL_CACHE_SIZE",
            "GEOAI_MAX_CONCURRENT_GPU",
        )
    }

    return {
        "python": {
            "version": platform.python_version(),
            "executable": sys.executable,
            "platform": platform.platform(),
        },
        "geoai": {
            "version": pkg_version,
        },
        "compute": compute,
        "dependencies": dependencies,
        "disk": disk,
        "environment": env_vars,
    }


def _describe_pipeline_steps():
    """Return metadata for all registered pipeline steps."""
    from geoai import pipeline as pipeline_mod

    registry = getattr(pipeline_mod, "_STEP_REGISTRY", {})
    steps = []
    for step_name in sorted(registry.keys()):
        cls = registry[step_name]
        doc = inspect.getdoc(cls) or ""
        first_line = doc.splitlines()[0].strip() if doc else ""
        params = {}
        try:
            sig = inspect.signature(cls.__init__)
            for pname, param in sig.parameters.items():
                if pname == "self":
                    continue
                if param.kind in (
                    inspect.Parameter.VAR_POSITIONAL,
                    inspect.Parameter.VAR_KEYWORD,
                ):
                    continue
                entry = {"required": param.default is inspect.Parameter.empty}
                if param.default is not inspect.Parameter.empty:
                    try:
                        entry["default"] = _to_json_value(param.default)
                    except TypeError:
                        entry["default"] = repr(param.default)
                params[pname] = entry
        except (TypeError, ValueError):
            pass
        steps.append(
            {
                "type": step_name,
                "description": first_line,
                "parameters": params,
            }
        )
    return steps


def _validate_pipeline_config_file(config_path):
    """Validate a JSON/YAML pipeline config file without executing any steps."""
    from geoai.pipeline import load_pipeline

    errors = []
    report = {
        "valid": False,
        "config_path": os.path.abspath(config_path),
        "name": None,
        "max_workers": None,
        "on_error": None,
        "steps": [],
        "errors": errors,
        "warnings": [],
    }

    try:
        pipe = load_pipeline(config_path)
    except Exception as exc:
        errors.append(str(exc))
        return report

    report["name"] = pipe.name
    report["max_workers"] = pipe.max_workers
    report["on_error"] = pipe.on_error.value
    report["steps"] = [
        {"type": step.__class__.__name__, "name": step.name} for step in pipe.steps
    ]

    try:
        validation = pipe.validate()
    except Exception as exc:
        errors.append(str(exc))
        return report

    errors.extend(validation["errors"])
    report["valid"] = validation["valid"]
    report["warnings"] = validation["warnings"]
    return report


@click.group()
@click.version_option(package_name="geoai-py")
def main():
    """GeoAI: AI for Geospatial Data.

    A command-line tool for geospatial AI workflows including diagnostics,
    model discovery, file inspection, data download, segmentation, detection,
    classification, change detection, and batch pipelines.
    """
    pass


# =============================================================================
# Diagnostics (doctor)
# =============================================================================


@main.command()
@click.option("--json", "as_json", is_flag=True, help="Output diagnostics as JSON.")
def doctor(as_json):
    """Check Python, GeoAI, GPU/device, dependency, and environment health."""
    report = collect_doctor_report()
    if as_json:
        _emit_json(report)
        return

    click.echo(
        f"Python:   {report['python']['version']} ({report['python']['platform']})"
    )
    click.echo(f"GeoAI:    {report['geoai']['version']}")
    compute = report["compute"]
    if compute.get("device_error"):
        click.echo(f"Device:   INVALID ({compute['device_error']})")
    else:
        click.echo(f"Device:   {compute['device']}")
    click.echo(
        f"PyTorch:  {compute['torch_version'] or 'not installed'} "
        f"(CUDA: {compute['cuda_available']}, MPS: {compute['mps_available']})"
    )
    if compute.get("cuda_available"):
        click.echo(
            f"GPU:      {compute.get('cuda_device_name')} "
            f"({compute.get('cuda_memory_gb')} GB, count={compute.get('cuda_device_count')})"
        )
    disk = report["disk"]
    if disk.get("free_gb") is not None:
        click.echo(
            f"Disk:     {disk['free_gb']} GB free / {disk['total_gb']} GB total ({disk['path']})"
        )
    click.echo("Dependencies:")
    for dep, info in report["dependencies"].items():
        status = info["version"] or ("installed" if info["installed"] else "missing")
        click.echo(f"  {dep:14s} {status}")
    click.echo("Environment:")
    for key, value in report["environment"].items():
        click.echo(f"  {key:26s} {value if value is not None else '(unset)'}")


# =============================================================================
# Model & Embedding Registry CLI
# =============================================================================


@main.group()
def models():
    """Discover registered geospatial foundation models."""
    pass


@models.command("list")
@click.option(
    "--category",
    default=None,
    help="Filter by category (vision, vision-language, generative, vision-location, agents).",
)
@click.option(
    "--modality",
    default=None,
    help="Filter by modality (optical, sar, multispectral, hyperspectral, multimodal, timeseries, lidar).",
)
@click.option(
    "--task",
    default=None,
    help="Filter by task substring (e.g., segmentation, classification, detection).",
)
@click.option(
    "--terratorch-only",
    is_flag=True,
    help="Only show models supported by TerraTorch.",
)
@click.option(
    "--huggingface-only",
    is_flag=True,
    help="Only show models with a HuggingFace ID.",
)
@click.option("--json", "as_json", is_flag=True, help="Output as JSON.")
def models_list(category, modality, task, terratorch_only, huggingface_only, as_json):
    """List registered foundation models."""
    from geoai.foundation_models import list_foundation_models

    try:
        entries = list_foundation_models(
            category=category,
            modality=modality,
            task=task,
            terratorch_only=terratorch_only,
            huggingface_only=huggingface_only,
            as_dataframe=False,
            verbose=False,
        )
    except ValueError as exc:
        click.echo(f"Error: {exc}", err=True)
        sys.exit(1)

    if as_json:
        _emit_json({"count": len(entries), "models": entries})
        return

    if not entries:
        click.echo("No foundation models matched the given filters.")
        return

    click.echo(f"Foundation models ({len(entries)}):")
    for model_id, meta in entries.items():
        click.echo(
            f"  {model_id:28s} {meta.get('category', ''):16s} "
            f"{meta.get('modality', ''):14s} {meta.get('name', '')}"
        )


@models.command("info")
@click.argument("name")
@click.option("--json", "as_json", is_flag=True, help="Output as JSON.")
def models_info(name, as_json):
    """Display detailed metadata for a foundation model."""
    from geoai.foundation_models import get_foundation_model_info

    try:
        info_dict = get_foundation_model_info(name)
    except ValueError as exc:
        click.echo(f"Error: {exc}", err=True)
        sys.exit(1)

    _emit_info({"id": name, **info_dict}, as_json)


@main.group()
def embeddings():
    """Discover available geospatial embedding datasets."""
    pass


@embeddings.command("list")
@click.option(
    "--kind",
    type=click.Choice(["patch", "pixel"], case_sensitive=False),
    default=None,
    help="Filter by dataset kind (patch or pixel).",
)
@click.option("--json", "as_json", is_flag=True, help="Output as JSON.")
def embeddings_list(kind, as_json):
    """List available geospatial embedding datasets."""
    try:
        from geoai.embeddings import list_embedding_datasets

        entries = list_embedding_datasets(
            kind=kind,
            as_dataframe=False,
            verbose=False,
        )
    except Exception as exc:
        click.echo(f"Error listing embedding datasets: {exc}", err=True)
        sys.exit(1)

    if as_json:
        _emit_json({"count": len(entries), "datasets": entries})
        return

    if not entries:
        click.echo("No embedding datasets matched the given filters.")
        return

    click.echo(f"Embedding datasets ({len(entries)}):")
    for ds_id, meta in entries.items():
        click.echo(
            f"  {ds_id:20s} {meta.get('kind', ''):8s} "
            f"dims={str(meta.get('dimensions', '')):10s} {meta.get('class_name', '')}"
        )


@embeddings.command("info")
@click.argument("name")
@click.option("--json", "as_json", is_flag=True, help="Output as JSON.")
def embeddings_info(name, as_json):
    """Display metadata for a geospatial embedding dataset."""
    try:
        from geoai.embeddings import get_embedding_info

        info_dict = get_embedding_info(name)
    except Exception as exc:
        click.echo(f"Error: {exc}", err=True)
        sys.exit(1)

    _emit_info({"id": name, **info_dict}, as_json)


# =============================================================================
# File Info & Data Download (existing top-level commands)
# =============================================================================


@main.command()
@click.argument("filepath", type=click.Path(exists=True))
@click.option("--json", "as_json", is_flag=True, help="Output information as JSON.")
def info(filepath, as_json):
    """Display information about a raster or vector file.

    FILEPATH is the path to a raster (GeoTIFF, etc.) or vector
    (GeoJSON, Shapefile, GeoPackage, etc.) file.
    """
    filepath = os.path.abspath(filepath)
    ext = os.path.splitext(filepath)[1].lower()

    vector_extensions = {
        ".geojson",
        ".json",
        ".shp",
        ".gpkg",
        ".parquet",
        ".geoparquet",
        ".fgb",
        ".kml",
    }
    raster_extensions = {".tif", ".tiff", ".img", ".jp2", ".vrt", ".nc", ".hdf"}

    if ext in vector_extensions:
        from geoai.utils import get_vector_info

        info_dict = get_vector_info(filepath)
        _emit_info(info_dict, as_json)
    elif ext in raster_extensions:
        from geoai.utils import get_raster_info

        info_dict = get_raster_info(filepath)
        _emit_info(info_dict, as_json)
    else:
        click.echo(
            f"Unknown file extension '{ext}'. Attempting to read as raster...",
            err=True,
        )
        try:
            from geoai.utils import get_raster_info

            info_dict = get_raster_info(filepath)
            _emit_info(info_dict, as_json)
        except Exception:
            click.echo(
                f"Could not read '{filepath}' as raster. "
                "Attempting to read as vector...",
                err=True,
            )
            try:
                from geoai.utils import get_vector_info

                info_dict = get_vector_info(filepath)
                _emit_info(info_dict, as_json)
            except Exception as e:
                click.echo(f"Error: Could not read file: {e}", err=True)
                sys.exit(1)


@main.command()
@click.argument(
    "source", type=click.Choice(["naip", "overture", "stac"], case_sensitive=False)
)
@click.option(
    "--bbox",
    required=True,
    help="Bounding box as minx,miny,maxx,maxy (EPSG:4326).",
)
@click.option("--output", "-o", required=True, help="Output file or directory path.")
@click.option("--year", default=None, type=int, help="Year of imagery (naip).")
@click.option(
    "--overture-type",
    default="building",
    help="Overture Maps data type (overture, e.g. building, place, segment).",
)
@click.option(
    "--collection",
    default="sentinel-2-l2a",
    help="STAC collection ID (stac).",
)
@click.option(
    "--time-range",
    default=None,
    help="STAC time range as 'start/end' (stac).",
)
@click.option(
    "--assets",
    default=None,
    help="Comma-separated STAC asset keys to download (stac).",
)
@click.option(
    "--max-items",
    default=1,
    type=click.IntRange(min=1),
    help="Maximum number of STAC items to download (stac).",
)
def download(
    source,
    bbox,
    output,
    year,
    overture_type,
    collection,
    time_range,
    assets,
    max_items,
):
    """Download geospatial data from supported sources.

    SOURCE is the data source to download from (naip, overture, or stac).
    """
    coords = _parse_bbox(bbox)

    source = source.lower()
    if source == "naip":
        from geoai.download import download_naip

        kwargs = {}
        if year is not None:
            kwargs["year"] = year

        click.echo(f"Downloading NAIP imagery for bbox={coords}...")
        try:
            result = download_naip(bbox=coords, output_dir=output, **kwargs)
            if not result:
                click.echo("Error: No NAIP imagery was downloaded.", err=True)
                sys.exit(1)
            click.echo(f"Downloaded: {result}")
        except Exception as e:
            click.echo(f"Error downloading NAIP data: {e}", err=True)
            sys.exit(1)
    elif source == "overture":
        from geoai.download import download_overture_buildings

        click.echo(f"Downloading Overture {overture_type} data for bbox={coords}...")
        try:
            download_overture_buildings(
                bbox=tuple(coords),
                output=output,
                overture_type=overture_type,
            )
            click.echo(f"Downloaded: {output}")
        except Exception as e:
            click.echo(f"Error downloading Overture data: {e}", err=True)
            sys.exit(1)
    elif source == "stac":
        from geoai.download import pc_stac_download, pc_stac_search

        asset_list = (
            [a.strip() for a in assets.split(",") if a.strip()] if assets else None
        )
        click.echo(f"Searching STAC collection '{collection}' for bbox={coords}...")
        try:
            items = pc_stac_search(
                collection=collection,
                bbox=coords,
                time_range=time_range,
                max_items=max_items,
            )
            if not items:
                click.echo("No STAC items found matching the query.", err=True)
                sys.exit(1)
            result = pc_stac_download(
                items=items,
                output_dir=output,
                assets=asset_list,
            )
            if not result or not any(result.values()):
                click.echo("Error: No STAC assets were downloaded.", err=True)
                sys.exit(1)
            click.echo(f"Downloaded: {result}")
        except Exception as e:
            click.echo(f"Error downloading STAC data: {e}", err=True)
            sys.exit(1)


# =============================================================================
# Pipeline commands
# =============================================================================


@main.group()
def pipeline():
    """Run, inspect, and validate batch processing pipelines."""
    pass


@pipeline.command("list-steps")
@click.option("--json", "as_json", is_flag=True, help="Output as JSON.")
def pipeline_list_steps(as_json):
    """List all registered pipeline step types."""
    steps = _describe_pipeline_steps()
    if as_json:
        _emit_json({"count": len(steps), "steps": steps})
        return

    click.echo(f"Registered pipeline steps ({len(steps)}):")
    for entry in steps:
        click.echo(f"  {entry['type']:28s} {entry['description']}")


@pipeline.command("validate")
@click.argument("config_path", type=click.Path(exists=True))
@click.option(
    "--json", "as_json", is_flag=True, help="Output validation report as JSON."
)
def pipeline_validate(config_path, as_json):
    """Validate a JSON or YAML pipeline configuration file."""
    report = _validate_pipeline_config_file(config_path)
    if as_json:
        _emit_json(report)
    elif report["valid"]:
        click.echo(
            f"Valid pipeline '{report['name']}' with {len(report['steps'])} step(s)."
        )
        for warning in report["warnings"]:
            click.echo(f"Warning: {warning}", err=True)
    else:
        click.echo(
            f"Invalid pipeline config '{config_path}': {'; '.join(report['errors'])}",
            err=True,
        )
        for warning in report["warnings"]:
            click.echo(f"Warning: {warning}", err=True)

    if not report["valid"]:
        sys.exit(1)


@pipeline.command()
@click.argument("config_path", type=click.Path(exists=True))
@click.option("--input-dir", "-i", help="Input directory (overrides config).")
@click.option("--output-dir", "-o", help="Output directory (overrides config).")
@click.option("--max-workers", "-w", type=int, help="Number of parallel workers.")
@click.option("--checkpoint-dir", "-c", help="Checkpoint directory for resume support.")
@click.option(
    "--on-error",
    type=click.Choice(["skip", "fail"]),
    default=None,
    help="Error handling policy.",
)
@click.option(
    "--dry-run",
    is_flag=True,
    help="Validate config and print execution plan without invoking models.",
)
@click.option("--quiet", "-q", is_flag=True, help="Suppress progress bars.")
@click.option("--json", "as_json", is_flag=True, help="Output summary as JSON.")
def run(
    config_path,
    input_dir,
    output_dir,
    max_workers,
    checkpoint_dir,
    on_error,
    dry_run,
    quiet,
    as_json,
):
    """Run a pipeline from a JSON or YAML config file.

    CONFIG_PATH is the path to a .json or .yaml pipeline definition.
    YAML support requires PyYAML (pip install pyyaml).

    \b
    Examples:
        geoai pipeline run segmentation.yaml -i ./data -o ./results
        geoai pipeline run batch_config.json --max-workers 4 -c ./checkpoints
        geoai pipeline run batch_config.json --dry-run --json
    """
    from geoai.pipeline import GlobStep, load_pipeline

    overrides = {}
    if max_workers is not None:
        overrides["max_workers"] = max_workers
    if checkpoint_dir is not None:
        overrides["checkpoint_dir"] = checkpoint_dir
    if on_error is not None:
        overrides["on_error"] = on_error
    if quiet or as_json:
        overrides["quiet"] = True

    try:
        pipe = load_pipeline(config_path, **overrides)
    except Exception as e:
        click.echo(f"Error loading pipeline config: {e}", err=True)
        sys.exit(1)

    if dry_run:
        try:
            validation = pipe.validate()
        except Exception as exc:
            validation = {
                "valid": False,
                "errors": [str(exc)],
                "warnings": [],
            }
        matched_count = None
        if validation["valid"] and input_dir:
            glob_steps = [s for s in pipe.steps if isinstance(s, GlobStep)]
            glob_step = glob_steps[0] if glob_steps else GlobStep()
            try:
                matched_items = glob_step.expand({"input_dir": input_dir})
                matched_count = len(matched_items)
            except Exception as e:
                click.echo(f"Error expanding input directory: {e}", err=True)
                sys.exit(1)

        plan = {
            "dry_run": True,
            "valid": validation["valid"],
            "name": pipe.name,
            "max_workers": pipe.max_workers,
            "on_error": pipe.on_error.value,
            "input_dir": input_dir,
            "output_dir": output_dir,
            "matched_items": matched_count,
            "steps": [
                {"type": s.__class__.__name__, "name": s.name} for s in pipe.steps
            ],
            "errors": validation["errors"],
            "warnings": validation["warnings"],
        }
        if as_json:
            _emit_json(plan)
            if not validation["valid"]:
                sys.exit(1)
            return

        if not validation["valid"]:
            click.echo(
                f"Invalid pipeline config '{config_path}': "
                f"{'; '.join(validation['errors'])}",
                err=True,
            )
            for warning in validation["warnings"]:
                click.echo(f"Warning: {warning}", err=True)
            sys.exit(1)

        click.echo(f"Dry run: pipeline '{pipe.name}' ({len(pipe.steps)} step(s))")
        click.echo(f"  Workers:  {pipe.max_workers}")
        click.echo(f"  On error: {pipe.on_error.value}")
        if matched_count is not None:
            click.echo(f"  Matched items: {matched_count}")
        for idx, step in enumerate(pipe.steps, 1):
            click.echo(f"  {idx}. {step}")
        for warning in validation["warnings"]:
            click.echo(f"Warning: {warning}", err=True)
        return

    kwargs = {}
    if input_dir:
        kwargs["input_dir"] = input_dir
    if output_dir:
        kwargs["output_dir"] = output_dir

    try:
        result = pipe.run(**kwargs)
    except Exception as e:
        click.echo(f"Pipeline error: {e}", err=True)
        sys.exit(1)

    summary = result.summary
    if as_json:
        payload = {
            **summary,
            "checkpoint_path": result.checkpoint_path,
            "failed_items": [
                {"input_path": item.get("input_path"), "error": error}
                for item, error in result.failed
            ],
        }
        _emit_json(payload)
        return

    click.echo("\nPipeline complete:")
    click.echo(f"  Completed: {summary['completed']}")
    click.echo(f"  Failed:    {summary['failed']}")
    click.echo(f"  Skipped:   {summary['skipped']}")
    click.echo(f"  Duration:  {summary['total_duration']}s")

    if result.checkpoint_path:
        click.echo(f"  Checkpoint: {result.checkpoint_path}")

    if result.failed:
        click.echo("\nFailed items:")
        for item, error in result.failed[:10]:
            click.echo(f"  - {item.get('input_path', '?')}: {error}")
        if len(result.failed) > 10:
            click.echo(f"  ... and {len(result.failed) - 10} more")


@pipeline.command()
@click.argument("config_path", type=click.Path(exists=True))
def show(config_path):
    """Display a pipeline configuration.

    CONFIG_PATH is the path to a .json or .yaml pipeline definition.
    """
    from geoai.pipeline import load_pipeline

    try:
        pipe = load_pipeline(config_path)
    except Exception as e:
        click.echo(f"Error loading pipeline config: {e}", err=True)
        sys.exit(1)

    click.echo(f"Pipeline: {pipe.name}")
    click.echo(f"Workers:  {pipe.max_workers}")
    click.echo(f"On error: {pipe.on_error.value}")
    click.echo(f"Steps ({len(pipe.steps)}):")
    for i, step in enumerate(pipe.steps, 1):
        click.echo(f"  {i}. {step}")


# =============================================================================
# Stateless ML & Geospatial Subcommand Groups
# =============================================================================


@main.group()
def segment():
    """Run segmentation and mask cleaning workflows."""
    pass


@segment.command("auto")
@click.argument("input_path", type=click.Path(exists=True))
@click.option("--output", "-o", required=True, help="Output mask raster path.")
@click.option(
    "--model",
    "-m",
    required=True,
    help="HuggingFace model ID or local model path.",
)
@click.option("--task", default=None, help="Optional task override for AutoGeoModel.")
@click.option(
    "--output-vector",
    default=None,
    help="Optional output vector file path for extracted polygons.",
)
@click.option("--threshold", type=float, default=0.5, help="Probability threshold.")
@click.option("--prompt", default=None, help="Optional text prompt.")
@click.option("--tile-size", type=int, default=1024, help="Processing tile size.")
@click.option("--overlap", type=int, default=128, help="Overlap between tiles.")
@click.option("--device", default=None, help="Compute device (cpu, cuda, mps).")
@click.option("--json", "as_json", is_flag=True, help="Output result summary as JSON.")
def segment_auto(
    input_path,
    output,
    model,
    task,
    output_vector,
    threshold,
    prompt,
    tile_size,
    overlap,
    device,
    as_json,
):
    """Run segmentation using AutoGeoModel."""
    from geoai.auto import AutoGeoModel

    try:
        geo_model = AutoGeoModel.from_pretrained(
            model,
            task=task,
            device=device,
            tile_size=tile_size,
            overlap=overlap,
        )
        geo_model.predict(
            source=input_path,
            output_path=output,
            output_vector_path=output_vector,
            threshold=threshold,
            text=prompt,
        )
    except Exception as exc:
        click.echo(f"Error running auto segmentation: {exc}", err=True)
        sys.exit(1)

    payload = {
        "input": os.path.abspath(input_path),
        "output": os.path.abspath(output),
        "output_vector": os.path.abspath(output_vector) if output_vector else None,
        "model": model,
    }
    if as_json:
        _emit_json(payload)
    else:
        click.echo(f"Auto segmentation saved to: {output}")


@segment.command("semantic")
@click.argument("input_path", type=click.Path(exists=True))
@click.option(
    "--model",
    "-m",
    "model_path",
    required=True,
    type=click.Path(exists=True),
    help="Path to trained semantic segmentation checkpoint.",
)
@click.option("--output", "-o", required=True, help="Output segmentation raster path.")
@click.option("--architecture", default="unet", help="Model architecture (e.g., unet).")
@click.option("--encoder-name", default="resnet34", help="Encoder backbone name.")
@click.option("--num-channels", type=int, default=3, help="Number of input bands.")
@click.option("--num-classes", type=int, default=2, help="Number of output classes.")
@click.option("--window-size", type=int, default=512, help="Sliding window size.")
@click.option("--overlap", type=int, default=256, help="Window overlap in pixels.")
@click.option("--batch-size", type=int, default=4, help="Inference batch size.")
@click.option("--device", default=None, help="Compute device (cpu, cuda, mps).")
@click.option("--json", "as_json", is_flag=True, help="Output result summary as JSON.")
def segment_semantic(
    input_path,
    model_path,
    output,
    architecture,
    encoder_name,
    num_channels,
    num_classes,
    window_size,
    overlap,
    batch_size,
    device,
    as_json,
):
    """Run semantic segmentation inference on a raster."""
    from geoai.train import semantic_segmentation

    try:
        semantic_segmentation(
            input_path=input_path,
            output_path=output,
            model_path=model_path,
            architecture=architecture,
            encoder_name=encoder_name,
            num_channels=num_channels,
            num_classes=num_classes,
            window_size=window_size,
            overlap=overlap,
            batch_size=batch_size,
            device=device,
            quiet=as_json,
        )
    except Exception as exc:
        click.echo(f"Error running semantic segmentation: {exc}", err=True)
        sys.exit(1)

    payload = {
        "input": os.path.abspath(input_path),
        "model": os.path.abspath(model_path),
        "output": os.path.abspath(output),
    }
    if as_json:
        _emit_json(payload)
    else:
        click.echo(f"Semantic segmentation saved to: {output}")


@segment.command("sam")
@click.argument("input_path", type=click.Path(exists=True))
@click.option("--output", "-o", required=True, help="Output mask raster path.")
@click.option(
    "--model",
    "-m",
    default="facebook/sam-vit-huge",
    help="SAM model identifier.",
)
@click.option("--no-foreground", is_flag=True, help="Include background masks.")
@click.option("--no-unique", is_flag=True, help="Do not assign unique instance IDs.")
@click.option("--min-size", type=int, default=0, help="Minimum mask size in pixels.")
@click.option("--max-size", type=int, default=None, help="Maximum mask size in pixels.")
@click.option("--device", default=None, help="Compute device (cpu, cuda, mps).")
@click.option("--json", "as_json", is_flag=True, help="Output result summary as JSON.")
def segment_sam(
    input_path,
    output,
    model,
    no_foreground,
    no_unique,
    min_size,
    max_size,
    device,
    as_json,
):
    """Run automatic Segment Anything Model (SamGeo) segmentation on a raster."""
    from geoai.sam import SamGeo

    try:
        sam = SamGeo(model=model, automatic=True, device=device)
        sam.generate(
            source=input_path,
            output=output,
            foreground=not no_foreground,
            unique=not no_unique,
            min_size=min_size,
            max_size=max_size,
        )
    except Exception as exc:
        click.echo(f"Error running SAM segmentation: {exc}", err=True)
        sys.exit(1)

    payload = {
        "input": os.path.abspath(input_path),
        "output": os.path.abspath(output),
        "model": model,
    }
    if as_json:
        _emit_json(payload)
    else:
        click.echo(f"SAM segmentation saved to: {output}")


@segment.command("clean")
@click.argument("input_path", type=click.Path(exists=True))
@click.option("--output", "-o", required=True, help="Output cleaned mask raster path.")
@click.option(
    "--min-area",
    type=int,
    default=0,
    help="Minimum object area in pixels to retain.",
)
@click.option(
    "--fill-holes/--no-fill-holes",
    default=True,
    help="Fill interior holes in mask instances.",
)
@click.option(
    "--smooth/--no-smooth",
    default=False,
    help="Apply Gaussian smoothing to instance boundaries.",
)
@click.option("--json", "as_json", is_flag=True, help="Output result summary as JSON.")
def segment_clean(input_path, output, min_area, fill_holes, smooth, as_json):
    """Clean a raster segmentation mask (filter noise, fill holes, smooth)."""
    from geoai.utils import clean_instance_mask

    try:
        result = clean_instance_mask(
            input_path=input_path,
            output_path=output,
            min_area=min_area,
            fill_holes=fill_holes,
            smooth=smooth,
        )
    except Exception as exc:
        click.echo(f"Error cleaning segmentation mask: {exc}", err=True)
        sys.exit(1)

    payload = {
        "input": os.path.abspath(input_path),
        "output": os.path.abspath(str(result or output)),
    }
    if as_json:
        _emit_json(payload)
    else:
        click.echo(f"Cleaned mask saved to: {payload['output']}")


@main.group()
def detect():
    """Run object detection workflows."""
    pass


@detect.command("objects")
@click.argument("input_path", type=click.Path(exists=True))
@click.option(
    "--model",
    "-m",
    "model_path",
    required=True,
    type=click.Path(exists=True),
    help="Path to trained object detection model.",
)
@click.option("--output", "-o", required=True, help="Output raster/vector path.")
@click.option(
    "--num-classes",
    type=int,
    default=2,
    help="Number of classes including background.",
)
@click.option("--num-channels", type=int, default=3, help="Number of input bands.")
@click.option("--window-size", type=int, default=512, help="Sliding window size.")
@click.option("--overlap", type=int, default=256, help="Window overlap in pixels.")
@click.option(
    "--confidence",
    type=float,
    default=0.5,
    help="Confidence score threshold (0 to 1).",
)
@click.option("--batch-size", type=int, default=4, help="Inference batch size.")
@click.option("--device", default=None, help="Compute device (cpu, cuda, mps).")
@click.option("--json", "as_json", is_flag=True, help="Output result summary as JSON.")
def detect_objects(
    input_path,
    model_path,
    output,
    num_classes,
    num_channels,
    window_size,
    overlap,
    confidence,
    batch_size,
    device,
    as_json,
):
    """Run Mask R-CNN / TorchVision object detection on a raster."""
    from geoai.train import object_detection

    try:
        object_detection(
            input_path=input_path,
            output_path=output,
            model_path=model_path,
            window_size=window_size,
            overlap=overlap,
            confidence_threshold=confidence,
            batch_size=batch_size,
            num_channels=num_channels,
            num_classes=num_classes,
            device=device,
        )
    except Exception as exc:
        click.echo(f"Error running object detection: {exc}", err=True)
        sys.exit(1)

    payload = {
        "input": os.path.abspath(input_path),
        "model": os.path.abspath(model_path),
        "output": os.path.abspath(output),
    }
    if as_json:
        _emit_json(payload)
    else:
        click.echo(f"Object detection saved to: {output}")


@detect.command("rfdetr")
@click.argument("input_path", type=click.Path(exists=True))
@click.option("--output", "-o", required=True, help="Output vector detections path.")
@click.option("--model-variant", default="base", help="RF-DETR model variant.")
@click.option(
    "--pretrain-weights",
    default=None,
    help="Optional path to pretrained RF-DETR weights.",
)
@click.option(
    "--confidence",
    type=float,
    default=0.5,
    help="Confidence threshold (0 to 1).",
)
@click.option("--window-size", type=int, default=512, help="Sliding window size.")
@click.option("--overlap", type=int, default=128, help="Window overlap in pixels.")
@click.option("--batch-size", type=int, default=4, help="Inference batch size.")
@click.option("--device", default=None, help="Compute device (cpu, cuda, mps).")
@click.option("--json", "as_json", is_flag=True, help="Output result summary as JSON.")
def detect_rfdetr(
    input_path,
    output,
    model_variant,
    pretrain_weights,
    confidence,
    window_size,
    overlap,
    batch_size,
    device,
    as_json,
):
    """Run RF-DETR object detection on a raster."""
    from geoai.rfdetr import rfdetr_detect

    try:
        rfdetr_detect(
            input_path=input_path,
            output_path=output,
            model_variant=model_variant,
            pretrain_weights=pretrain_weights,
            confidence_threshold=confidence,
            window_size=window_size,
            overlap=overlap,
            batch_size=batch_size,
            device=device,
        )
    except Exception as exc:
        click.echo(f"Error running RF-DETR detection: {exc}", err=True)
        sys.exit(1)

    payload = {
        "input": os.path.abspath(input_path),
        "output": os.path.abspath(output),
        "model_variant": model_variant,
    }
    if as_json:
        _emit_json(payload)
    else:
        click.echo(f"RF-DETR detections saved to: {output}")


@detect.command("moondream")
@click.argument("input_path", type=click.Path(exists=True))
@click.option(
    "--prompt",
    "-p",
    required=True,
    help="Object type to detect (e.g., building, car, tree).",
)
@click.option("--output", "-o", default=None, help="Optional output GeoJSON path.")
@click.option(
    "--model",
    "-m",
    "model_name",
    default="vikhyatk/moondream2",
    help="Moondream model ID.",
)
@click.option("--device", default=None, help="Compute device (cpu, cuda, mps).")
@click.option("--json", "as_json", is_flag=True, help="Output detections as JSON.")
def detect_moondream(input_path, prompt, output, model_name, device, as_json):
    """Detect objects in imagery using Moondream VLM."""
    from geoai.moondream import moondream_detect

    try:
        result = moondream_detect(
            source=input_path,
            object_type=prompt,
            model_name=model_name,
            output_path=output,
            device=device,
        )
    except Exception as exc:
        click.echo(f"Error running Moondream detection: {exc}", err=True)
        sys.exit(1)

    objects = result.get("objects", []) if isinstance(result, dict) else []
    payload = {
        "input": os.path.abspath(input_path),
        "prompt": prompt,
        "output": os.path.abspath(output) if output else None,
        "count": len(objects),
        "objects": objects,
    }
    if as_json:
        _emit_json(payload)
    else:
        click.echo(f"Detected {len(objects)} '{prompt}' object(s).")
        if output:
            click.echo(f"Saved detections to: {output}")


@main.group()
def classify():
    """Run image classification workflows."""
    pass


@classify.command("predict")
@click.argument("input_path", type=click.Path(exists=True))
@click.option(
    "--model",
    "-m",
    "model_path",
    required=True,
    type=click.Path(exists=True),
    help="Path to trained classification model.",
)
@click.option("--output", "-o", required=True, help="Output classified raster path.")
@click.option("--chip-size", type=int, default=256, help="Chip size in pixels.")
@click.option("--overlap", type=int, default=0, help="Chip overlap in pixels.")
@click.option("--batch-size", type=int, default=16, help="Inference batch size.")
@click.option("--json", "as_json", is_flag=True, help="Output result summary as JSON.")
def classify_predict(
    input_path, model_path, output, chip_size, overlap, batch_size, as_json
):
    """Classify a raster image with a trained model."""
    from geoai.classify import classify_image

    try:
        classify_image(
            image_path=input_path,
            model_path=model_path,
            output_path=output,
            chip_size=chip_size,
            overlap=overlap,
            batch_size=batch_size,
        )
    except Exception as exc:
        click.echo(f"Error running classification: {exc}", err=True)
        sys.exit(1)

    payload = {
        "input": os.path.abspath(input_path),
        "model": os.path.abspath(model_path),
        "output": os.path.abspath(output),
    }
    if as_json:
        _emit_json(payload)
    else:
        click.echo(f"Classification saved to: {output}")


@main.group()
def change():
    """Run temporal change detection workflows."""
    pass


@change.command("detect")
@click.argument("image1", type=click.Path(exists=True))
@click.argument("image2", type=click.Path(exists=True))
@click.option("--output", "-o", required=True, help="Output change map raster path.")
@click.option(
    "--output-vector",
    default=None,
    help="Optional output vector path for change polygons.",
)
@click.option("--tile-size", type=int, default=512, help="Tile size in pixels.")
@click.option("--overlap", type=int, default=64, help="Tile overlap in pixels.")
@click.option(
    "--threshold",
    type=float,
    default=0.5,
    help="Change probability threshold (0 to 1).",
)
@click.option("--device", default=None, help="Compute device (cpu, cuda, mps).")
@click.option("--json", "as_json", is_flag=True, help="Output result summary as JSON.")
def change_detect(
    image1,
    image2,
    output,
    output_vector,
    tile_size,
    overlap,
    threshold,
    device,
    as_json,
):
    """Detect changes between two co-registered temporal images."""
    from geoai.change_detection import changestar_detect

    try:
        changestar_detect(
            image1_path=image1,
            image2_path=image2,
            output_change=output,
            output_vector=output_vector,
            tile_size=tile_size,
            overlap=overlap,
            threshold=threshold,
            device=device,
        )
    except Exception as exc:
        click.echo(f"Error running change detection: {exc}", err=True)
        sys.exit(1)

    payload = {
        "image1": os.path.abspath(image1),
        "image2": os.path.abspath(image2),
        "output": os.path.abspath(output),
        "output_vector": os.path.abspath(output_vector) if output_vector else None,
    }
    if as_json:
        _emit_json(payload)
    else:
        click.echo(f"Change detection saved to: {output}")


@main.group()
def raster():
    """Raster inspection, clipping, mosaicking, pansharpening, and vectorization."""
    pass


@raster.command("info")
@click.argument("filepath", type=click.Path(exists=True))
@click.option("--json", "as_json", is_flag=True, help="Output as JSON.")
def raster_info(filepath, as_json):
    """Display metadata for a raster file."""
    from geoai.utils import get_raster_info

    try:
        info_dict = get_raster_info(os.path.abspath(filepath))
    except Exception as exc:
        click.echo(f"Error reading raster info: {exc}", err=True)
        sys.exit(1)
    _emit_info(info_dict, as_json)


@raster.command("clip")
@click.argument("input_raster", type=click.Path(exists=True))
@click.option("--output", "-o", required=True, help="Output clipped raster path.")
@click.option(
    "--bbox",
    required=True,
    help="Bounding box as minx,miny,maxx,maxy.",
)
@click.option("--json", "as_json", is_flag=True, help="Output result summary as JSON.")
def raster_clip(input_raster, output, bbox, as_json):
    """Clip a raster to a bounding box."""
    from geoai.utils import clip_raster_by_bbox

    coords = _parse_bbox(bbox)
    try:
        clip_raster_by_bbox(
            input_raster=input_raster,
            output_raster=output,
            bbox=coords,
        )
    except Exception as exc:
        click.echo(f"Error clipping raster: {exc}", err=True)
        sys.exit(1)

    payload = {
        "input": os.path.abspath(input_raster),
        "output": os.path.abspath(output),
        "bbox": coords,
    }
    if as_json:
        _emit_json(payload)
    else:
        click.echo(f"Clipped raster saved to: {output}")


@raster.command("mosaic")
@click.argument("input_dir", type=click.Path(exists=True, file_okay=False))
@click.option("--output", "-o", required=True, help="Output mosaic GeoTIFF path.")
@click.option("--json", "as_json", is_flag=True, help="Output result summary as JSON.")
def raster_mosaic(input_dir, output, as_json):
    """Mosaic GeoTIFF files in a directory into a single GeoTIFF."""
    from geoai.utils import mosaic_geotiffs

    try:
        mosaic_result = mosaic_geotiffs(input_dir=input_dir, output_file=output)
    except Exception as exc:
        click.echo(f"Error mosaicking rasters: {exc}", err=True)
        sys.exit(1)

    if mosaic_result is False:
        click.echo(
            f"Error mosaicking rasters: no valid GeoTIFFs found in '{input_dir}'.",
            err=True,
        )
        sys.exit(1)

    payload = {
        "input_dir": os.path.abspath(input_dir),
        "output": os.path.abspath(output),
    }
    if as_json:
        _emit_json(payload)
    else:
        click.echo(f"Mosaic saved to: {output}")


@raster.command("to-vector")
@click.argument("input_path", type=click.Path(exists=True))
@click.option("--output", "-o", required=True, help="Output vector file path.")
@click.option("--threshold", type=float, default=0, help="Value threshold.")
@click.option("--min-area", type=float, default=0, help="Minimum polygon area.")
@click.option(
    "--simplify",
    "simplify_tolerance",
    type=float,
    default=None,
    help="Geometry simplification tolerance.",
)
@click.option("--json", "as_json", is_flag=True, help="Output result summary as JSON.")
def raster_to_vector_cmd(
    input_path, output, threshold, min_area, simplify_tolerance, as_json
):
    """Convert a raster mask to vector polygons."""
    from geoai.utils import raster_to_vector

    try:
        gdf = raster_to_vector(
            raster_path=input_path,
            output_path=output,
            threshold=threshold,
            min_area=min_area,
            simplify_tolerance=simplify_tolerance,
        )
    except Exception as exc:
        click.echo(f"Error vectorizing raster: {exc}", err=True)
        sys.exit(1)

    feature_count = len(gdf) if gdf is not None and hasattr(gdf, "__len__") else None
    payload = {
        "input": os.path.abspath(input_path),
        "output": os.path.abspath(output),
        "feature_count": feature_count,
    }
    if as_json:
        _emit_json(payload)
    else:
        click.echo(f"Vectorized raster saved to: {output}")


@raster.command("pansharpen")
@click.argument("ms_path", type=click.Path(exists=True))
@click.option(
    "--pan",
    required=True,
    type=click.Path(exists=True),
    help="Path to the higher-resolution panchromatic GeoTIFF.",
)
@click.option("--output", "-o", required=True, help="Output pansharpened GeoTIFF path.")
@click.option(
    "--method",
    type=click.Choice(["brovey", "ihs", "pca", "gram_schmidt"], case_sensitive=False),
    default="gram_schmidt",
    show_default=True,
    help="Pansharpening method.",
)
@click.option(
    "--bands",
    default=None,
    help="Comma-separated 1-based MS band indices to fuse (e.g. '1,2,3').",
)
@click.option(
    "--pan-band",
    type=int,
    default=1,
    show_default=True,
    help="1-based band index of the panchromatic raster.",
)
@click.option(
    "--weights",
    default=None,
    help="Weight preset (e.g. 'uniform', 'landsat8_rgbn') or comma-separated floats.",
)
@click.option(
    "--resampling",
    type=click.Choice(
        ["nearest", "bilinear", "cubic", "lanczos", "average"], case_sensitive=False
    ),
    default="cubic",
    show_default=True,
    help="Resampling method for aligning MS to PAN.",
)
@click.option(
    "--no-match-histogram",
    is_flag=True,
    help="Disable gain/offset histogram matching of PAN to MS statistics.",
)
@click.option(
    "--window-size",
    type=int,
    default=1024,
    show_default=True,
    help="Tile size in PAN pixels (0 to process in a single pass).",
)
@click.option(
    "--nodata",
    type=float,
    default=None,
    help="Fallback NoData value when input metadata is unset.",
)
@click.option(
    "--output-nodata",
    type=float,
    default=None,
    help="NoData value written to the output raster.",
)
@click.option(
    "--output-dtype",
    default=None,
    help="Output data type (e.g. 'float32', 'uint16').",
)
@click.option(
    "--clip-range",
    default=None,
    help="Clamp valid output values to 'min,max'.",
)
@click.option("--json", "as_json", is_flag=True, help="Output result summary as JSON.")
def raster_pansharpen(
    ms_path,
    pan,
    output,
    method,
    bands,
    pan_band,
    weights,
    resampling,
    no_match_histogram,
    window_size,
    nodata,
    output_nodata,
    output_dtype,
    clip_range,
    as_json,
):
    """Fuse a multispectral GeoTIFF with a higher-resolution panchromatic band."""
    from geoai.tools.pansharpen import pansharpen_image

    parsed_bands = _parse_int_list(bands, "--bands")
    parsed_weights = _parse_weights(weights)
    parsed_clip = _parse_clip_range(clip_range)
    if pan_band < 1:
        click.echo("Error: --pan-band must be >= 1.", err=True)
        sys.exit(1)
    if window_size < 0:
        click.echo("Error: --window-size must be >= 0.", err=True)
        sys.exit(1)

    for src in (ms_path, pan):
        if _paths_refer_to_same_file(output, src):
            click.echo(
                f"Error: output path '{output}' would overwrite an input raster.",
                err=True,
            )
            sys.exit(1)

    effective_window = None if window_size == 0 else window_size
    try:
        result_path = pansharpen_image(
            ms=ms_path,
            pan=pan,
            output_path=output,
            method=method.lower(),
            bands=parsed_bands,
            pan_band=pan_band,
            weights=parsed_weights,
            resampling=resampling.lower(),
            match_histogram=not no_match_histogram,
            window_size=effective_window,
            nodata=nodata,
            output_nodata=output_nodata,
            output_dtype=output_dtype,
            clip_range=parsed_clip,
        )
    except Exception as exc:
        click.echo(f"Error pansharpening raster: {exc}", err=True)
        sys.exit(1)

    payload = {
        "ms": os.path.abspath(ms_path),
        "pan": os.path.abspath(pan),
        "output": os.path.abspath(result_path),
        "method": method.lower(),
        "resampling": resampling.lower(),
    }
    if as_json:
        _emit_json(payload)
    else:
        click.echo(f"Pansharpened raster saved to: {result_path}")


@raster.command("pansharpen-eval")
@click.argument("fused_path", type=click.Path(exists=True))
@click.option(
    "--reference",
    "-r",
    required=True,
    type=click.Path(exists=True),
    help="Path to the reference multispectral GeoTIFF.",
)
@click.option(
    "--resolution-ratio",
    type=float,
    default=4.0,
    show_default=True,
    help="Ratio of MS pixel size to PAN pixel size (used in ERGAS).",
)
@click.option(
    "--bands",
    default=None,
    help="Comma-separated 1-based band indices to compare.",
)
@click.option(
    "--data-range",
    type=float,
    default=None,
    help="Dynamic range for PSNR and SSIM.",
)
@click.option(
    "--no-ssim",
    is_flag=True,
    help="Skip computing SSIM metrics.",
)
@click.option(
    "--output",
    "-o",
    default=None,
    help="Optional path to save the evaluation report as JSON.",
)
@click.option("--json", "as_json", is_flag=True, help="Output metrics as JSON.")
def raster_pansharpen_eval(
    fused_path,
    reference,
    resolution_ratio,
    bands,
    data_range,
    no_ssim,
    output,
    as_json,
):
    """Evaluate spectral and spatial fidelity of a pansharpened GeoTIFF."""
    from geoai.tools.pansharpen import evaluate_pansharpening

    parsed_bands = _parse_int_list(bands, "--bands")
    if resolution_ratio <= 0.0 or not math.isfinite(resolution_ratio):
        click.echo("Error: --resolution-ratio must be a finite number > 0.", err=True)
        sys.exit(1)
    if data_range is not None and (data_range <= 0.0 or not math.isfinite(data_range)):
        click.echo("Error: --data-range must be a finite number > 0.", err=True)
        sys.exit(1)

    if output:
        for src in (fused_path, reference):
            if _paths_refer_to_same_file(output, src):
                click.echo(
                    f"Error: output path '{output}' would overwrite an input file.",
                    err=True,
                )
                sys.exit(1)

    try:
        report = evaluate_pansharpening(
            fused=fused_path,
            reference=reference,
            resolution_ratio=resolution_ratio,
            data_range=data_range,
            bands=parsed_bands,
            compute_ssim=not no_ssim,
        )
    except Exception as exc:
        click.echo(f"Error evaluating pansharpening: {exc}", err=True)
        sys.exit(1)

    safe_report = _to_json_value(report)
    if output:
        try:
            parent = os.path.dirname(os.path.abspath(output))
            if parent:
                os.makedirs(parent, exist_ok=True)
            with open(output, "w", encoding="utf-8") as fh:
                json.dump(safe_report, fh, indent=2, allow_nan=False)
                fh.write("\n")
        except (OSError, ValueError) as exc:
            click.echo(f"Error writing report: {exc}", err=True)
            sys.exit(1)

    if as_json:
        _emit_json(safe_report)
    else:
        for key in ("sam", "ergas", "rmse", "psnr", "cc", "q_index", "ssim"):
            click.echo(f"{key}: {safe_report.get(key)}")
        click.echo(f"valid_pixels: {safe_report.get('valid_pixels')}")
        if output:
            click.echo(f"Report saved to: {output}")


@main.group()
def vector():
    """Vector inspection, regularization, smoothing, and geometric properties."""
    pass


@vector.command("info")
@click.argument("filepath", type=click.Path(exists=True))
@click.option("--json", "as_json", is_flag=True, help="Output as JSON.")
def vector_info(filepath, as_json):
    """Display metadata for a vector file."""
    from geoai.utils import get_vector_info

    try:
        info_dict = get_vector_info(os.path.abspath(filepath))
    except Exception as exc:
        click.echo(f"Error reading vector info: {exc}", err=True)
        sys.exit(1)
    _emit_info(info_dict, as_json)


@vector.command("regularize")
@click.argument("input_path", type=click.Path(exists=True))
@click.option("--output", "-o", required=True, help="Output regularized vector path.")
@click.option(
    "--parallel-threshold",
    type=float,
    default=1.0,
    help="Parallelism threshold for building regularization.",
)
@click.option(
    "--simplify-tolerance",
    type=float,
    default=0.5,
    help="Simplification tolerance before regularization.",
)
@click.option("--json", "as_json", is_flag=True, help="Output result summary as JSON.")
def vector_regularize(
    input_path, output, parallel_threshold, simplify_tolerance, as_json
):
    """Regularize polygon footprints (e.g., buildings)."""
    from geoai.utils import regularize

    try:
        gdf = regularize(
            data=input_path,
            parallel_threshold=parallel_threshold,
            simplify_tolerance=simplify_tolerance,
            output_path=output,
        )
    except Exception as exc:
        click.echo(f"Error regularizing vector: {exc}", err=True)
        sys.exit(1)

    feature_count = len(gdf) if gdf is not None and hasattr(gdf, "__len__") else None
    payload = {
        "input": os.path.abspath(input_path),
        "output": os.path.abspath(output),
        "feature_count": feature_count,
    }
    if as_json:
        _emit_json(payload)
    else:
        click.echo(f"Regularized vector saved to: {output}")


@vector.command("smooth")
@click.argument("input_path", type=click.Path(exists=True))
@click.option("--output", "-o", required=True, help="Output smoothed vector path.")
@click.option(
    "--iterations",
    type=int,
    default=3,
    help="Number of Chaikin smoothing iterations.",
)
@click.option("--json", "as_json", is_flag=True, help="Output result summary as JSON.")
def vector_smooth(input_path, output, iterations, as_json):
    """Smooth vector polygon boundaries."""
    from geoai.utils import smooth_vector

    try:
        gdf = smooth_vector(
            vector_data=input_path,
            output_path=output,
            smooth_iterations=iterations,
        )
    except Exception as exc:
        click.echo(f"Error smoothing vector: {exc}", err=True)
        sys.exit(1)

    feature_count = len(gdf) if gdf is not None and hasattr(gdf, "__len__") else None
    payload = {
        "input": os.path.abspath(input_path),
        "output": os.path.abspath(output),
        "feature_count": feature_count,
    }
    if as_json:
        _emit_json(payload)
    else:
        click.echo(f"Smoothed vector saved to: {output}")


@vector.command("properties")
@click.argument("input_path", type=click.Path(exists=True))
@click.option(
    "--output",
    "-o",
    default=None,
    help="Optional output vector path to save enriched features.",
)
@click.option("--area-unit", default="m2", help="Area unit (e.g., m2, km2, ha).")
@click.option("--length-unit", default="m", help="Length unit (e.g., m, km).")
@click.option("--json", "as_json", is_flag=True, help="Output summary as JSON.")
def vector_properties(input_path, output, area_unit, length_unit, as_json):
    """Compute geometric properties (area, length, compactness, etc.) on vector features."""
    from geoai.utils import add_geometric_properties

    try:
        gdf = add_geometric_properties(
            data=input_path,
            area_unit=area_unit,
            length_unit=length_unit,
        )
        if output and gdf is not None and hasattr(gdf, "to_file"):
            gdf.to_file(output)
    except Exception as exc:
        click.echo(f"Error computing geometric properties: {exc}", err=True)
        sys.exit(1)

    columns = (
        [str(c) for c in gdf.columns if c != "geometry"]
        if gdf is not None and hasattr(gdf, "columns")
        else []
    )
    payload = {
        "input": os.path.abspath(input_path),
        "output": os.path.abspath(output) if output else None,
        "feature_count": len(gdf) if gdf is not None and hasattr(gdf, "__len__") else 0,
        "columns": columns,
    }
    if as_json:
        _emit_json(payload)
    else:
        click.echo(
            f"Computed properties for {payload['feature_count']} feature(s): {', '.join(columns)}"
        )
        if output:
            click.echo(f"Saved enriched vector to: {output}")


if __name__ == "__main__":
    main()
