#!/usr/bin/env python3
"""One-shot worker process for running geoai tasks outside the QGIS process."""

from __future__ import annotations

import json
import logging
import os
import shutil
import signal
import sys
import tempfile
import threading
import traceback
from contextlib import contextmanager, redirect_stdout
from typing import Any, Callable, Dict

try:
    from .worker_common import collect_worker_metrics as _collect_worker_metrics
except ImportError:
    from worker_common import collect_worker_metrics as _collect_worker_metrics

try:
    from ..core import accuracy_utils as _accuracy_utils
except ImportError:
    _core_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), "core")
    if _core_dir not in sys.path:
        sys.path.insert(0, _core_dir)
    import accuracy_utils as _accuracy_utils

_PROTO_STDOUT = sys.stdout
_EMIT_LOCK = threading.Lock()


def _emit(message: Dict[str, Any]) -> None:
    with _EMIT_LOCK:
        print(json.dumps(message), file=_PROTO_STDOUT, flush=True)


def _emit_metrics() -> None:
    payload: Dict[str, Any] = {"type": "metrics"}
    payload.update(_collect_worker_metrics())
    _emit(payload)


def _progress(message: str) -> None:
    _emit({"type": "progress", "message": message})


def _ok(result: Any) -> None:
    _emit({"type": "ok", "result": result})


def _error(message: str) -> None:
    _emit({"type": "error", "message": message})


class _ProgressStdout:
    """Capture printed output and re-emit line-by-line as progress events."""

    def __init__(self, callback: Callable[[str], None]):
        self._callback = callback
        self._buf = ""

    def write(self, text: str) -> int:
        self._buf += text
        while "\n" in self._buf:
            line, self._buf = self._buf.split("\n", 1)
            if line.strip():
                self._callback(line)
        return len(text)

    def flush(self) -> None:
        if self._buf.strip():
            self._callback(self._buf)
        self._buf = ""


class _ProgressLoggingHandler(logging.Handler):
    """Route logging output through the progress callback."""

    def __init__(self, callback: Callable[[str], None]):
        super().__init__()
        self._callback = callback

    def emit(self, record: logging.LogRecord) -> None:
        try:
            msg = self.format(record)
            self._callback(msg)
        except Exception:
            self.handleError(record)


def _run_with_progress(fn: Callable[[], Any]) -> Any:
    old_stdout = sys.stdout
    sys.stdout = _ProgressStdout(_progress)

    # Capture logging output (logger.info, etc.) that would otherwise be lost
    log_handler = _ProgressLoggingHandler(_progress)
    log_handler.setLevel(logging.INFO)
    root_logger = logging.getLogger()
    original_level = root_logger.level
    if root_logger.level > logging.INFO:
        root_logger.setLevel(logging.INFO)
    root_logger.addHandler(log_handler)

    try:
        return fn()
    finally:
        try:
            sys.stdout.flush()
        except Exception:
            pass
        sys.stdout = old_stdout
        root_logger.removeHandler(log_handler)
        root_logger.setLevel(original_level)


def _run_cancellable(fn: Callable[[], Any]) -> Any:
    """Run ``fn`` so that SIGTERM unwinds the stack instead of killing outright.

    Cancelling a task terminates this process. Turning the first SIGTERM into
    ``SystemExit`` lets the geoai functions roll back a partly published output
    set and remove their staging files. Further SIGTERMs are ignored while that
    runs; the parent still kills the process if it takes too long. Windows
    terminates processes without a signal, so there this has no effect.

    Args:
        fn: Callable to run with progress forwarding.

    Returns:
        The return value of ``fn``.
    """
    if threading.current_thread() is not threading.main_thread():
        return _run_with_progress(fn)

    def _on_sigterm(signum: int, _frame: Any) -> None:
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        raise SystemExit(128 + signum)

    previous = signal.signal(signal.SIGTERM, _on_sigterm)
    try:
        return _run_with_progress(fn)
    finally:
        if signal.getsignal(signal.SIGTERM) is _on_sigterm:
            signal.signal(signal.SIGTERM, previous)


def _geoai():
    import geoai

    return geoai


def _driver_for_path(path: str):
    lower = path.lower()
    if lower.endswith(".geojson"):
        return "GeoJSON"
    if lower.endswith(".gpkg"):
        return "GPKG"
    if lower.endswith(".shp"):
        return "ESRI Shapefile"
    return None


def _task_train_segmentation_model(params: Dict[str, Any]) -> Dict[str, Any]:
    geoai = _geoai()
    _progress("Starting training...")
    _run_with_progress(lambda: geoai.train_segmentation_model(**params))
    model_path = os.path.join(params["output_dir"], "best_model.pth")
    return {"model_path": model_path}


def _task_train_instance_segmentation_model(params: Dict[str, Any]) -> Dict[str, Any]:
    geoai = _geoai()
    _progress("Starting Mask R-CNN training...")
    _run_with_progress(lambda: geoai.train_instance_segmentation_model(**params))
    model_path = os.path.join(params["output_dir"], "best_model.pth")
    return {"model_path": model_path}


def _task_export_geotiff_tiles(params: Dict[str, Any]) -> Dict[str, Any]:
    from geoai.utils.training import export_geotiff_tiles

    export_params = dict(params)
    in_class_layer = export_params.pop("in_class_layer", None)
    in_class_where = export_params.pop("in_class_where", None)
    in_class_data = export_params.get("in_class_data")

    _progress("Exporting tiles...")
    if in_class_data and (in_class_layer or in_class_where):
        import geopandas as gpd

        read_kwargs: Dict[str, Any] = {}
        if in_class_layer:
            read_kwargs["layer"] = in_class_layer
        if in_class_where:
            read_kwargs["where"] = in_class_where
        with _temp_dir_ignore_cleanup_errors() as tmp_dir:
            filtered_path = os.path.join(tmp_dir, "selected_labels.gpkg")
            gdf = gpd.read_file(in_class_data, **read_kwargs)
            gdf.to_file(filtered_path, driver="GPKG")
            export_params["in_class_data"] = filtered_path
            _run_with_progress(lambda: export_geotiff_tiles(**export_params))
    else:
        _run_with_progress(lambda: export_geotiff_tiles(**export_params))
    return {"output_dir": params["out_folder"]}


def _task_semantic_segmentation(params: Dict[str, Any]) -> Dict[str, Any]:
    geoai = _geoai()
    _progress("Running inference...")
    _run_with_progress(lambda: geoai.semantic_segmentation(**params))
    return {"output_path": params["output_path"]}


def _task_object_detection(params: Dict[str, Any]) -> Dict[str, Any]:
    geoai = _geoai()
    _progress("Running object detection inference...")
    _run_with_progress(lambda: geoai.object_detection(**params))
    return {"output_path": params["output_path"]}


def _task_image_classification(params: Dict[str, Any]) -> Dict[str, Any]:
    from geoai.classify import classify_image

    _progress("Running image classification...")
    result_path = _run_with_progress(lambda: classify_image(**params))
    return {"output_path": result_path or params.get("output_path", "")}


def _task_regularize_buildings(params: Dict[str, Any]) -> Dict[str, Any]:
    from geoai.utils.geometry import regularize

    input_path = params["input_path"]
    output_path = params["output_path"]
    layer = params.get("layer")
    where = params.get("where")
    reg_kwargs = {
        k: v
        for k, v in params.items()
        if k not in ("input_path", "output_path", "layer", "where")
    }
    _progress("Regularizing building footprints...")

    def _run():
        data: Any = input_path
        if layer or where:
            import geopandas as gpd

            read_kwargs: Dict[str, Any] = {}
            if layer:
                read_kwargs["layer"] = layer
            if where:
                read_kwargs["where"] = where
            data = gpd.read_file(input_path, **read_kwargs)
        try:
            return regularize(data=data, output_path=output_path, **reg_kwargs)
        except ImportError as exc:
            if "buildingregulariser" in str(exc).lower():
                raise ImportError(
                    "Building regularization requires the optional "
                    "'buildingregulariser' package in the GeoAI virtual "
                    "environment. Install it with: pip install buildingregulariser "
                    "(or pip install 'geoai-py[building]')."
                ) from exc
            raise

    _run_with_progress(_run)
    return {"output_path": output_path}


def _count_positive_labels(data) -> int:
    """Count distinct positive instance IDs in a label raster band."""
    if getattr(data, "size", 0) == 0:
        return 0
    try:
        import numpy as np

        return int(np.count_nonzero(np.unique(data) > 0))
    except ImportError:
        values = data.ravel() if hasattr(data, "ravel") else data
        return len({v for v in values if v > 0})


def _task_instance_segmentation(params: Dict[str, Any]) -> Dict[str, Any]:
    geoai = _geoai()
    _progress("Running instance segmentation inference...")
    _run_with_progress(lambda: geoai.instance_segmentation(**params))
    output_path = params["output_path"]
    num_instances = None
    try:
        import rasterio

        if os.path.exists(output_path):
            with rasterio.open(output_path) as src:
                data = src.read(1)
                num_instances = _count_positive_labels(data)
    except Exception:
        num_instances = None
    return {"output_path": output_path, "num_instances": num_instances}


def _task_clip_raster_by_bbox(params: Dict[str, Any]) -> Dict[str, Any]:
    from geoai.utils.raster import clip_raster_by_bbox

    _progress("Clipping raster to inference range...")
    output_path = clip_raster_by_bbox(**params)
    return {"output_path": output_path}


def _task_raster_to_vector(params: Dict[str, Any]) -> Dict[str, Any]:
    from geoai.utils.raster import raster_to_vector

    mask_path = params["mask_path"]
    output_path = params["output_path"]
    min_area = params.get("min_area") or 0
    output_format = params.get("output_format", "geojson")
    simplify_tolerance = params.get("simplify_tolerance")

    _progress("Converting raster to vector...")
    raster_to_vector(
        mask_path,
        output_path=output_path,
        min_area=min_area,
        simplify_tolerance=simplify_tolerance,
        output_format=output_format,
    )
    return {"output_path": output_path}


def _task_vectorize_mask(params: Dict[str, Any]) -> Dict[str, Any]:
    from geoai.utils.geometry import orthogonalize
    from geoai.utils.vector import add_geometric_properties

    mask_path = params["mask_path"]
    output_path = params["output_path"]
    epsilon = params.get("epsilon", 2.0)
    min_area = params.get("min_area")

    _progress("Vectorizing mask...")
    gdf = orthogonalize(mask_path, output_path, epsilon=epsilon)

    if min_area is not None and min_area > 0:
        _progress(f"Filtering by area (min: {min_area})...")
        gdf = add_geometric_properties(gdf, area_unit="m2")
        gdf = gdf[gdf["area_m2"] >= min_area]
        driver = _driver_for_path(output_path)
        gdf.to_file(output_path, driver=driver)

    return {"output_path": output_path}


def _task_smooth_vector(params: Dict[str, Any]) -> Dict[str, Any]:
    from geoai.utils.raster import raster_to_vector
    from geoai.utils.vector import smooth_vector

    mask_path = params["mask_path"]
    output_path = params["output_path"]
    smooth_iterations = params.get("smooth_iterations", 3)
    min_area = params.get("min_area")
    simplify_tolerance = params.get("simplify_tolerance")

    _progress("Converting raster to vector...")
    min_area_value = min_area if min_area is not None else 0
    gdf = raster_to_vector(
        mask_path,
        min_area=min_area_value,
        simplify_tolerance=simplify_tolerance,
    )

    _progress(f"Smoothing vector (iterations: {smooth_iterations})...")
    smooth_vector(
        gdf,
        smooth_iterations=smooth_iterations,
        output_path=output_path,
    )
    return {"output_path": output_path}


def _task_segment_water(params: Dict[str, Any]) -> Dict[str, Any]:
    geoai = _geoai()
    _progress("Starting water segmentation...")
    result = _run_with_progress(lambda: geoai.segment_water(**params))

    input_path = params["input_path"]
    output_raster = params.get("output_raster")
    output_vector = params.get("output_vector") or ""

    if isinstance(result, str):
        final_raster = result
    elif output_raster:
        final_raster = output_raster
    else:
        stem = os.path.splitext(input_path)[0]
        final_raster = f"{stem}_water_mask.tif"

    return {"output_raster": final_raster, "output_vector": output_vector}


@contextmanager
def _temp_dir_ignore_cleanup_errors():
    """Create a temporary directory and ignore cleanup errors (Python 3.9 compatible)."""
    tmp_dir = tempfile.mkdtemp()
    try:
        yield tmp_dir
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def _task_detect_changes(params: Dict[str, Any]) -> Dict[str, Any]:
    from geoai.change_detection import ChangeDetection
    from geoai.utils.raster import raster_to_vector

    output_raster = params["output_raster"]
    output_vector = params["output_vector"]

    # Create missing folders now, so a bad path fails before the slow steps.
    # geoai-py 0.43.1 and older don't create the SAM checkpoint folder before
    # downloading, so make the one download_checkpoint() uses.
    folders = [
        os.environ.get(
            "TORCH_HOME", os.path.expanduser("~/.cache/torch/hub/checkpoints")
        ),
        os.path.dirname(output_raster),
        os.path.dirname(output_vector),
    ]
    for folder in folders:
        if folder:
            os.makedirs(folder, exist_ok=True)

    _progress(f"Loading AnyChange (SAM {params['sam_model_type']})...")
    detector = _run_with_progress(
        lambda: ChangeDetection(sam_model_type=params["sam_model_type"])
    )
    detector.set_hyperparameters(
        change_confidence_threshold=params["change_confidence_threshold"],
        auto_threshold=params["auto_threshold"],
    )

    # The instance raster (and the score raster detect_changes writes next to
    # it) only feed the polygons, so keep them out of the user's folders.
    with _temp_dir_ignore_cleanup_errors() as tmp_dir:
        # Each change instance has its own ID here, so it becomes its own polygon.
        instance_raster = (
            os.path.join(tmp_dir, "instances.tif") if output_vector else None
        )

        _progress("Detecting changes...")
        _run_with_progress(
            lambda: detector.detect_changes(
                params["before_path"],
                params["after_path"],
                output_path=output_raster,
                return_results=False,
                export_instance_masks=bool(output_vector),
                instance_masks_output_path=instance_raster,
            )
        )

        if output_vector:
            _progress("Converting change instances to polygons...")
            raster_to_vector(
                instance_raster,
                output_path=output_vector,
                min_area=params["min_area"],
            )

    return {"output_raster": output_raster, "output_vector": output_vector}


def _task_detect_changestar(params: Dict[str, Any]) -> Dict[str, Any]:
    """Run ChangeStar without importing its ML stack in the QGIS process."""
    from geoai.change_detection import ChangeStarDetection
    from geoai.utils.raster import raster_to_vector

    output_raster = params["output_raster"]
    output_vector = params["output_vector"]
    for path in (output_raster, output_vector):
        folder = os.path.dirname(path)
        if folder:
            os.makedirs(folder, exist_ok=True)

    _progress(f"Loading ChangeStar ({params['model_name']})...")
    detector = _run_with_progress(
        lambda: ChangeStarDetection(model_name=params["model_name"])
    )
    _progress("Detecting building changes...")
    _run_with_progress(
        lambda: detector.predict(
            params["before_path"],
            params["after_path"],
            output_change=output_raster,
            tile_size=params["tile_size"],
            overlap=params["overlap"],
            threshold=params["threshold"],
        )
    )

    if output_vector:
        _progress("Converting building changes to polygons...")
        raster_to_vector(
            output_raster,
            output_path=output_vector,
            min_area=params["min_area"],
        )

    return {"output_raster": output_raster, "output_vector": output_vector}


def _redact(text: Any, secret: str) -> str:
    """Replace every occurrence of ``secret`` in ``text`` with ``***``.

    Args:
        text: Message that might contain the secret.
        secret: The secret (an access token).

    Returns:
        The redacted message.
    """
    text = "" if text is None else str(text)
    return text.replace(secret, "***") if secret else text


def _huggingface_hub():
    """Import ``huggingface_hub`` from the plugin environment.

    Returns:
        The ``huggingface_hub`` module.

    Raises:
        RuntimeError: If the package is not installed.
    """
    try:
        import huggingface_hub
    except ImportError:
        raise RuntimeError(
            "huggingface_hub is not installed in the plugin environment. "
            "Reinstall the plugin dependencies."
        ) from None
    return huggingface_hub


def _hf_token_files(hub) -> list:
    """List the files where ``huggingface_hub`` stores access tokens.

    Args:
        hub: The ``huggingface_hub`` module.

    Returns:
        Paths of the active token file and the stored-tokens file (those the
        installed version defines, honoring ``HF_HOME``/``HF_TOKEN_PATH``).
    """
    paths = []
    constants = getattr(hub, "constants", None)
    for name in ("HF_TOKEN_PATH", "HF_STORED_TOKENS_PATH"):
        value = getattr(constants, name, None) if constants is not None else None
        if value:
            paths.append(str(value))
    return paths


def _restrict_token_files(hub) -> None:
    """Make the saved token files readable only by their owner (best effort).

    Does nothing on Windows, where POSIX modes do not apply.

    Args:
        hub: The ``huggingface_hub`` module.
    """
    if os.name == "nt":
        return
    for path in _hf_token_files(hub):
        try:
            if os.path.isfile(path):
                os.chmod(path, 0o600)
        except OSError:
            pass


def _task_hf_login(params: Dict[str, Any]) -> Dict[str, Any]:
    """Save a Hugging Face access token for the plugin environment.

    Equivalent to ``hf auth login`` (the token is written to the Hugging Face
    token cache, not to git credentials). On POSIX systems the token files are
    created with mode 0600 and tightened to 0600 if they already existed. The
    token is never included in progress messages, results or errors.

    Args:
        params: ``{"token": <access token>}``.

    Returns:
        ``{"logged_in": True, "user": <user name or None>}``. ``user`` is None
        when the token was saved but the account name could not be looked up.

    Raises:
        ValueError: If no token was given.
        RuntimeError: If the token could not be validated or saved (message
            redacted).
    """
    token = str(params.get("token") or "").strip()
    if not token:
        raise ValueError("No Hugging Face token was provided.")
    hub = _huggingface_hub()
    old_umask = os.umask(0o077) if os.name != "nt" else None
    try:
        # Libraries may print; stdout is the JSON protocol channel.
        with redirect_stdout(sys.stderr):
            hub.login(token=token, add_to_git_credential=False)
    except Exception as exc:
        raise RuntimeError(
            f"Hugging Face login failed: {_redact(exc, token)}"
        ) from None
    finally:
        if old_umask is not None:
            os.umask(old_umask)
    _restrict_token_files(hub)

    # The token is saved now; a failed name lookup is not a login failure.
    user = None
    try:
        with redirect_stdout(sys.stderr):
            info = hub.whoami(token=token)
        if isinstance(info, dict):
            user = info.get("name")
    except Exception:
        user = None
    return {"logged_in": True, "user": user}


def _task_hf_whoami(params: Dict[str, Any]) -> Dict[str, Any]:
    """Report which Hugging Face account the plugin environment uses.

    Args:
        params: Unused.

    Returns:
        ``{"logged_in": bool, "user": name or None, "credentials_found": bool,
        "message": str}``. ``credentials_found`` is True when a token is stored or
        set through ``HF_TOKEN`` even if it could not be verified.
    """
    hub = _huggingface_hub()
    get_token = getattr(hub, "get_token", None)
    token = None
    if callable(get_token):
        try:
            token = get_token()
        except Exception:
            token = None
    if not token:
        return {
            "logged_in": False,
            "user": None,
            "credentials_found": False,
            "message": "Not logged in to Hugging Face.",
        }
    try:
        with redirect_stdout(sys.stderr):
            info = hub.whoami(token=token)
    except Exception as exc:
        return {
            "logged_in": False,
            "user": None,
            "credentials_found": True,
            "message": "A Hugging Face token is set but could not be verified: "
            + _redact(exc, token),
        }
    user = info.get("name") if isinstance(info, dict) else None
    return {
        "logged_in": True,
        "user": user,
        "credentials_found": True,
        "message": f"Logged in to Hugging Face as {user}.",
    }


def _load_aligned_probability_raster(ground_truth_path: str, probabilities_path: str):
    """Load an aligned 1-band or multi-band probability raster as float64."""
    import numpy as np
    import rasterio

    from geoai.utils.metrics import _validate_raster_alignment

    with (
        rasterio.open(ground_truth_path) as gt_src,
        rasterio.open(probabilities_path) as prob_src,
    ):
        if (prob_src.height, prob_src.width) != (gt_src.height, gt_src.width):
            raise ValueError(
                f"Probability raster shape {(prob_src.height, prob_src.width)} "
                f"does not match ground-truth shape {(gt_src.height, gt_src.width)}."
            )
        _validate_raster_alignment(gt_src, prob_src, require_crs=True)
        if prob_src.count == 1:
            prob_masked = prob_src.read(1, masked=True)
            prob_arr = np.ma.filled(prob_masked.astype(np.float64), np.nan)
            return prob_arr, None
        prob_masked = prob_src.read(masked=True)
        prob_arr = np.ma.filled(prob_masked.astype(np.float64), np.nan)
        return prob_arr, 0


def _fmt_metric(value: Any) -> str:
    """Format a metric for a progress line.

    Args:
        value: Metric value, or None when it is undefined.

    Returns:
        The value with four decimals, or ``"n/a"`` for None.
    """
    return "n/a" if value is None else f"{value:.4f}"


def _task_compute_confusion_matrix_report(params: Dict[str, Any]) -> Dict[str, Any]:
    """Compute a pixel confusion-matrix accuracy report on raster layers."""
    from geoai.utils.metrics import compute_confusion_matrix_report

    ground_truth_path = params["ground_truth_path"]
    prediction_path = params["prediction_path"]
    probabilities_path = params.get("probabilities_path") or None
    band = int(params.get("band", 1))
    num_classes = params.get("num_classes")
    class_names = params.get("class_names")
    ignore_index = params.get("ignore_index")
    n_bins = int(params.get("n_bins", 10))
    boundary_tolerance = params.get("boundary_tolerance", 2)
    output_json = params.get("output_json") or ""
    output_csv = params.get("output_csv") or ""

    _accuracy_utils.validate_output_paths(
        [ground_truth_path, prediction_path, probabilities_path],
        [output_json, output_csv],
    )

    prob_arr = None
    prob_channel_axis = None
    if probabilities_path:
        _progress("Loading probability raster for ECE...")
        prob_arr, prob_channel_axis = _load_aligned_probability_raster(
            ground_truth_path, probabilities_path
        )

    _progress("Computing raster confusion matrix and accuracy metrics...")
    raw_report = _run_with_progress(
        lambda: compute_confusion_matrix_report(
            ground_truth=ground_truth_path,
            prediction=prediction_path,
            num_classes=num_classes,
            class_names=class_names,
            ignore_index=ignore_index,
            probabilities=prob_arr,
            n_bins=n_bins,
            boundary_tolerance=boundary_tolerance,
            band=band,
            prob_channel_axis=prob_channel_axis,
        )
    )
    report = _accuracy_utils.serialize_accuracy_report(raw_report)

    if output_json:
        _accuracy_utils.write_accuracy_json(report, output_json)
    if output_csv:
        _accuracy_utils.write_raster_accuracy_csv(report, output_csv)

    summary = (
        f"OA={_fmt_metric(report.get('overall_accuracy'))}, "
        f"Kappa={_fmt_metric(report.get('cohen_kappa'))}, "
        f"mIoU={_fmt_metric(report.get('mean_iou'))}, "
        f"mF1={_fmt_metric(report.get('mean_f1'))}"
    )
    if report.get("ece") is not None:
        summary += f", ECE={_fmt_metric(report['ece'])}"
    _progress(f"Raster accuracy complete: {summary}")
    return {
        "report": report,
        "output_json": output_json,
        "output_csv": output_csv,
    }


def _write_diagnostic_vector(
    pred_gdf: Any,
    gt_gdf: Any,
    matches: list,
    output_path: str,
    *,
    pred_class_col: Any = None,
    gt_class_col: Any = None,
) -> str:
    """Export TP / FP / FN diagnostic polygons to *output_path*."""
    import geopandas as gpd
    import pandas as pd
    from shapely import make_valid

    from geoai.utils.metrics import _extract_polygonal_geometry

    pred = pred_gdf.copy()
    gt = gt_gdf.copy()
    if pred.crs is not None and gt.crs is not None and pred.crs != gt.crs:
        if gt.crs.is_geographic and not pred.crs.is_geographic:
            gt = gt.to_crs(pred.crs)
        else:
            pred = pred.to_crs(gt.crs)
    target_crs = gt.crs if gt.crs is not None else pred.crs

    def _clean_rows(df: Any, col: Any) -> Dict[int, Dict[str, Any]]:
        rows: Dict[int, Dict[str, Any]] = {}
        for idx in range(len(df)):
            geom = df.geometry.iloc[idx]
            if geom is None or geom.is_empty:
                continue
            if not geom.is_valid:
                geom = make_valid(geom)
            geom = _extract_polygonal_geometry(geom)
            if geom is None:
                continue
            cls_val = None
            if col is not None and col in df.columns:
                raw_val = df[col].iloc[idx]
                if not pd.isna(raw_val):
                    cls_val = (
                        raw_val.item() if hasattr(raw_val, "item") else str(raw_val)
                    )
            rows[idx] = {"geometry": geom, "class_label": cls_val}
        return rows

    pred_rows = _clean_rows(pred, pred_class_col)
    gt_rows = _clean_rows(gt, gt_class_col)

    matched_pred: Dict[int, Dict[str, Any]] = {}
    matched_gt: set = set()
    for match in matches or []:
        p_idx = int(match["pred_index"])
        g_idx = int(match["gt_index"])
        matched_pred[p_idx] = match
        matched_gt.add(g_idx)

    records = []
    for p_idx in sorted(pred_rows.keys()):
        info = pred_rows[p_idx]
        if p_idx in matched_pred:
            m = matched_pred[p_idx]
            cls_label = m.get("class", info["class_label"])
            records.append(
                {
                    "status": "TP",
                    "source": "prediction",
                    "pred_index": p_idx,
                    "gt_index": int(m["gt_index"]),
                    "match_iou": float(m["iou"]),
                    "hausdorff_dist": (
                        float(m["hausdorff_distance"])
                        if m.get("hausdorff_distance") is not None
                        else None
                    ),
                    "class_label": "" if cls_label is None else str(cls_label),
                    "geometry": info["geometry"],
                }
            )
        else:
            cls_label = info["class_label"]
            records.append(
                {
                    "status": "FP",
                    "source": "prediction",
                    "pred_index": p_idx,
                    "gt_index": -1,
                    "match_iou": None,
                    "hausdorff_dist": None,
                    "class_label": "" if cls_label is None else str(cls_label),
                    "geometry": info["geometry"],
                }
            )
    for g_idx in sorted(gt_rows.keys()):
        if g_idx in matched_gt:
            continue
        info = gt_rows[g_idx]
        cls_label = info["class_label"]
        records.append(
            {
                "status": "FN",
                "source": "ground_truth",
                "pred_index": -1,
                "gt_index": g_idx,
                "match_iou": None,
                "hausdorff_dist": None,
                "class_label": "" if cls_label is None else str(cls_label),
                "geometry": info["geometry"],
            }
        )

    if records:
        diag_gdf = gpd.GeoDataFrame(records, crs=target_crs)
    else:
        diag_gdf = gpd.GeoDataFrame(
            {
                "status": pd.Series(dtype="object"),
                "source": pd.Series(dtype="object"),
                "pred_index": pd.Series(dtype="int64"),
                "gt_index": pd.Series(dtype="int64"),
                "match_iou": pd.Series(dtype="float64"),
                "hausdorff_dist": pd.Series(dtype="float64"),
                "class_label": pd.Series(dtype="object"),
            },
            geometry=gpd.GeoSeries([], dtype="geometry", crs=target_crs),
        )

    target = os.path.abspath(output_path)
    parent = os.path.dirname(target)
    if parent:
        os.makedirs(parent, exist_ok=True)
    driver = _driver_for_path(target)
    save_kwargs: Dict[str, Any] = {"driver": driver} if driver else {}
    diag_gdf.to_file(target, **save_kwargs)
    return output_path


def _check_class_types(pred_gdf: Any, gt_gdf: Any, pred_col: Any, gt_col: Any) -> None:
    """Reject numeric vs. text class fields, whose values can never match.

    Args:
        pred_gdf: Prediction GeoDataFrame.
        gt_gdf: Ground-truth GeoDataFrame.
        pred_col: Prediction class column, or None.
        gt_col: Ground-truth class column, or None.

    Raises:
        ValueError: If one class column is numeric and the other is not.
    """
    from pandas.api.types import is_numeric_dtype

    if pred_col not in pred_gdf.columns or gt_col not in gt_gdf.columns:
        return
    if pred_gdf.empty or gt_gdf.empty:
        return
    pred_numeric = is_numeric_dtype(pred_gdf[pred_col])
    if pred_numeric != is_numeric_dtype(gt_gdf[gt_col]):
        kinds = ("numeric", "text") if pred_numeric else ("text", "numeric")
        raise ValueError(
            f"Class fields have different types: prediction '{pred_col}' is "
            f"{kinds[0]} but ground truth '{gt_col}' is {kinds[1]}. Convert one "
            "of them so the class values can match."
        )


def _task_evaluate_vector_predictions(params: Dict[str, Any]) -> Dict[str, Any]:
    """Evaluate predicted vector polygons against ground-truth polygons."""
    import warnings

    import geopandas as gpd

    from geoai.utils.metrics import evaluate_vector_predictions

    pred_path = params["pred_path"]
    gt_path = params["gt_path"]
    pred_layer = params.get("pred_layer")
    pred_where = params.get("pred_where")
    gt_layer = params.get("gt_layer")
    gt_where = params.get("gt_where")
    iou_threshold = float(params.get("iou_threshold", 0.5))
    class_col = params.get("class_col") or None
    pred_class_col = params.get("pred_class_col") or None
    gt_class_col = params.get("gt_class_col") or None
    compute_hausdorff = bool(params.get("compute_hausdorff", True))
    output_json = params.get("output_json") or ""
    output_csv = params.get("output_csv") or ""
    output_diagnostic_vector = params.get("output_diagnostic_vector") or ""

    _accuracy_utils.validate_output_paths(
        [pred_path, gt_path],
        [output_json, output_csv, output_diagnostic_vector],
    )

    def _read_vector(path: str, layer: Any, where: Any):
        kwargs: Dict[str, Any] = {}
        if layer:
            kwargs["layer"] = layer
        if where:
            kwargs["where"] = where
        return gpd.read_file(path, **kwargs)

    _progress("Loading prediction and ground-truth vector layers...")
    pred_gdf = _read_vector(pred_path, pred_layer, pred_where)
    gt_gdf = _read_vector(gt_path, gt_layer, gt_where)

    eff_pred_col = pred_class_col if pred_class_col is not None else class_col
    eff_gt_col = gt_class_col if gt_class_col is not None else class_col
    _check_class_types(pred_gdf, gt_gdf, eff_pred_col, eff_gt_col)

    _progress("Evaluating vector predictions...")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", UserWarning)
        raw_report = _run_with_progress(
            lambda: evaluate_vector_predictions(
                pred_gdf=pred_gdf,
                gt_gdf=gt_gdf,
                iou_threshold=iou_threshold,
                class_col=class_col,
                pred_class_col=pred_class_col,
                gt_class_col=gt_class_col,
                compute_hausdorff=compute_hausdorff,
                return_matches=bool(output_diagnostic_vector),
            )
        )
    # e.g. Hausdorff distances in degrees; stderr is not shown in QGIS.
    for item in caught:
        if issubclass(item.category, UserWarning):
            _progress(f"Warning: {item.message}")

    if output_diagnostic_vector:
        _progress("Writing TP/FP/FN diagnostic polygons...")
        _write_diagnostic_vector(
            pred_gdf,
            gt_gdf,
            raw_report.get("matches") or [],
            output_diagnostic_vector,
            pred_class_col=eff_pred_col,
            gt_class_col=eff_gt_col,
        )

    compact_report = dict(raw_report)
    compact_report.pop("matches", None)
    if isinstance(compact_report.get("per_class"), dict):
        compact_report["per_class"] = {
            k: {mk: mv for mk, mv in v.items() if mk != "matches"}
            for k, v in compact_report["per_class"].items()
            if isinstance(v, dict)
        }
    report = _accuracy_utils.serialize_accuracy_report(compact_report)

    if output_json:
        _accuracy_utils.write_accuracy_json(report, output_json)
    if output_csv:
        _accuracy_utils.write_vector_accuracy_csv(report, output_csv)

    _progress(
        "Vector accuracy complete: "
        f"P={_fmt_metric(report.get('precision'))}, "
        f"R={_fmt_metric(report.get('recall'))}, "
        f"F1={_fmt_metric(report.get('f1'))}, "
        f"Mean IoU={_fmt_metric(report.get('mean_matched_iou'))}, "
        f"TP/FP/FN={report.get('tp', 0)}/{report.get('fp', 0)}/{report.get('fn', 0)}"
    )
    return {
        "report": report,
        "output_json": output_json,
        "output_csv": output_csv,
        "output_diagnostic_vector": output_diagnostic_vector,
    }


def _task_sar_speckle_filter(params: Dict[str, Any]) -> Dict[str, Any]:
    """Apply speckle filtering to a SAR GeoTIFF."""
    from geoai.tools.sar import speckle_filter

    input_path = params["input_path"]
    output_path = params["output_path"]
    _accuracy_utils.validate_output_paths([input_path], [output_path])
    parent = os.path.dirname(os.path.abspath(output_path))
    if parent:
        os.makedirs(parent, exist_ok=True)

    _progress(
        f"Running SAR speckle filter ({params.get('method', 'lee')}, "
        f"window={params.get('window_size', 5)})..."
    )
    out = _run_cancellable(
        lambda: speckle_filter(
            image=input_path,
            method=params.get("method", "lee"),
            window_size=int(params.get("window_size", 5)),
            enl=float(params.get("enl", 4.0)),
            nodata=params.get("nodata"),
            is_db=bool(params.get("is_db", False)),
            band=params.get("band"),
            output_path=output_path,
        )
    )
    return {"output_path": str(out)}


def _task_sar_indices(params: Dict[str, Any]) -> Dict[str, Any]:
    """Compute a dual-polarization SAR index GeoTIFF."""
    from geoai.tools.sar import calculate_sar_indices

    vv_path = params["vv_path"]
    vh_path = params.get("vh_path") or None
    output_path = params["output_path"]
    _accuracy_utils.validate_output_paths([vv_path, vh_path], [output_path])
    parent = os.path.dirname(os.path.abspath(output_path))
    if parent:
        os.makedirs(parent, exist_ok=True)

    index_name = params.get("index", "vv_vh_ratio")
    _progress(f"Computing SAR index '{index_name}'...")
    out = _run_cancellable(
        lambda: calculate_sar_indices(
            vv=vv_path,
            vh=vh_path,
            index=index_name,
            is_db=bool(params.get("is_db", False)),
            nodata=params.get("nodata"),
            vv_band=int(params.get("vv_band", 1)),
            vh_band=params.get("vh_band"),
            output_path=output_path,
        )
    )
    return {"output_path": str(out)}


def _as_path_list(value: Any) -> list:
    """Normalize a path, a list of paths or None to a list of paths.

    Args:
        value: Path parameter received from the plugin.

    Returns:
        List of paths, empty when no path was given.
    """
    if not value:
        return []
    return list(value) if isinstance(value, (list, tuple)) else [value]


def _task_sar_flood_detection(params: Dict[str, Any]) -> Dict[str, Any]:
    """Run SAR flood extent detection and return JSON-safe summary metrics."""
    from geoai.tools.sar import detect_sar_flood

    during_path = params["during_flood_path"]
    output_path = params["output_path"]
    pre_paths = _as_path_list(params.get("pre_flood_path"))
    during_vh_path = params.get("during_vh_path") or None
    pre_vh_paths = _as_path_list(params.get("pre_vh_path"))
    dem_path = params.get("dem_path") or None
    perm_water_path = params.get("permanent_water_path") or None
    vector_output_path = params.get("vector_output_path") or None

    _accuracy_utils.validate_output_paths(
        [
            during_path,
            during_vh_path,
            dem_path,
            perm_water_path,
            *pre_paths,
            *pre_vh_paths,
        ],
        [output_path, vector_output_path],
    )

    for path in (output_path, vector_output_path):
        if path:
            parent = os.path.dirname(os.path.abspath(path))
            if parent:
                os.makedirs(parent, exist_ok=True)

    _progress(f"Running SAR flood detection (method={params.get('method', 'auto')})...")
    result = _run_cancellable(
        lambda: detect_sar_flood(
            during_flood_path=during_path,
            output_path=output_path,
            pre_flood_path=pre_paths or None,
            band=int(params.get("band", 1)),
            method=params.get("method", "auto"),
            threshold=params.get("threshold"),
            max_flood_db=params.get("max_flood_db"),
            is_db=bool(params.get("is_db", False)),
            speckle_method=params.get("speckle_method", "lee"),
            speckle_window=int(params.get("speckle_window", 5)),
            enl=float(params.get("enl", 4.0)),
            dem_path=dem_path,
            max_slope_deg=float(params.get("max_slope_deg", 10.0)),
            exclude_dem_nodata=bool(params.get("exclude_dem_nodata", True)),
            permanent_water_path=perm_water_path,
            min_area_pixels=int(params.get("min_area_pixels", 0)),
            vector_output_path=vector_output_path,
            nodata=params.get("nodata"),
            verbose=False,
            tile_size=int(params.get("tile_size", 256)),
            min_bimodality=float(params.get("min_bimodality", 2.0)),
            grow_threshold=params.get("grow_threshold"),
            max_hole_pixels=int(params.get("max_hole_pixels", 0)),
            during_vh_path=during_vh_path,
            pre_vh_path=pre_vh_paths or None,
            vh_band=params.get("vh_band"),
            dual_pol_mode=params.get("dual_pol_mode", "fused"),
            vh_threshold=params.get("vh_threshold"),
            vh_grow_threshold=params.get("vh_grow_threshold"),
            vh_max_flood_db=params.get("vh_max_flood_db"),
            double_bounce_db=params.get("double_bounce_db"),
        )
    )
    safe = _accuracy_utils.serialize_accuracy_report(result)
    _progress(
        f"SAR flood complete: method={safe.get('method')}, "
        f"thr={_fmt_metric(safe.get('threshold_used'))}, "
        f"flood_pixels={safe.get('flood_pixels', 0)}"
    )
    return safe


def _task_interpolate_temporal_stack(params: Dict[str, Any]) -> Dict[str, Any]:
    """Interpolate cloudy or NoData gaps across a multi-temporal GeoTIFF stack."""
    from geoai.tools.timeseries import interpolate_temporal_stack

    input_paths = list(params.get("input_paths") or [])
    output_dir = params["output_dir"]
    if len(input_paths) < 2:
        raise ValueError(
            "interpolate_temporal_stack requires at least 2 input raster paths."
        )
    os.makedirs(output_dir, exist_ok=True)

    cloud_mask_paths = params.get("cloud_mask_paths") or None
    dates = params.get("dates") or None
    bands = params.get("bands") or None

    _progress(
        f"Interpolating {len(input_paths)} temporal scenes "
        f"(method={params.get('method', 'linear')})..."
    )
    out_paths = _run_cancellable(
        lambda: interpolate_temporal_stack(
            input_paths=input_paths,
            output_dir=output_dir,
            dates=dates,
            cloud_mask_paths=cloud_mask_paths,
            mask_type=params.get("mask_type", "cloud"),
            method=params.get("method", "linear"),
            bands=bands,
            nodata=params.get("nodata"),
            extrapolate=bool(params.get("extrapolate", False)),
            max_gap_days=params.get("max_gap_days"),
            suffix=params.get("suffix", "_filled"),
            verbose=False,
        )
    )
    _progress(f"Temporal gap-fill complete: {len(out_paths)} raster(s) written.")
    return {"output_paths": [str(p) for p in out_paths], "output_dir": output_dir}


def _task_pansharpen_image(params: Dict[str, Any]) -> Dict[str, Any]:
    """Fuse a multispectral GeoTIFF with a higher-resolution panchromatic band."""
    from geoai.tools.pansharpen import pansharpen_image

    ms_path = params["ms_path"]
    pan_path = params["pan_path"]
    output_path = params["output_path"]
    _accuracy_utils.validate_output_paths([ms_path, pan_path], [output_path])
    parent = os.path.dirname(os.path.abspath(output_path))
    if parent:
        os.makedirs(parent, exist_ok=True)

    clip_raw = params.get("clip_range")
    clip_range = tuple(clip_raw) if clip_raw is not None else None
    window_raw = params.get("window_size", 1024)
    window_size = int(window_raw) if window_raw is not None else None
    method = params.get("method", "gram_schmidt")
    _progress(f"Running pansharpening (method={method})...")
    out = _run_cancellable(
        lambda: pansharpen_image(
            ms=ms_path,
            pan=pan_path,
            output_path=output_path,
            method=method,
            bands=params.get("bands") or None,
            pan_band=int(params.get("pan_band", 1)),
            weights=params.get("weights"),
            resampling=params.get("resampling", "cubic"),
            match_histogram=bool(params.get("match_histogram", True)),
            window_size=window_size,
            nodata=params.get("nodata"),
            output_nodata=params.get("output_nodata"),
            output_dtype=params.get("output_dtype") or None,
            clip_range=clip_range,
        )
    )
    _progress(f"Pansharpening complete: {out}")
    return {"output_path": str(out)}


def _task_evaluate_pansharpening(params: Dict[str, Any]) -> Dict[str, Any]:
    """Compute spectral and spatial fidelity metrics for a pansharpened GeoTIFF."""
    from geoai.tools.pansharpen import evaluate_pansharpening

    fused_path = params["fused_path"]
    reference_path = params["reference_path"]
    output_json = params.get("output_json") or None
    _accuracy_utils.validate_output_paths([fused_path, reference_path], [output_json])
    if output_json:
        parent = os.path.dirname(os.path.abspath(output_json))
        if parent:
            os.makedirs(parent, exist_ok=True)

    _progress("Evaluating pansharpening fidelity...")
    result = _run_cancellable(
        lambda: evaluate_pansharpening(
            fused=fused_path,
            reference=reference_path,
            resolution_ratio=float(params.get("resolution_ratio", 4.0)),
            data_range=params.get("data_range"),
            bands=params.get("bands") or None,
            compute_ssim=bool(params.get("compute_ssim", True)),
        )
    )
    safe = _accuracy_utils.serialize_accuracy_report(result)
    if output_json:
        _accuracy_utils.write_accuracy_json(safe, output_json)
        safe["output_json"] = output_json
    _progress(
        f"Pansharpen evaluation complete: SAM={_fmt_metric(safe.get('sam'))}, "
        f"ERGAS={_fmt_metric(safe.get('ergas'))}, "
        f"RMSE={_fmt_metric(safe.get('rmse'))}"
    )
    return safe


_TASKS = {
    "train_segmentation_model": _task_train_segmentation_model,
    "train_instance_segmentation_model": _task_train_instance_segmentation_model,
    "export_geotiff_tiles": _task_export_geotiff_tiles,
    "semantic_segmentation": _task_semantic_segmentation,
    "object_detection": _task_object_detection,
    "instance_segmentation": _task_instance_segmentation,
    "image_classification": _task_image_classification,
    "regularize_buildings": _task_regularize_buildings,
    "clip_raster_by_bbox": _task_clip_raster_by_bbox,
    "raster_to_vector": _task_raster_to_vector,
    "vectorize_mask": _task_vectorize_mask,
    "smooth_vector": _task_smooth_vector,
    "segment_water": _task_segment_water,
    "detect_changes": _task_detect_changes,
    "detect_changestar": _task_detect_changestar,
    "compute_confusion_matrix_report": _task_compute_confusion_matrix_report,
    "evaluate_vector_predictions": _task_evaluate_vector_predictions,
    "sar_speckle_filter": _task_sar_speckle_filter,
    "sar_indices": _task_sar_indices,
    "sar_flood_detection": _task_sar_flood_detection,
    "interpolate_temporal_stack": _task_interpolate_temporal_stack,
    "pansharpen_image": _task_pansharpen_image,
    "evaluate_pansharpening": _task_evaluate_pansharpening,
    "hf_login": _task_hf_login,
    "hf_whoami": _task_hf_whoami,
}


def main() -> int:
    line = sys.stdin.readline()
    if not line:
        _error("No request received")
        return 1

    try:
        req = json.loads(line)
    except json.JSONDecodeError as exc:
        _error(f"Invalid JSON request: {exc}")
        return 1

    action = req.get("action")
    params = req.get("params") or {}
    handler = _TASKS.get(action)
    if handler is None:
        _error(f"Unknown action: {action}")
        return 1

    stop_metrics = threading.Event()
    metrics_thread = None

    def _metrics_loop() -> None:
        while not stop_metrics.wait(2.0):
            try:
                _emit_metrics()
            except Exception:
                break

    try:
        _emit_metrics()
        metrics_thread = threading.Thread(target=_metrics_loop, daemon=True)
        metrics_thread.start()
        result = handler(params)
        stop_metrics.set()
        if metrics_thread is not None:
            metrics_thread.join(timeout=0.5)
        _emit_metrics()
        _ok(result)
        return 0
    except Exception as exc:
        stop_metrics.set()
        if metrics_thread is not None:
            metrics_thread.join(timeout=0.5)
        traceback.print_exc(file=sys.stderr)
        _error(str(exc))
        return 1


if __name__ == "__main__":
    sys.exit(main())
