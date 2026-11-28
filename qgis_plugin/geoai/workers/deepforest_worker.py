#!/usr/bin/env python3
"""DeepForest inference worker process for the GeoAI QGIS plugin."""

from __future__ import annotations

from contextlib import redirect_stdout
import importlib
import json
import math
import os
import sys
import tempfile
import traceback
from typing import Any

try:
    from .worker_common import (
        HeartbeatThread as _HeartbeatThread,
        emit_metrics_event as _emit_metrics_event,
        init_heartbeat_stream as _init_heartbeat_stream,
        reset_worker_peak_metrics as _reset_worker_peak_metrics,
    )
except ImportError:
    from worker_common import (
        HeartbeatThread as _HeartbeatThread,
        emit_metrics_event as _emit_metrics_event,
        init_heartbeat_stream as _init_heartbeat_stream,
        reset_worker_peak_metrics as _reset_worker_peak_metrics,
    )

_PROTO_STDOUT = sys.stdout

_STATE = {
    "model": None,
    "model_name": None,
    "device": None,
}


def _send_ok(result: Any = None) -> None:
    _PROTO_STDOUT.write(json.dumps({"type": "ok", "result": result}) + "\n")
    _PROTO_STDOUT.flush()


def _send_error(message: str) -> None:
    _PROTO_STDOUT.write(json.dumps({"type": "error", "message": message}) + "\n")
    _PROTO_STDOUT.flush()


def _run_quiet_stdout(fn, *args, **kwargs):
    with redirect_stdout(sys.stderr):
        return fn(*args, **kwargs)


def _json_safe(value: Any) -> Any:
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        if math.isnan(value) or math.isinf(value):
            return None
        return value
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if hasattr(value, "item"):
        try:
            return _json_safe(value.item())
        except Exception:
            pass
    return str(value)


def _detect_accelerator() -> str:
    """Detect the best PyTorch Lightning accelerator for this host."""
    try:
        import torch

        if torch.cuda.is_available():
            return "gpu"
        mps = getattr(torch.backends, "mps", None)
        if mps is not None and mps.is_available():
            return "mps"
    except Exception:
        pass
    return "cpu"


def _resolve_accelerator(device: str | None = None) -> str:
    """Resolve the PyTorch Lightning accelerator for an explicit or auto device."""
    normalized = device.strip().lower() if isinstance(device, str) else ""
    if not normalized or normalized == "auto":
        return _detect_accelerator()
    if normalized == "cpu":
        return "cpu"
    if normalized in ("cuda", "gpu") or normalized.startswith("cuda:"):
        try:
            import torch

            if torch.cuda.is_available():
                return "gpu"
        except Exception:
            pass
        return "cpu"
    if normalized == "mps":
        try:
            import torch

            mps = getattr(torch.backends, "mps", None)
            if mps is not None and mps.is_available():
                return "mps"
        except Exception:
            pass
        return "cpu"
    return _detect_accelerator()


def _configure_process_env(accelerator: str | None = None) -> None:
    # Prevent PyTorch Lightning distributed process spawning.
    os.environ["WORLD_SIZE"] = "1"
    os.environ["RANK"] = "0"
    os.environ["LOCAL_RANK"] = "0"
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = "12355"
    os.environ["PL_TORCH_DISTRIBUTED_BACKEND"] = "gloo"
    os.environ["PL_TRAINER_STRATEGY"] = "auto"
    os.environ["PL_ACCELERATOR"] = accelerator or _resolve_accelerator(
        _STATE.get("device")
    )


def _get_model():
    model = _STATE.get("model")
    if model is None:
        raise RuntimeError("DeepForest model is not initialized")
    return model


def _serialize_predictions(result) -> dict:
    if result is None:
        return {"columns": [], "records": []}

    try:
        if getattr(result, "empty", False):
            columns = [str(c) for c in getattr(result, "columns", [])]
            if "geometry" in columns:
                columns = [c for c in columns if c != "geometry"]
            return {"columns": columns, "records": []}
    except Exception:
        pass

    try:
        df = result.copy()
    except Exception:
        df = result

    try:
        if "geometry" in getattr(df, "columns", []):
            df = df.drop(columns=["geometry"])
    except Exception:
        pass

    columns = [str(c) for c in getattr(df, "columns", [])]

    try:
        raw_records = df.to_dict(orient="records")
    except Exception:
        raw_records = []
        try:
            for _, row in df.iterrows():
                raw_records.append(dict(row))
        except Exception:
            pass

    records = []
    for rec in raw_records:
        records.append({str(k): _json_safe(v) for k, v in rec.items()})
    return {"columns": columns, "records": records}


def _handle_init(req: dict) -> Any:
    device = req.get("device")
    accelerator = _resolve_accelerator(device)
    _configure_process_env(accelerator=accelerator)

    try:
        import torch

        torch.set_float32_matmul_precision("medium")
        if (
            accelerator == "gpu"
            and torch.cuda.is_available()
            and "CUDA_VISIBLE_DEVICES" not in os.environ
        ):
            os.environ["CUDA_VISIBLE_DEVICES"] = "0"
    except Exception:
        pass

    with redirect_stdout(sys.stderr):
        main = importlib.import_module("deepforest.main")

    model_name = str(req.get("model_name") or "weecology/deepforest-tree")
    revision = str(req.get("revision") or "main")

    model = _run_quiet_stdout(main.deepforest)
    _run_quiet_stdout(model.load_model, model_name=model_name, revision=revision)

    if device and device != "auto":
        if device == "cuda":
            try:
                import torch

                if torch.cuda.is_available():
                    _run_quiet_stdout(model.model.to, "cuda")
            except Exception:
                pass
        elif device == "mps":
            try:
                import torch

                mps = getattr(torch.backends, "mps", None)
                if mps is not None and mps.is_available():
                    _run_quiet_stdout(model.model.to, "mps")
            except Exception:
                pass
        elif device == "cpu":
            try:
                _run_quiet_stdout(model.model.to, "cpu")
            except Exception:
                pass

    _STATE["model"] = model
    _STATE["model_name"] = model_name
    _STATE["device"] = device
    return {"status": "ready", "model_name": model_name}


def _prepare_image_for_deepforest(image_path: str) -> tuple[str, str | None]:
    temp_rgb_path = None
    try:
        import rasterio

        with rasterio.open(image_path) as src:
            if src.count >= 4:
                profile = src.profile.copy()
                profile.update(count=3)
                with tempfile.NamedTemporaryFile(
                    suffix=".tif", prefix="deepforest_rgb_", delete=False
                ) as tmp:
                    temp_rgb_path = tmp.name
                try:
                    with rasterio.open(temp_rgb_path, "w", **profile) as dst:
                        for band in range(1, 4):
                            dst.write(src.read(band), band)
                except Exception:
                    if temp_rgb_path and os.path.exists(temp_rgb_path):
                        try:
                            os.remove(temp_rgb_path)
                        except OSError:
                            pass
                    raise
                return temp_rgb_path, temp_rgb_path
    except Exception:
        pass
    return image_path, None


def _predict_image_on_cpu(model, path: str) -> Any:
    """Run ``predict_image`` with the model temporarily on CPU.

    Workaround for an upstream DeepForest bug: ``deepforest.predict._predict_image_``
    constructs the input tensor on CPU and never moves it to the model's device,
    so a model placed on CUDA crashes with "Input type (torch.FloatTensor) and
    weight type (torch.cuda.FloatTensor)". Single image inference is cheap, so
    we move the model to CPU for the call and restore the original device after.
    See https://github.com/opengeos/geoai/issues/742.
    """
    original_device = None
    try:
        original_device = next(model.model.parameters()).device
    except Exception:
        pass

    moved = False
    if original_device is not None and original_device.type != "cpu":
        try:
            _run_quiet_stdout(model.model.to, "cpu")
            moved = True
        except Exception as exc:
            # Surface the underlying reason; predict_image would otherwise
            # crash next with the original device-mismatch error.
            print(
                f"DeepForest worker: could not move model to CPU for "
                f"predict_image ({exc}); leaving model on {original_device}.",
                file=sys.stderr,
            )

    try:
        return _run_quiet_stdout(model.predict_image, path=path)
    finally:
        if moved:
            try:
                _run_quiet_stdout(model.model.to, original_device)
            except Exception as exc:
                # Restore failed: the singleton model is now stuck on CPU,
                # which silently downgrades subsequent CUDA predictions.
                print(
                    f"DeepForest worker: could not restore model to "
                    f"{original_device} after predict_image ({exc}); "
                    f"model remains on CPU.",
                    file=sys.stderr,
                )


def _is_cuda_oom(exc: Exception) -> bool:
    """Check whether *exc* is a CUDA out-of-memory error."""
    try:
        import torch

        oom_cls = getattr(torch.cuda, "OutOfMemoryError", None)
        if oom_cls is not None and isinstance(exc, oom_cls):
            return True
        # String fallback: only match when CUDA is actually in use to
        # avoid misclassifying CPU OOM or raster I/O errors.
        if torch.cuda.is_available():
            msg = str(exc).lower()
            if "out of memory" in msg and ("cuda" in msg or "cublas" in msg):
                return True
    except Exception:
        pass
    return False


def _predict_tile_with_oom_retry(
    model,
    path: str,
    *,
    patch_size: int,
    patch_overlap: float,
    iou_threshold: float,
    dataloader_strategy: str,
    batch_size: int,
    accelerator: str,
) -> Any:
    """Run predict_tile with automatic OOM recovery.

    Model config is restored after retries so the singleton model in
    ``_STATE`` is not permanently degraded for subsequent requests.
    """
    tile_kwargs = dict(
        path=path,
        patch_size=patch_size,
        patch_overlap=patch_overlap,
        iou_threshold=iou_threshold,
    )

    # Snapshot config for restoration after retries.
    orig_batch = model.config.get("batch_size")
    orig_accel = model.config.get("accelerator")

    try:
        return _run_quiet_stdout(
            model.predict_tile,
            **tile_kwargs,
            dataloader_strategy=dataloader_strategy,
        )
    except RuntimeError as exc:
        if not _is_cuda_oom(exc):
            raise

    # Retry 1: reduce batch, switch to window strategy
    try:
        import torch

        torch.cuda.empty_cache()
    except Exception:
        pass
    reduced_batch = max(1, batch_size // 2)
    model.config["batch_size"] = reduced_batch
    try:
        _run_quiet_stdout(model.create_trainer, accelerator=accelerator, devices=1)
    except Exception:
        pass
    try:
        return _run_quiet_stdout(
            model.predict_tile, **tile_kwargs, dataloader_strategy="window"
        )
    except RuntimeError as exc2:
        if not _is_cuda_oom(exc2):
            raise
    finally:
        model.config["batch_size"] = orig_batch

    # Retry 2: fall back to CPU
    try:
        import torch

        torch.cuda.empty_cache()
        model.model.to("cpu")
    except Exception:
        pass
    model.config["accelerator"] = "cpu"
    model.config["batch_size"] = 1
    try:
        _run_quiet_stdout(model.create_trainer, accelerator="cpu", devices=1)
    except Exception:
        pass
    try:
        return _run_quiet_stdout(
            model.predict_tile, **tile_kwargs, dataloader_strategy="window"
        )
    except Exception as cpu_exc:
        raise RuntimeError(
            f"DeepForest prediction failed on GPU and CPU fallback: {cpu_exc}"
        ) from cpu_exc
    finally:
        # Restore original config so the singleton model is not degraded.
        model.config["batch_size"] = orig_batch
        model.config["accelerator"] = orig_accel
        if isinstance(orig_accel, str) and orig_accel != "cpu":
            target_device = "cuda" if orig_accel == "gpu" else orig_accel
            try:
                model.model.to(target_device)
            except Exception:
                pass
            try:
                _run_quiet_stdout(
                    model.create_trainer, accelerator=orig_accel, devices=1
                )
            except Exception:
                pass


def _handle_predict(req: dict) -> Any:
    requested_device = (
        req.get("device") if req.get("device") is not None else _STATE.get("device")
    )
    accelerator = _resolve_accelerator(requested_device)
    _configure_process_env()
    if req.get("device") is not None:
        os.environ["PL_ACCELERATOR"] = accelerator
    model = _get_model()

    image_path = req["image_path"]
    mode = req.get("mode") or "Single Image"
    patch_size = int(req.get("patch_size") or 400)
    raw_patch_overlap = req.get("patch_overlap")
    patch_overlap = 0.25 if raw_patch_overlap is None else float(raw_patch_overlap)
    raw_iou_threshold = req.get("iou_threshold")
    iou_threshold = 0.15 if raw_iou_threshold is None else float(raw_iou_threshold)
    dataloader_strategy = req.get("dataloader_strategy") or "batch"
    raw_score_threshold = req.get("score_threshold")
    score_threshold = 0.3 if raw_score_threshold is None else float(raw_score_threshold)
    batch_size = int(req.get("batch_size") or 4)

    try:
        model.config["workers"] = 0
        model.config["batch_size"] = batch_size
        model.config["devices"] = 1
        model.config["accelerator"] = accelerator
    except Exception:
        pass

    try:
        _run_quiet_stdout(model.create_trainer, accelerator=accelerator, devices=1)
    except Exception:
        pass

    pred_path, temp_rgb_path = _prepare_image_for_deepforest(image_path)
    try:
        if mode == "Single Image":
            result = _predict_image_on_cpu(model, pred_path)
            pred_mode = "single"
        else:
            result = _predict_tile_with_oom_retry(
                model,
                pred_path,
                patch_size=patch_size,
                patch_overlap=patch_overlap,
                iou_threshold=iou_threshold,
                dataloader_strategy=dataloader_strategy,
                batch_size=batch_size,
                accelerator=accelerator,
            )
            pred_mode = "tile"
    finally:
        if temp_rgb_path and os.path.exists(temp_rgb_path):
            try:
                os.remove(temp_rgb_path)
            except Exception:
                pass

    try:
        if (
            score_threshold > 0
            and result is not None
            and not result.empty
            and "score" in result.columns
        ):
            result = result[result.score >= score_threshold]
    except Exception:
        pass

    return {
        "pred_mode": pred_mode,
        "predictions": _serialize_predictions(result),
    }


def _cleanup() -> None:
    model = _STATE.get("model")
    if model is not None:
        try:
            if hasattr(model, "model"):
                try:
                    model.model = None
                except Exception:
                    pass
        except Exception:
            pass
    _STATE["model"] = None
    _STATE["model_name"] = None
    _STATE["device"] = None


def _dispatch(req: dict) -> Any:
    action = req.get("action")
    if action == "init":
        return _handle_init(req)
    if action == "predict":
        return _handle_predict(req)
    if action == "shutdown":
        _cleanup()
        return {"status": "shutdown"}
    raise ValueError(f"Unknown action: {action}")


def main() -> int:
    _init_heartbeat_stream()

    while True:
        line = sys.stdin.readline()
        if not line:
            _cleanup()
            return 0

        try:
            req = json.loads(line)
        except json.JSONDecodeError as exc:
            _send_error(f"Invalid JSON request: {exc}")
            continue

        try:
            _reset_worker_peak_metrics()
            hb = _HeartbeatThread(interval=30.0).start()
            try:
                result = _dispatch(req)
            finally:
                hb.stop()
            if req.get("action") != "shutdown":
                _emit_metrics_event(stream=_PROTO_STDOUT)
            _send_ok(result)
            if req.get("action") == "shutdown":
                return 0
        except Exception as exc:
            traceback.print_exc(file=sys.stderr)
            _send_error(str(exc))


if __name__ == "__main__":
    sys.exit(main())
