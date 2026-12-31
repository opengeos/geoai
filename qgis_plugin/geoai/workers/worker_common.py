"""Shared helpers for persistent GeoAI QGIS worker subprocesses."""

from __future__ import annotations

import json
import os
import sys
import threading
from typing import Any, Dict, Optional

# Duplicate the original stdout fd so heartbeats reach the parent process even
# while redirect_stdout temporarily redirects sys.stdout to sys.stderr.
_HEARTBEAT_STREAM: Optional[Any] = None
_STREAM_WRITE_LOCK = threading.Lock()


def ensure_torch_jit_script() -> bool:
    """Install a passthrough ``torch.jit.script`` on PyTorch 2.16+.

    PyTorch 2.16 removed ``torch.jit.script``, which ``sam3`` (<=0.1.4) still
    uses as a bare decorator at import time and to wrap its image transforms.
    Returning the object unchanged runs that code in eager mode. Call this
    before importing ``samgeo`` or ``sam3``.

    Returns:
        True if the passthrough was installed, False if it was not needed or
        PyTorch could not be imported.
    """
    try:
        import torch
    except (ImportError, OSError):
        return False

    jit = getattr(torch, "jit", None)
    if jit is None or hasattr(jit, "script"):
        return False

    def _passthrough_script(obj=None, *_args, **_kwargs):
        if obj is None:
            return lambda fn: fn
        return obj

    jit.script = _passthrough_script
    return True


def reset_worker_peak_metrics() -> None:
    """Reset CUDA peak memory stats before a persistent worker request.

    Safely no-ops when PyTorch, CUDA, or CUDA initialization is unavailable.
    """
    torch = sys.modules.get("torch")
    if torch is None:
        return
    try:
        cuda = getattr(torch, "cuda", None)
        if cuda is None or not cuda.is_available():
            return
        is_init = getattr(cuda, "is_initialized", None)
        if is_init is not None and not is_init():
            return
        reset_fn = getattr(cuda, "reset_peak_memory_stats", None)
        if callable(reset_fn):
            reset_fn()
    except Exception:
        pass  # nosec B110


def collect_worker_metrics() -> Dict[str, Any]:
    """Collect best-effort worker-side GPU VRAM and process RAM metrics.

    Designed to run inside worker subprocesses without requiring ``torch``,
    CUDA, or ``psutil`` to be installed. Never raises an exception.

    Returns:
        Dictionary with ``device``, ``vram_allocated_mb``,
        ``vram_reserved_mb``, ``vram_peak_mb``, ``vram_total_mb``, and
        ``ram_mb`` keys.
    """
    device = "CPU"
    vram_allocated_mb: Optional[float] = None
    vram_reserved_mb: Optional[float] = None
    vram_peak_mb: Optional[float] = None
    vram_total_mb: Optional[float] = None
    ram_mb: Optional[float] = None

    torch = sys.modules.get("torch")
    if torch is not None:
        try:
            cuda = getattr(torch, "cuda", None)
            if cuda is not None and cuda.is_available():
                is_init = getattr(cuda, "is_initialized", None)
                if is_init is None or is_init():
                    idx = cuda.current_device()
                    device = str(cuda.get_device_name(idx))
                    mb = 1024.0 * 1024.0
                    vram_allocated_mb = round(float(cuda.memory_allocated(idx)) / mb, 2)
                    vram_reserved_mb = round(float(cuda.memory_reserved(idx)) / mb, 2)
                    max_alloc = getattr(cuda, "max_memory_allocated", None)
                    if callable(max_alloc):
                        vram_peak_mb = round(float(max_alloc(idx)) / mb, 2)
                    get_props = getattr(cuda, "get_device_properties", None)
                    if callable(get_props):
                        try:
                            props = get_props(idx)
                            total_mem = getattr(props, "total_memory", None)
                            if total_mem is not None:
                                vram_total_mb = round(float(total_mem) / mb, 2)
                        except Exception:
                            vram_total_mb = None
            else:
                backends = getattr(torch, "backends", None)
                mps_backend = getattr(backends, "mps", None) if backends else None
                if mps_backend is not None and mps_backend.is_available():
                    device = "Apple MPS"
                    mps = getattr(torch, "mps", None)
                    mb = 1024.0 * 1024.0
                    if mps is not None:
                        cur_alloc = getattr(mps, "current_allocated_memory", None)
                        if callable(cur_alloc):
                            try:
                                vram_allocated_mb = round(float(cur_alloc()) / mb, 2)
                            except Exception:
                                vram_allocated_mb = None
                        drv_alloc = getattr(mps, "driver_allocated_memory", None)
                        if callable(drv_alloc):
                            try:
                                vram_reserved_mb = round(float(drv_alloc()) / mb, 2)
                            except Exception:
                                vram_reserved_mb = None
        except Exception:
            device = "CPU"

    try:
        import psutil

        rss = psutil.Process(os.getpid()).memory_info().rss
        ram_mb = round(float(rss) / (1024.0 * 1024.0), 2)
    except Exception:
        try:
            import resource

            max_rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            if sys.platform == "darwin":
                ram_mb = round(float(max_rss) / (1024.0 * 1024.0), 2)
            else:
                ram_mb = round(float(max_rss) / 1024.0, 2)
        except Exception:
            ram_mb = None

    return {
        "device": device,
        "vram_allocated_mb": vram_allocated_mb,
        "vram_reserved_mb": vram_reserved_mb,
        "vram_peak_mb": vram_peak_mb,
        "vram_total_mb": vram_total_mb,
        "ram_mb": ram_mb,
    }


def emit_metrics_event(
    stream: Optional[Any] = None,
    metrics: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Emit a JSON-line ``metrics`` telemetry event to the worker stream.

    Args:
        stream: Optional explicit writable stream. Falls back to the active
            heartbeat stream or ``sys.stdout``.
        metrics: Optional pre-collected metrics dictionary.

    Returns:
        The JSON-serializable event dictionary that was emitted.
    """
    payload: Dict[str, Any] = {"type": "metrics"}
    payload.update(metrics if metrics is not None else collect_worker_metrics())
    target = stream if stream is not None else (_HEARTBEAT_STREAM or sys.stdout)
    if target is not None:
        try:
            with _STREAM_WRITE_LOCK:
                target.write(json.dumps(payload) + "\n")
                target.flush()
        except Exception:
            pass  # nosec B110
    return payload


def init_heartbeat_stream(stream: Optional[Any] = None) -> Any:
    """Capture a dedicated protocol stdout stream for periodic heartbeats.

    Args:
        stream: Optional explicit writable stream (used in unit tests).

    Returns:
        The initialized stream object.
    """
    global _HEARTBEAT_STREAM
    if stream is not None:
        _HEARTBEAT_STREAM = stream
        return _HEARTBEAT_STREAM
    try:
        _HEARTBEAT_STREAM = os.fdopen(os.dup(sys.stdout.fileno()), "w")
    except (AttributeError, OSError, ValueError):
        _HEARTBEAT_STREAM = sys.stdout
    return _HEARTBEAT_STREAM


def get_heartbeat_stream() -> Optional[Any]:
    """Return the active heartbeat stream, if initialized."""
    return _HEARTBEAT_STREAM


class HeartbeatThread:
    """Background thread that sends periodic heartbeats during long operations.

    Heartbeats are written as JSON lines to the duplicated stdout fd so they
    reach the parent process even while ``redirect_stdout`` is active.
    """

    def __init__(
        self,
        interval: float = 30.0,
        stream: Optional[Any] = None,
        emit_metrics: bool = True,
    ):
        self._interval = interval
        self._stream = stream
        self._emit_metrics = emit_metrics
        self._stop_event = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def _run(self) -> None:
        while not self._stop_event.wait(self._interval):
            target = self._stream if self._stream is not None else _HEARTBEAT_STREAM
            if target is None:
                continue
            try:
                with _STREAM_WRITE_LOCK:
                    target.write(json.dumps({"type": "heartbeat"}) + "\n")
                    target.flush()
                if self._emit_metrics:
                    emit_metrics_event(stream=target)
            except Exception:
                break

    def start(self) -> "HeartbeatThread":
        """Start sending heartbeats."""
        self._thread.start()
        return self

    def stop(self) -> None:
        """Stop sending heartbeats and wait for the thread to exit."""
        self._stop_event.set()
        self._thread.join()


# Backwards-compatible alias
_HeartbeatThread = HeartbeatThread
