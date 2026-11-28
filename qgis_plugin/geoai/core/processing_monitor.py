"""Task lifecycle and optional GPU metrics for the GeoAI QGIS plugin."""

from __future__ import annotations

import logging
import math
import sys
import threading
import time
import traceback
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any, Callable, Dict, Iterator, List, Optional

logger = logging.getLogger(__name__)

_ACTIVE_TASK_CONTEXT = threading.local()


def set_current_task_id(task_id: Optional[str]) -> None:
    """Bind a monitor task ID to the current worker thread."""
    _ACTIVE_TASK_CONTEXT.task_id = task_id


def get_current_task_id() -> Optional[str]:
    """Return the monitor task ID bound to the current thread, if any."""
    return getattr(_ACTIVE_TASK_CONTEXT, "task_id", None)


@contextmanager
def task_context(task_id: Optional[str]) -> Iterator[None]:
    """Context manager binding ``task_id`` to the current worker thread."""
    previous = get_current_task_id()
    set_current_task_id(task_id)
    try:
        yield
    finally:
        set_current_task_id(previous)


class TaskStatus(str, Enum):
    """States that can be observed for a processing task."""

    IDLE = "IDLE"
    QUEUED = "QUEUED"
    RUNNING = "RUNNING"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"
    CANCELLED = "CANCELLED"


@dataclass(frozen=True)
class GPUMetrics:
    """Best-effort CUDA/MPS/worker metrics in bytes (plus optional worker RAM)."""

    available: bool
    device_name: Optional[str] = None
    allocated_bytes: Optional[int] = None
    reserved_bytes: Optional[int] = None
    peak_allocated_bytes: Optional[int] = None
    unavailable_reason: Optional[str] = None
    total_bytes: Optional[int] = None
    ram_mb: Optional[float] = None
    source: str = "local"


@dataclass
class ProcessingTask:
    """A task snapshot maintained independently from the Qt UI."""

    task_id: str
    name: str
    status: TaskStatus = TaskStatus.IDLE
    progress: Optional[int] = None
    progress_message: str = ""
    started_at: Optional[float] = None
    ended_at: Optional[float] = None
    started_timestamp: Optional[datetime] = None
    ended_timestamp: Optional[datetime] = None
    elapsed_seconds: float = 0.0
    error_summary: Optional[str] = None
    error_details: Optional[str] = None
    gpu: Optional[GPUMetrics] = None
    _last_progress: Optional[int] = field(default=None, repr=False)

    def update_elapsed(self, now: Optional[float] = None) -> None:
        """Update elapsed time using a monotonic clock."""
        if self.started_at is None:
            self.elapsed_seconds = 0.0
            return
        end = now if self.ended_at is None else self.ended_at
        self.elapsed_seconds = max(0.0, end - self.started_at)


def format_elapsed(seconds: float) -> str:
    """Format seconds as HH:MM:SS."""
    total = max(0, int(seconds))
    hours, remainder = divmod(total, 3600)
    minutes, secs = divmod(remainder, 60)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}"


def classify_error(error: BaseException | str) -> str:
    """Return a category only when the exception type/message is reliable."""
    if isinstance(error, (FileNotFoundError, IsADirectoryError)):
        return "Missing or invalid input file"
    if isinstance(error, ImportError):
        return "Missing Python dependency"
    if isinstance(error, PermissionError):
        return "Output or file access failure"
    lines = str(error).splitlines()
    message = (lines[0] if lines else "").lower()
    if any(token in message for token in ("cuda", "cudnn", "out of memory", "gpu")):
        return "GPU or CUDA error"
    if any(token in message for token in ("no such file", "does not exist")):
        return "Missing or invalid input file"
    if any(token in message for token in ("no module named", "cannot import name")):
        return "Missing Python dependency"
    if any(token in message for token in ("write", "save", "disk full", "output")):
        return "Output writing failure"
    return "Processing failed"


def get_gpu_metrics() -> GPUMetrics:
    """Read optional CUDA metrics without importing PyTorch into QGIS."""
    torch = sys.modules.get("torch")
    if torch is None:
        try:
            from .venv_manager import detect_nvidia_gpu

            has_gpu, gpu_info = detect_nvidia_gpu()
            if has_gpu:
                name = gpu_info.get("name") or "NVIDIA GPU"
                memory_mb = gpu_info.get("memory_mb")
                total_bytes = (
                    int(memory_mb) * 1024 * 1024 if memory_mb is not None else None
                )
                display_name = (
                    f"{name} ({memory_mb} MB)" if memory_mb is not None else name
                )
                return GPUMetrics(
                    available=True,
                    device_name=display_name,
                    total_bytes=total_bytes,
                )
            return GPUMetrics(False, unavailable_reason="No NVIDIA GPU detected")
        except Exception as exc:
            logger.info("Fallback GPU detection unavailable: %s", exc)
            return GPUMetrics(False, unavailable_reason="PyTorch unavailable")

    try:
        cuda = getattr(torch, "cuda", None)
        if cuda is None or not cuda.is_available():
            return GPUMetrics(False, unavailable_reason="CUDA unavailable")
        is_initialized = getattr(cuda, "is_initialized", None)
        if is_initialized is not None and not is_initialized():
            return GPUMetrics(False, unavailable_reason="CUDA unavailable")
        device = cuda.current_device()
        return GPUMetrics(
            available=True,
            device_name=cuda.get_device_name(device),
            allocated_bytes=int(cuda.memory_allocated(device)),
            reserved_bytes=int(cuda.memory_reserved(device)),
            peak_allocated_bytes=int(cuda.max_memory_allocated(device)),
        )
    except Exception as exc:
        logger.info("GPU monitoring unavailable: %s", exc)
        return GPUMetrics(False, unavailable_reason="GPU metrics unavailable")


def _mb_to_bytes(value: Any) -> Optional[int]:
    """Convert a finite megabyte measurement to integer bytes, or None."""
    if value is None:
        return None
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(numeric) or numeric < 0:
        return None
    return int(round(numeric * 1024.0 * 1024.0))


def _coerce_float(value: Any) -> Optional[float]:
    """Convert a finite numeric value to float, or None."""
    if value is None:
        return None
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(numeric):
        return None
    return numeric


class ProcessingMonitor:
    """Task registry used by worker signal handlers and the Qt UI timer.

    The class has no Qt dependency, which keeps lifecycle behavior unit-testable.
    """

    def __init__(self, clock: Callable[[], float] = time.monotonic) -> None:
        """Initialize the monitor with a monotonic elapsed-time clock."""
        self._clock = clock
        self._lock = threading.RLock()
        self._tasks: Dict[str, ProcessingTask] = {}
        self._listeners: List[Callable[[], None]] = []
        self._cancel_callbacks: Dict[str, Callable[[], None]] = {}

    def add_listener(self, listener: Callable[[], None]) -> None:
        """Register a callback invoked after monitor state changes."""
        with self._lock:
            if listener not in self._listeners:
                self._listeners.append(listener)

    def remove_listener(self, listener: Callable[[], None]) -> None:
        """Remove a previously registered state-change callback."""
        with self._lock:
            if listener in self._listeners:
                self._listeners.remove(listener)

    def _notify(self) -> None:
        """Notify a snapshot of the registered listeners."""
        with self._lock:
            listeners = tuple(self._listeners)
        for listener in listeners:
            listener()

    def register_cancel_callback(
        self, task_id: str, callback: Callable[[], None]
    ) -> bool:
        """Register a cooperative cancellation callback for an active task.

        Returns:
            True if the callback was registered, False if the task does not
            exist, is already in a terminal state, or ``callback`` is not
            callable.
        """
        registered = False
        with self._lock:
            if task_id in self._tasks and callable(callback):
                task = self._tasks[task_id]
                if task.status not in (
                    TaskStatus.COMPLETED,
                    TaskStatus.FAILED,
                    TaskStatus.CANCELLED,
                ):
                    self._cancel_callbacks[task_id] = callback
                    registered = True
        if registered:
            self._notify()
        return registered

    def unregister_cancel_callback(self, task_id: str) -> None:
        """Remove any registered cancellation callback for a task."""
        with self._lock:
            self._cancel_callbacks.pop(task_id, None)

    def has_cancel_callback(self, task_id: str) -> bool:
        """Return True if a cancel callback is registered for ``task_id``."""
        with self._lock:
            return task_id in self._cancel_callbacks

    def is_cancellable(self, task_id: str) -> bool:
        """Return True when ``task_id`` is active and has a cancel callback."""
        with self._lock:
            task = self._tasks.get(task_id)
            if task is None:
                return False
            return (
                task.status in (TaskStatus.QUEUED, TaskStatus.RUNNING)
                and task_id in self._cancel_callbacks
            )

    def cancel_task(self, task_id: str) -> bool:
        """Invoke a task's cancel callback and mark the task cancelled.

        When no cancel callback has been registered yet, the task is marked
        ``CANCELLED`` while holding ``self._lock`` so a concurrent registration
        immediately observes the cancelled state and avoids launching a worker.

        Args:
            task_id: Task identifier to cancel.

        Returns:
            True if the task was active and cancelled, False otherwise.
        """
        needs_local_gpu = False
        task_ref: Optional[ProcessingTask] = None
        task_name = ""
        with self._lock:
            task = self._tasks.get(task_id)
            if task is None or task.status in (
                TaskStatus.COMPLETED,
                TaskStatus.FAILED,
                TaskStatus.CANCELLED,
            ):
                return False
            callback = self._cancel_callbacks.pop(task_id, None)
            if callback is None:
                task.status = TaskStatus.CANCELLED
                task.ended_at = self._clock()
                task.ended_timestamp = datetime.now()
                task.update_elapsed()
                needs_local_gpu = task.gpu is None or task.gpu.source != "worker"
                task_ref = task
                task_name = task.name

        if callback is None:
            if needs_local_gpu:
                sampled_gpu = get_gpu_metrics()
                with self._lock:
                    if (
                        self._tasks.get(task_id) is task_ref
                        and task_ref is not None
                        and task_ref.status == TaskStatus.CANCELLED
                        and (task_ref.gpu is None or task_ref.gpu.source != "worker")
                    ):
                        task_ref.gpu = sampled_gpu
            logger.info("AI task cancelled: %s (%s)", task_name, task_id)
            self._notify()
            return True

        try:
            callback()
        except Exception as exc:
            logger.warning("Cancel callback failed for task %s: %s", task_id, exc)

        self.cancel(task_id)
        return True

    def cancel_active_task(self) -> Optional[str]:
        """Cancel the most recent active cancellable task (or active task).

        Returns:
            The cancelled task ID, or None if no active task exists.
        """
        target_id: Optional[str] = None
        with self._lock:
            active_tasks = [
                task
                for task in self._tasks.values()
                if task.status in (TaskStatus.RUNNING, TaskStatus.QUEUED)
            ]
            cancellable = [
                task for task in active_tasks if task.task_id in self._cancel_callbacks
            ]
            candidates = cancellable or active_tasks
            if candidates:
                running = [t for t in candidates if t.status == TaskStatus.RUNNING]
                target_id = (running or candidates)[-1].task_id
        if target_id is None:
            return None
        return target_id if self.cancel_task(target_id) else None

    def update_worker_metrics(
        self, task_id: Optional[Any], metrics: Optional[Dict[str, Any]] = None
    ) -> None:
        """Update GPU VRAM and worker RAM telemetry from a worker metrics event.

        Args:
            task_id: Target task ID, None to use the thread-local bound task ID,
                or a metrics dict when called with one argument (requires a
                thread-local bound task ID). Unbound telemetry is ignored rather
                than misattributed to an unrelated running task.
            metrics: Dictionary with optional ``device``, ``vram_allocated_mb``,
                ``vram_reserved_mb``, ``vram_peak_mb``, ``vram_total_mb``, and
                ``ram_mb`` keys.
        """
        if isinstance(task_id, dict) and metrics is None:
            metrics = task_id
            task_id = None
        if not isinstance(metrics, dict):
            return

        effective_task_id = (
            str(task_id) if task_id is not None else get_current_task_id()
        )
        if not effective_task_id:
            return

        with self._lock:
            task = self._tasks.get(effective_task_id)
            if task is None or task.status in (
                TaskStatus.COMPLETED,
                TaskStatus.FAILED,
                TaskStatus.CANCELLED,
            ):
                return

            device = str(metrics.get("device") or "CPU")
            allocated = _mb_to_bytes(metrics.get("vram_allocated_mb"))
            reserved = _mb_to_bytes(metrics.get("vram_reserved_mb"))
            peak = _mb_to_bytes(metrics.get("vram_peak_mb"))
            total = _mb_to_bytes(metrics.get("vram_total_mb"))
            ram_mb = _coerce_float(metrics.get("ram_mb"))

            prev = task.gpu
            if (
                prev is not None
                and prev.source == "worker"
                and prev.peak_allocated_bytes is not None
            ):
                peak_candidates = [prev.peak_allocated_bytes]
                if peak is not None:
                    peak_candidates.append(peak)
                if allocated is not None:
                    peak_candidates.append(allocated)
                peak = max(peak_candidates)
            elif peak is None:
                peak = allocated

            has_gpu_device = device.upper() != "CPU" or any(
                v is not None for v in (allocated, reserved, total)
            )
            if has_gpu_device:
                task.gpu = GPUMetrics(
                    available=True,
                    device_name=device,
                    allocated_bytes=allocated,
                    reserved_bytes=reserved,
                    peak_allocated_bytes=peak,
                    total_bytes=total,
                    ram_mb=ram_mb,
                    source="worker",
                )
            else:
                task.gpu = GPUMetrics(
                    available=False,
                    device_name=device,
                    unavailable_reason="CPU worker",
                    ram_mb=ram_mb,
                    source="worker",
                )

        self._notify()

    def submit(self, task_id: str, name: str) -> ProcessingTask:
        """Register a queued task and return its initial snapshot."""
        with self._lock:
            task = ProcessingTask(task_id=task_id, name=name, status=TaskStatus.QUEUED)
            self._tasks[task_id] = task
        logger.info("AI task submitted: %s (%s)", name, task_id)
        self._notify()
        return task

    def start(self, task_id: str) -> None:
        """Mark a registered task as running."""
        needs_local_gpu = False
        task_ref: Optional[ProcessingTask] = None
        task_name = ""
        with self._lock:
            if task_id not in self._tasks:
                return
            task = self._tasks[task_id]
            if task.status in (
                TaskStatus.COMPLETED,
                TaskStatus.FAILED,
                TaskStatus.CANCELLED,
            ):
                return
            task.status = TaskStatus.RUNNING
            task.started_at = self._clock()
            task.started_timestamp = datetime.now()
            self._reset_gpu_peak_metrics(task_id)
            needs_local_gpu = task.gpu is None or task.gpu.source != "worker"
            task_ref = task
            task_name = task.name

        if needs_local_gpu:
            sampled_gpu = get_gpu_metrics()
            with self._lock:
                if (
                    self._tasks.get(task_id) is task_ref
                    and task_ref is not None
                    and task_ref.status == TaskStatus.RUNNING
                    and (task_ref.gpu is None or task_ref.gpu.source != "worker")
                ):
                    task_ref.gpu = sampled_gpu

        logger.info("AI task started: %s (%s)", task_name, task_id)
        self._notify()

    def _reset_gpu_peak_metrics(self, task_id: str) -> None:
        """Reset CUDA peak metrics when no other task is running."""
        if any(
            item.status == TaskStatus.RUNNING and item.task_id != task_id
            for item in self._tasks.values()
        ):
            return
        torch = sys.modules.get("torch")
        if torch is None:
            return
        try:
            cuda = getattr(torch, "cuda", None)
            if cuda is None or not cuda.is_available():
                return
            is_initialized = getattr(cuda, "is_initialized", None)
            if is_initialized is not None and not is_initialized():
                return
            reset_peak_memory_stats = getattr(cuda, "reset_peak_memory_stats", None)
            if reset_peak_memory_stats is not None:
                reset_peak_memory_stats()
        except Exception as exc:
            logger.info("GPU peak memory reset unavailable: %s", exc)

    def progress(
        self, task_id: str, message: str = "", percent: Optional[float] = None
    ) -> None:
        """Update a registered task's progress message and percentage."""
        log_percent: Optional[int] = None
        task_name = ""
        with self._lock:
            if task_id not in self._tasks:
                return
            task = self._tasks[task_id]
            if task.status in (
                TaskStatus.COMPLETED,
                TaskStatus.FAILED,
                TaskStatus.CANCELLED,
            ):
                return
            if percent is not None:
                try:
                    percent_value = float(percent)
                except (TypeError, ValueError):
                    logger.warning("Ignoring invalid progress for task %s", task_id)
                    return
                if not math.isfinite(percent_value):
                    logger.warning("Ignoring non-finite progress for task %s", task_id)
                    return
                rounded = max(0, min(100, round(percent_value)))
                task.progress = rounded
                if task._last_progress == rounded and not message:
                    return
                task._last_progress = rounded
                if rounded in (0, 100):
                    log_percent = rounded
                    task_name = task.name
            task.progress_message = message
        if log_percent is not None:
            logger.info("AI task progress: %s (%d%%)", task_name, log_percent)
        self._notify()

    def complete(self, task_id: str) -> None:
        """Mark a registered task as completed."""
        self._finish(task_id, TaskStatus.COMPLETED)

    def cancel(self, task_id: str) -> None:
        """Cancel a registered task, ignoring stale task IDs."""
        self._finish(task_id, TaskStatus.CANCELLED)

    def fail(self, task_id: str, error: BaseException | str) -> None:
        """Record an error and mark a registered task as failed."""
        error_text = str(error)
        if isinstance(error, BaseException):
            error_details = "".join(
                traceback.format_exception(type(error), error, error.__traceback__)
            )
        else:
            error_details = error_text
        summary_lines = error_text.splitlines()
        summary_text = summary_lines[0] if summary_lines else ""
        category = classify_error(summary_text if isinstance(error, str) else error)
        error_summary = f"{category}: {summary_text}" if summary_text else category

        with self._lock:
            if task_id not in self._tasks:
                return
            task = self._tasks[task_id]
            if task.status in (
                TaskStatus.COMPLETED,
                TaskStatus.FAILED,
                TaskStatus.CANCELLED,
            ):
                return
            task.error_details = error_details
            task.error_summary = error_summary
            task_name = task.name
        logger.error("AI task failed: %s (%s): %s", task_name, task_id, error)
        self._finish(task_id, TaskStatus.FAILED)

    def _finish(self, task_id: str, status: TaskStatus) -> None:
        """Apply a terminal status to a registered task."""
        needs_local_gpu = False
        task_ref: Optional[ProcessingTask] = None
        task_name = ""
        with self._lock:
            if task_id not in self._tasks:
                return
            task = self._tasks[task_id]
            if task.status in (
                TaskStatus.COMPLETED,
                TaskStatus.FAILED,
                TaskStatus.CANCELLED,
            ):
                return
            task.status = status
            task.ended_at = self._clock()
            task.ended_timestamp = datetime.now()
            task.update_elapsed()
            needs_local_gpu = task.gpu is None or task.gpu.source != "worker"
            task_ref = task
            self._cancel_callbacks.pop(task_id, None)
            task_name = task.name

        if needs_local_gpu:
            sampled_gpu = get_gpu_metrics()
            with self._lock:
                if (
                    self._tasks.get(task_id) is task_ref
                    and task_ref is not None
                    and task_ref.status == status
                    and (task_ref.gpu is None or task_ref.gpu.source != "worker")
                ):
                    task_ref.gpu = sampled_gpu

        logger.info("AI task %s: %s (%s)", status.value.lower(), task_name, task_id)
        self._notify()

    def snapshot(self) -> List[ProcessingTask]:
        """Return current task snapshots with refreshed elapsed times."""
        with self._lock:
            now = self._clock()
            for task in self._tasks.values():
                task.update_elapsed(now)
            return list(self._tasks.values())

    def get(self, task_id: str) -> Optional[ProcessingTask]:
        """Return a task by ID, or None when it is not registered."""
        with self._lock:
            return self._tasks.get(task_id)

    def clear_finished(self) -> None:
        """Remove tasks in terminal states from the registry."""
        with self._lock:
            self._tasks = {
                key: task
                for key, task in self._tasks.items()
                if task.status
                in (TaskStatus.IDLE, TaskStatus.QUEUED, TaskStatus.RUNNING)
            }
            self._cancel_callbacks = {
                key: cb
                for key, cb in self._cancel_callbacks.items()
                if key in self._tasks
            }
        self._notify()


_monitor = ProcessingMonitor()


def get_processing_monitor() -> ProcessingMonitor:
    """Return the plugin-wide monitor registry."""
    return _monitor
