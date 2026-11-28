"""Runtime infrastructure for the GeoAI MCP Server.

Provides modular, thread-safe runtime primitives:
- ``ModelCache``: bounded LRU cache with per-key load deduplication and memory cleanup.
- ``GPUConcurrencyGate``: event-loop-safe admission gate with live resizing and worker-scoped permits.
- ``AsyncJobManager``: in-memory background job registry with progress, worker tracking, and cancellation.
- Pydantic input validation helpers wiring ``geoai_mcp_server.schemas`` cleanly.
"""

from __future__ import annotations

import asyncio
from collections import OrderedDict, deque
import contextvars
from dataclasses import dataclass, field
from datetime import datetime, timezone
import gc
import inspect
import logging
import sys
import threading
import uuid
from typing import Any, Callable, Coroutine, Optional
import weakref

from pydantic import ValidationError

from .schemas import (
    AutoSegmentInput,
    BoundingBox,
    CanopyHeightInput,
    ChangeDetectionInput,
    ClassifyLandCoverInput,
    CleanResultsInput,
    DataSource,
    DetectFeaturesInput,
    DownloadImageryInput,
    ExtractFeaturesInput,
    FoundationModel,
    OutputFormat,
    PrepareTrainingDataInput,
    SegmentObjectsInput,
    SegmentationModel,
    VLMAnalysisInput,
)
from .utils.error_handling import InputValidationError

logger = logging.getLogger("geoai_mcp.runtime")


def _utc_now_iso() -> str:
    """Return an ISO-8601 UTC timestamp string."""
    return datetime.now(timezone.utc).isoformat()


def _release_model_memory() -> None:
    """Run garbage collection and release CUDA cache if torch/CUDA is loaded."""
    gc.collect()
    torch_mod = sys.modules.get("torch")
    if torch_mod is not None:
        try:
            cuda = getattr(torch_mod, "cuda", None)
            if cuda is not None and cuda.is_available():
                cuda.empty_cache()
        except Exception:
            pass


# =============================================================================
# Bounded Thread-Safe LRU Model Cache with Per-Key Load Deduplication
# =============================================================================


@dataclass
class _CacheEntry:
    """Internal entry stored in ``ModelCache``."""

    model: Any
    loaded_at: str
    last_used_at: str
    hits: int = 0
    metadata: dict[str, Any] = field(default_factory=dict)


class ModelCache:
    """Thread-safe bounded LRU cache for loaded ML models.

    Honors ``GEOAI_MODEL_CACHE_SIZE`` (default 3), deduplicates concurrent
    cold loads for the same cache key while allowing distinct keys to load
    in parallel, and releases evicted model references with ``gc.collect()``
    and CUDA cache clearing.
    """

    def __init__(self, max_size: int = 3) -> None:
        if max_size < 1:
            raise ValueError(f"max_size must be >= 1, got {max_size}")
        self._max_size = int(max_size)
        self._lock = threading.RLock()
        self._entries: OrderedDict[str, _CacheEntry] = OrderedDict()
        self._key_locks: dict[str, tuple[threading.Lock, int]] = {}
        self._hits = 0
        self._misses = 0
        self._evictions = 0

    @property
    def max_size(self) -> int:
        """Maximum number of cached models."""
        with self._lock:
            return self._max_size

    def _acquire_key_lock(self, key: str) -> threading.Lock:
        with self._lock:
            lock_obj, refcount = self._key_locks.get(key, (None, 0))
            if lock_obj is None:
                lock_obj = threading.Lock()
            self._key_locks[key] = (lock_obj, refcount + 1)
            return lock_obj

    def _release_key_lock_ref(self, key: str) -> None:
        with self._lock:
            entry = self._key_locks.get(key)
            if entry is None:
                return
            lock_obj, refcount = entry
            if refcount <= 1:
                self._key_locks.pop(key, None)
            else:
                self._key_locks[key] = (lock_obj, refcount - 1)

    def set_max_size(self, max_size: int) -> list[str]:
        """Update cache capacity and evict least-recently-used models if needed."""
        if max_size < 1:
            raise ValueError(f"max_size must be >= 1, got {max_size}")
        evicted: list[str] = []
        with self._lock:
            self._max_size = int(max_size)
            evicted = self._evict_overflow_locked()
        if evicted:
            _release_model_memory()
        return evicted

    def _evict_overflow_locked(self) -> list[str]:
        """Evict LRU entries while over capacity (caller must hold ``self._lock``)."""
        evicted: list[str] = []
        while len(self._entries) > self._max_size:
            old_key, old_entry = self._entries.popitem(last=False)
            old_entry.model = None
            self._evictions += 1
            evicted.append(old_key)
            logger.info("Evicted model '%s' from ModelCache (LRU)", old_key)
        return evicted

    def get(self, key: str) -> Optional[Any]:
        """Retrieve a cached model and mark it most-recently-used."""
        with self._lock:
            entry = self._entries.get(key)
            if entry is None:
                self._misses += 1
                return None
            self._entries.move_to_end(key)
            entry.hits += 1
            entry.last_used_at = _utc_now_iso()
            self._hits += 1
            return entry.model

    def put(
        self,
        key: str,
        model: Any,
        metadata: Optional[dict[str, Any]] = None,
    ) -> list[str]:
        """Insert or update a model in the cache, evicting LRU items if full."""
        now = _utc_now_iso()
        evicted: list[str] = []
        with self._lock:
            if key in self._entries:
                old = self._entries.pop(key)
                old.model = None
            self._entries[key] = _CacheEntry(
                model=model,
                loaded_at=now,
                last_used_at=now,
                hits=0,
                metadata=dict(metadata or {}),
            )
            self._entries.move_to_end(key)
            evicted = self._evict_overflow_locked()
        if evicted:
            _release_model_memory()
        return evicted

    def get_or_load(
        self,
        key: str,
        loader: Callable[[], Any],
        metadata: Optional[dict[str, Any]] = None,
    ) -> Any:
        """Return cached model for ``key`` or load once per key, cache, and return it.

        Concurrent cold calls for the same key wait for the single in-flight
        load and reuse its result; distinct keys load concurrently. If a load
        raises, the per-key lock is released so subsequent calls can retry.
        """
        with self._lock:
            entry = self._entries.get(key)
            if entry is not None:
                self._entries.move_to_end(key)
                entry.hits += 1
                entry.last_used_at = _utc_now_iso()
                self._hits += 1
                return entry.model

        key_lock = self._acquire_key_lock(key)
        try:
            with key_lock:
                with self._lock:
                    entry = self._entries.get(key)
                    if entry is not None:
                        self._entries.move_to_end(key)
                        entry.hits += 1
                        entry.last_used_at = _utc_now_iso()
                        self._hits += 1
                        return entry.model
                    self._misses += 1

                model = loader()
                self.put(key, model, metadata=metadata)
                return model
        finally:
            self._release_key_lock_ref(key)

    def evict(self, key: str) -> bool:
        """Explicitly remove a single model from the cache."""
        removed = False
        with self._lock:
            entry = self._entries.pop(key, None)
            if entry is not None:
                entry.model = None
                self._evictions += 1
                removed = True
        if removed:
            _release_model_memory()
        return removed

    def clear(self) -> int:
        """Remove all cached models and release memory."""
        with self._lock:
            count = len(self._entries)
            for entry in self._entries.values():
                entry.model = None
            self._entries.clear()
            self._evictions += count
        if count > 0:
            _release_model_memory()
        return count

    def keys(self) -> list[str]:
        """Return cached model keys ordered from least to most recently used."""
        with self._lock:
            return list(self._entries.keys())

    def __len__(self) -> int:
        with self._lock:
            return len(self._entries)

    def __contains__(self, key: object) -> bool:
        with self._lock:
            return key in self._entries

    def info(self) -> dict[str, Any]:
        """Return JSON-serializable cache statistics and model metadata."""
        with self._lock:
            return {
                "max_size": self._max_size,
                "current_size": len(self._entries),
                "hits": self._hits,
                "misses": self._misses,
                "evictions": self._evictions,
                "models": [
                    {
                        "key": key,
                        "loaded_at": entry.loaded_at,
                        "last_used_at": entry.last_used_at,
                        "hits": entry.hits,
                        "metadata": dict(entry.metadata),
                    }
                    for key, entry in self._entries.items()
                ],
            }


# =============================================================================
# GPU Concurrency Gate (Persistent Per-Loop State & Worker-Scoped Permits)
# =============================================================================


class _LoopGateState:
    """Per-event-loop admission state kept stable across live limit changes."""

    def __init__(self, loop: asyncio.AbstractEventLoop) -> None:
        self.loop = loop
        self.active = 0
        self.waiters: deque[asyncio.Future[None]] = deque()


class GPUPermit:
    """Idempotent, thread-safe handle representing one acquired GPU slot."""

    def __init__(
        self,
        gate: "GPUConcurrencyGate",
        state: _LoopGateState,
    ) -> None:
        self._gate = gate
        self._state = state
        self._lock = threading.Lock()
        self._released = False

    def release(self) -> None:
        """Release the acquired GPU slot (safe to call from any thread, at most once)."""
        with self._lock:
            if self._released:
                return
            self._released = True
        self._gate._release_state(self._state)


class GPUConcurrencyGate:
    """Async concurrency gate limiting simultaneous GPU-bound operations.

    Maintains one persistent admission state per running event loop so resizing
    ``max_concurrent`` never orphans queued waiters or allows active count to
    exceed the configured limit. Returned :class:`GPUPermit` handles can be
    released safely from worker threads after timeouts or cancellations.
    """

    def __init__(self, max_concurrent: int = 1) -> None:
        if max_concurrent < 1:
            raise ValueError(f"max_concurrent must be >= 1, got {max_concurrent}")
        self._max_concurrent = int(max_concurrent)
        self._lock = threading.Lock()
        self._loop_states: weakref.WeakKeyDictionary[
            asyncio.AbstractEventLoop, _LoopGateState
        ] = weakref.WeakKeyDictionary()
        self._active = 0
        self._waiting = 0
        self._context_permits: contextvars.ContextVar[tuple[GPUPermit, ...]] = (
            contextvars.ContextVar("geoai_gpu_permits", default=())
        )

    @property
    def max_concurrent(self) -> int:
        """Maximum concurrent GPU operations allowed."""
        with self._lock:
            return self._max_concurrent

    @property
    def active_count(self) -> int:
        """Number of currently active GPU operations."""
        with self._lock:
            return self._active

    @property
    def waiting_count(self) -> int:
        """Number of operations currently waiting for a GPU slot."""
        with self._lock:
            return self._waiting

    def _get_state(self, loop: asyncio.AbstractEventLoop) -> _LoopGateState:
        with self._lock:
            state = self._loop_states.get(loop)
            if state is None:
                state = _LoopGateState(loop)
                self._loop_states[loop] = state
            return state

    def _drain_waiters_on_loop(self, state: _LoopGateState) -> None:
        """Admit queued waiters on ``state.loop`` while below ``max_concurrent``."""
        while state.waiters:
            with self._lock:
                limit = self._max_concurrent
                if state.active >= limit:
                    return
            fut = state.waiters.popleft()
            if fut.done():
                continue
            with self._lock:
                if state.active >= self._max_concurrent:
                    state.waiters.appendleft(fut)
                    return
                state.active += 1
                self._active += 1
            fut.set_result(None)

    def _release_on_loop(self, state: _LoopGateState) -> None:
        with self._lock:
            state.active = max(0, state.active - 1)
            self._active = max(0, self._active - 1)
        self._drain_waiters_on_loop(state)

    def _release_state(self, state: _LoopGateState) -> None:
        loop = state.loop
        try:
            running_loop = asyncio.get_running_loop()
        except RuntimeError:
            running_loop = None

        if running_loop is loop:
            self._release_on_loop(state)
            return

        if loop.is_closed():
            with self._lock:
                state.active = max(0, state.active - 1)
                self._active = max(0, self._active - 1)
            return

        try:
            loop.call_soon_threadsafe(self._release_on_loop, state)
        except RuntimeError:
            with self._lock:
                state.active = max(0, state.active - 1)
                self._active = max(0, self._active - 1)

    def set_max_concurrent(self, max_concurrent: int) -> None:
        """Update concurrency limit in place without stranding queued waiters."""
        if max_concurrent < 1:
            raise ValueError(f"max_concurrent must be >= 1, got {max_concurrent}")
        with self._lock:
            self._max_concurrent = int(max_concurrent)
            states = list(self._loop_states.values())

        for state in states:
            if not state.loop.is_closed():
                try:
                    state.loop.call_soon_threadsafe(self._drain_waiters_on_loop, state)
                except RuntimeError:
                    pass

    async def acquire(self) -> GPUPermit:
        """Acquire a GPU execution slot and return a releasable :class:`GPUPermit`."""
        loop = asyncio.get_running_loop()
        state = self._get_state(loop)

        # Clean leading cancelled waiters
        while state.waiters and state.waiters[0].done():
            state.waiters.popleft()

        with self._lock:
            can_enter = state.active < self._max_concurrent and not state.waiters
            if can_enter:
                state.active += 1
                self._active += 1
        if can_enter:
            return GPUPermit(self, state)

        fut: asyncio.Future[None] = loop.create_future()
        state.waiters.append(fut)
        with self._lock:
            self._waiting += 1
        try:
            await fut
            return GPUPermit(self, state)
        except BaseException:
            if fut.done() and not fut.cancelled():
                # Permit was granted just before cancellation; return it cleanly.
                self._release_on_loop(state)
            else:
                try:
                    state.waiters.remove(fut)
                except ValueError:
                    pass
            raise
        finally:
            with self._lock:
                self._waiting = max(0, self._waiting - 1)

    def release(self, permit: Optional[GPUPermit] = None) -> None:
        """Release a previously acquired :class:`GPUPermit`."""
        if permit is not None:
            permit.release()
            return
        loop = asyncio.get_running_loop()
        state = self._get_state(loop)
        self._release_on_loop(state)

    async def __aenter__(self) -> GPUPermit:
        permit = await self.acquire()
        stack = self._context_permits.get()
        self._context_permits.set(stack + (permit,))
        return permit

    async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        stack = self._context_permits.get()
        if stack:
            permit = stack[-1]
            self._context_permits.set(stack[:-1])
            permit.release()

    def status(self) -> dict[str, Any]:
        """Return JSON-serializable gate status."""
        with self._lock:
            return {
                "max_concurrent": self._max_concurrent,
                "active_count": self._active,
                "waiting_count": self._waiting,
            }


# =============================================================================
# Async Background Job Manager
# =============================================================================

JOB_QUEUED = "queued"
JOB_RUNNING = "running"
JOB_CANCELLING = "cancelling"
JOB_COMPLETED = "completed"
JOB_FAILED = "failed"
JOB_CANCELLED = "cancelled"
_TERMINAL_STATUSES = frozenset({JOB_COMPLETED, JOB_FAILED, JOB_CANCELLED})

_current_job_tracker: contextvars.ContextVar[Optional["_JobWorkerTracker"]] = (
    contextvars.ContextVar("geoai_current_job_tracker", default=None)
)


class _JobWorkerTracker:
    """Tracks in-flight worker threads belonging to a single async job."""

    def __init__(self, on_all_workers_exited: Callable[[], None]) -> None:
        self._lock = threading.Lock()
        self._active_workers = 0
        self._awaiting_drain = False
        self._on_all_workers_exited = on_all_workers_exited

    def worker_started(self) -> Callable[[], None]:
        """Increment active worker count and return an idempotent finish callback."""
        with self._lock:
            self._active_workers += 1
        finished = False
        finish_lock = threading.Lock()

        def _done() -> None:
            nonlocal finished
            with finish_lock:
                if finished:
                    return
                finished = True
            should_notify = False
            with self._lock:
                self._active_workers = max(0, self._active_workers - 1)
                if self._awaiting_drain and self._active_workers == 0:
                    self._awaiting_drain = False
                    should_notify = True
            if should_notify:
                self._on_all_workers_exited()

        return _done

    def has_active_workers_or_arm_drain(self) -> bool:
        """Return True and arm drain callback if worker threads are still running."""
        with self._lock:
            if self._active_workers > 0:
                self._awaiting_drain = True
                return True
            return False


def register_job_worker() -> Optional[Callable[[], None]]:
    """Register an in-flight worker thread with the active MCP background job, if any."""
    tracker = _current_job_tracker.get()
    if tracker is None:
        return None
    return tracker.worker_started()


@dataclass
class JobRecord:
    """State record for a background MCP job."""

    job_id: str
    tool_name: str
    params: dict[str, Any]
    status: str = JOB_QUEUED
    progress: float = 0.0
    message: str = "Queued"
    created_at: str = field(default_factory=_utc_now_iso)
    started_at: Optional[str] = None
    completed_at: Optional[str] = None
    result: Optional[Any] = None
    error: Optional[str] = None

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable snapshot of this job."""
        return {
            "job_id": self.job_id,
            "tool_name": self.tool_name,
            "params": dict(self.params),
            "status": self.status,
            "progress": round(float(self.progress), 2),
            "message": self.message,
            "created_at": self.created_at,
            "started_at": self.started_at,
            "completed_at": self.completed_at,
            "result": self.result,
            "error": self.error,
        }


class AsyncJobManager:
    """In-memory async job registry supporting submit, status, list, and cancel."""

    def __init__(self, max_history: int = 200) -> None:
        self._max_history = max(1, int(max_history))
        self._lock = threading.RLock()
        self._jobs: OrderedDict[str, JobRecord] = OrderedDict()
        self._tasks: dict[str, asyncio.Task[Any]] = {}

    def _trim_history_locked(self) -> None:
        """Retain all active jobs and at most ``max_history`` finished records."""
        finished_ids = [
            jid for jid, rec in self._jobs.items() if rec.status in _TERMINAL_STATUSES
        ]
        excess = len(finished_ids) - self._max_history
        if excess <= 0:
            return
        for jid in finished_ids[:excess]:
            self._jobs.pop(jid, None)
            self._tasks.pop(jid, None)

    def submit_job(
        self,
        tool_name: str,
        params: dict[str, Any],
        coro_factory: Callable[..., Coroutine[Any, Any, Any]],
    ) -> dict[str, Any]:
        """Submit an async coroutine factory as a tracked background job.

        ``coro_factory`` may accept either zero arguments or a single
        ``progress_callback(progress: float, message: Optional[str])`` argument.

        Args:
            tool_name: Name of the tool being executed.
            params: Input parameter dictionary recorded for inspection.
            coro_factory: Callable returning a coroutine to execute.

        Returns:
            Initial job state dictionary with ``job_id`` and ``status="queued"``.
        """
        loop = asyncio.get_running_loop()
        job_id = f"job_{uuid.uuid4().hex[:12]}"
        record = JobRecord(
            job_id=job_id,
            tool_name=tool_name,
            params=dict(params or {}),
            status=JOB_QUEUED,
            progress=0.0,
            message=f"Queued {tool_name}",
        )

        accepts_progress = False
        try:
            sig = inspect.signature(coro_factory)
            positional = [
                p
                for p in sig.parameters.values()
                if p.kind
                in (
                    inspect.Parameter.POSITIONAL_ONLY,
                    inspect.Parameter.POSITIONAL_OR_KEYWORD,
                    inspect.Parameter.VAR_POSITIONAL,
                )
            ]
            accepts_progress = len(positional) >= 1
        except (TypeError, ValueError):
            accepts_progress = False

        def _finalize_cancelled() -> None:
            with self._lock:
                if record.status in (JOB_CANCELLING, JOB_QUEUED, JOB_RUNNING):
                    record.status = JOB_CANCELLED
                    record.completed_at = _utc_now_iso()
                    record.message = f"Cancelled {tool_name}"
                    self._trim_history_locked()

        tracker = _JobWorkerTracker(on_all_workers_exited=_finalize_cancelled)

        def _update_progress(progress: float, message: Optional[str] = None) -> None:
            with self._lock:
                if (
                    record.status in _TERMINAL_STATUSES
                    or record.status == JOB_CANCELLING
                ):
                    return
                clamped = max(0.0, min(100.0, float(progress)))
                record.progress = clamped
                if message is not None:
                    record.message = message

        async def _runner() -> None:
            with self._lock:
                if record.status in (JOB_CANCELLED, JOB_CANCELLING):
                    _finalize_cancelled()
                    return
                record.status = JOB_RUNNING
                record.started_at = _utc_now_iso()
                record.message = f"Running {tool_name}"

            token = _current_job_tracker.set(tracker)
            try:
                coro = (
                    coro_factory(_update_progress)
                    if accepts_progress
                    else coro_factory()
                )
                res = await coro
                with self._lock:
                    if record.status in (JOB_CANCELLED, JOB_CANCELLING):
                        if not tracker.has_active_workers_or_arm_drain():
                            _finalize_cancelled()
                        return
                    record.completed_at = _utc_now_iso()
                    record.result = res
                    if isinstance(res, dict) and res.get("success") is False:
                        record.status = JOB_FAILED
                        err_msg = str(res.get("message") or f"Failed {tool_name}")
                        record.error = err_msg
                        record.message = err_msg
                    else:
                        record.status = JOB_COMPLETED
                        record.progress = 100.0
                        if isinstance(res, dict) and isinstance(
                            res.get("message"), str
                        ):
                            record.message = res["message"]
                        else:
                            record.message = f"Completed {tool_name}"
                    self._trim_history_locked()
            except asyncio.CancelledError:
                if not tracker.has_active_workers_or_arm_drain():
                    _finalize_cancelled()
                raise
            except Exception as exc:
                logger.exception("Background job %s (%s) failed", job_id, tool_name)
                with self._lock:
                    if record.status in (JOB_CANCELLED, JOB_CANCELLING):
                        if not tracker.has_active_workers_or_arm_drain():
                            _finalize_cancelled()
                        return
                    record.status = JOB_FAILED
                    record.completed_at = _utc_now_iso()
                    record.error = str(exc)
                    record.message = f"Failed {tool_name}: {exc}"
                    self._trim_history_locked()
            finally:
                _current_job_tracker.reset(token)

        with self._lock:
            self._jobs[job_id] = record
            self._trim_history_locked()
            task = loop.create_task(_runner(), name=f"geoai_mcp_{job_id}")
            self._tasks[job_id] = task
            snapshot = record.to_dict()

        return snapshot

    def get_job_status(self, job_id: str) -> Optional[dict[str, Any]]:
        """Return the current status dict for ``job_id``, or None if not found."""
        with self._lock:
            record = self._jobs.get(job_id)
            return record.to_dict() if record is not None else None

    def list_jobs(
        self,
        status: Optional[str] = None,
        limit: int = 50,
    ) -> list[dict[str, Any]]:
        """List jobs in reverse chronological order, optionally filtered by status."""
        capped = max(1, int(limit))
        with self._lock:
            items = list(reversed(self._jobs.values()))
            if status is not None:
                items = [j for j in items if j.status == status]
            return [j.to_dict() for j in items[:capped]]

    def cancel_job(self, job_id: str) -> dict[str, Any]:
        """Cancel a queued job immediately or request cancellation for a running job."""
        with self._lock:
            record = self._jobs.get(job_id)
            if record is None:
                return {
                    "success": False,
                    "job_id": job_id,
                    "status": None,
                    "cancellation_confirmed": False,
                    "message": f"Job not found: {job_id}",
                    "job": None,
                }

            if record.status in _TERMINAL_STATUSES:
                return {
                    "success": False,
                    "job_id": job_id,
                    "status": record.status,
                    "cancellation_confirmed": record.status == JOB_CANCELLED,
                    "message": f"Job {job_id} is already in terminal state '{record.status}'",
                    "job": record.to_dict(),
                }

            task = self._tasks.get(job_id)
            if record.status == JOB_QUEUED:
                record.status = JOB_CANCELLED
                record.completed_at = _utc_now_iso()
                record.message = f"Cancelled {record.tool_name}"
                if task is not None and not task.done():
                    task.cancel()
                self._trim_history_locked()
                return {
                    "success": True,
                    "job_id": job_id,
                    "status": record.status,
                    "cancellation_confirmed": True,
                    "message": f"Cancelled queued job {job_id}",
                    "job": record.to_dict(),
                }

            # Running or already cancelling: request cancellation without claiming
            # worker completion until the coroutine and any worker thread stop.
            record.status = JOB_CANCELLING
            record.message = (
                f"Cancellation requested for running job {job_id}; "
                "in-flight worker threads cannot be interrupted mid-call and "
                "status will become 'cancelled' once execution exits"
            )
            if task is not None and not task.done():
                task.cancel()

            return {
                "success": True,
                "job_id": job_id,
                "status": record.status,
                "cancellation_confirmed": False,
                "message": record.message,
                "job": record.to_dict(),
            }

    def clear(self) -> None:
        """Cancel active tasks and reset all job history."""
        with self._lock:
            for task in self._tasks.values():
                if not task.done():
                    task.cancel()
            self._tasks.clear()
            self._jobs.clear()


# =============================================================================
# Pydantic Input Validation Helpers
# =============================================================================


def _validate_with_schema(schema_cls: type, data: dict[str, Any]) -> Any:
    """Validate a dict with a Pydantic model and raise ``InputValidationError`` on failure."""
    try:
        return schema_cls(**data)
    except ValidationError as exc:
        first_err = exc.errors()[0] if exc.errors() else {}
        loc = ".".join(str(part) for part in first_err.get("loc", ())) or "input"
        msg = first_err.get("msg", str(exc))
        raise InputValidationError(
            message=f"Invalid parameter '{loc}': {msg}",
            parameter_name=loc,
            received_value=first_err.get("input"),
            expected=msg,
        ) from exc


def validate_segment_objects_input(
    *,
    image_path: str,
    prompts: list[str],
    output_format: str | OutputFormat = "geojson",
    model: str | SegmentationModel = "auto",
    confidence_threshold: float = 0.3,
    tile_size: int = 1024,
    output_filename: Optional[str] = None,
) -> SegmentObjectsInput:
    """Validate inputs for ``segment_objects_with_prompts`` via ``SegmentObjectsInput``."""
    return _validate_with_schema(
        SegmentObjectsInput,
        {
            "image_path": image_path,
            "prompts": prompts,
            "output_format": output_format,
            "model": model,
            "confidence_threshold": confidence_threshold,
            "tile_size": tile_size,
            "output_filename": output_filename,
        },
    )


def validate_auto_segment_input(
    *,
    image_path: str,
    output_format: str | OutputFormat = "geotiff",
    min_object_size: int = 100,
    max_object_size: Optional[int] = None,
    clean_results: bool = True,
    output_filename: Optional[str] = None,
) -> AutoSegmentInput:
    """Validate inputs for ``auto_segment_image`` via ``AutoSegmentInput``."""
    return _validate_with_schema(
        AutoSegmentInput,
        {
            "image_path": image_path,
            "output_format": output_format,
            "min_object_size": min_object_size,
            "max_object_size": max_object_size,
            "clean_results": clean_results,
            "output_filename": output_filename,
        },
    )


def validate_download_imagery_input(
    *,
    min_lon: float,
    min_lat: float,
    max_lon: float,
    max_lat: float,
    data_source: str | DataSource,
    date_range: Optional[str] = None,
    max_cloud_cover: float = 20,
    max_items: int = 10,
    output_subdir: Optional[str] = None,
) -> DownloadImageryInput:
    """Validate inputs for ``download_satellite_imagery`` via ``DownloadImageryInput``."""
    bbox = _validate_with_schema(
        BoundingBox,
        {
            "min_lon": min_lon,
            "min_lat": min_lat,
            "max_lon": max_lon,
            "max_lat": max_lat,
        },
    )
    return _validate_with_schema(
        DownloadImageryInput,
        {
            "bbox": bbox,
            "data_source": data_source,
            "date_range": date_range,
            "max_cloud_cover": max_cloud_cover,
            "max_items": max_items,
            "output_subdir": output_subdir,
        },
    )


def validate_prepare_training_data_input(
    *,
    images_dir: str,
    labels_dir: str,
    tile_size: int = 256,
    overlap: int = 32,
    train_ratio: float = 0.7,
    augment: bool = True,
    output_subdir: Optional[str] = None,
) -> PrepareTrainingDataInput:
    """Validate inputs for ``prepare_training_data`` via ``PrepareTrainingDataInput``."""
    return _validate_with_schema(
        PrepareTrainingDataInput,
        {
            "images_dir": images_dir,
            "labels_dir": labels_dir,
            "tile_size": tile_size,
            "overlap": overlap,
            "train_ratio": train_ratio,
            "augment": augment,
            "output_subdir": output_subdir,
        },
    )


def validate_detect_features_input(
    *,
    image_path: str,
    feature_types: list[str],
    confidence_threshold: float = 0.5,
    output_format: str | OutputFormat = "geojson",
    custom_prompts: Optional[list[str]] = None,
    output_filename: Optional[str] = None,
) -> DetectFeaturesInput:
    """Validate inputs via ``DetectFeaturesInput``."""
    return _validate_with_schema(
        DetectFeaturesInput,
        {
            "image_path": image_path,
            "feature_types": feature_types,
            "confidence_threshold": confidence_threshold,
            "output_format": output_format,
            "custom_prompts": custom_prompts,
            "output_filename": output_filename,
        },
    )


def validate_classify_land_cover_input(
    *,
    image_path: str,
    model_path: Optional[str] = None,
    num_classes: int = 10,
    output_format: str | OutputFormat = "geotiff",
    output_filename: Optional[str] = None,
) -> ClassifyLandCoverInput:
    """Validate inputs via ``ClassifyLandCoverInput``."""
    return _validate_with_schema(
        ClassifyLandCoverInput,
        {
            "image_path": image_path,
            "model_path": model_path,
            "num_classes": num_classes,
            "output_format": output_format,
            "output_filename": output_filename,
        },
    )


def validate_change_detection_input(
    *,
    image1_path: str,
    image2_path: str,
    change_threshold: float = 0.5,
    output_format: str | OutputFormat = "geotiff",
    include_statistics: bool = True,
    output_filename: Optional[str] = None,
) -> ChangeDetectionInput:
    """Validate inputs via ``ChangeDetectionInput``."""
    return _validate_with_schema(
        ChangeDetectionInput,
        {
            "image1_path": image1_path,
            "image2_path": image2_path,
            "change_threshold": change_threshold,
            "output_format": output_format,
            "include_statistics": include_statistics,
            "output_filename": output_filename,
        },
    )


def validate_extract_features_input(
    *,
    image_path: str,
    model: str | FoundationModel = "dinov3",
    output_type: str = "embeddings",
    reference_point: Optional[tuple[int, int]] = None,
    output_filename: Optional[str] = None,
) -> ExtractFeaturesInput:
    """Validate inputs via ``ExtractFeaturesInput``."""
    return _validate_with_schema(
        ExtractFeaturesInput,
        {
            "image_path": image_path,
            "model": model,
            "output_type": output_type,
            "reference_point": reference_point,
            "output_filename": output_filename,
        },
    )


def validate_canopy_height_input(
    *,
    image_path: str,
    output_format: str | OutputFormat = "geotiff",
    include_statistics: bool = True,
    output_filename: Optional[str] = None,
) -> CanopyHeightInput:
    """Validate inputs via ``CanopyHeightInput``."""
    return _validate_with_schema(
        CanopyHeightInput,
        {
            "image_path": image_path,
            "output_format": output_format,
            "include_statistics": include_statistics,
            "output_filename": output_filename,
        },
    )


def validate_vlm_analysis_input(
    *,
    image_path: str,
    task: str = "caption",
    query: Optional[str] = None,
    detect_target: Optional[str] = None,
    output_filename: Optional[str] = None,
) -> VLMAnalysisInput:
    """Validate inputs via ``VLMAnalysisInput``."""
    return _validate_with_schema(
        VLMAnalysisInput,
        {
            "image_path": image_path,
            "task": task,
            "query": query,
            "detect_target": detect_target,
            "output_filename": output_filename,
        },
    )


def validate_clean_results_input(
    *,
    input_path: str,
    operation: str = "all",
    min_size: int = 100,
    regularize_buildings: bool = False,
    output_filename: Optional[str] = None,
) -> CleanResultsInput:
    """Validate inputs via ``CleanResultsInput``."""
    return _validate_with_schema(
        CleanResultsInput,
        {
            "input_path": input_path,
            "operation": operation,
            "min_size": min_size,
            "regularize_buildings": regularize_buildings,
            "output_filename": output_filename,
        },
    )


__all__ = [
    "AsyncJobManager",
    "GPUConcurrencyGate",
    "GPUPermit",
    "JOB_CANCELLED",
    "JOB_CANCELLING",
    "JOB_COMPLETED",
    "JOB_FAILED",
    "JOB_QUEUED",
    "JOB_RUNNING",
    "JobRecord",
    "ModelCache",
    "register_job_worker",
    "validate_auto_segment_input",
    "validate_canopy_height_input",
    "validate_change_detection_input",
    "validate_classify_land_cover_input",
    "validate_clean_results_input",
    "validate_detect_features_input",
    "validate_download_imagery_input",
    "validate_extract_features_input",
    "validate_prepare_training_data_input",
    "validate_segment_objects_input",
    "validate_vlm_analysis_input",
]
