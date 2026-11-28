"""Shared QThread lifecycle helpers for the GeoAI QGIS plugin.

Worker subclasses frequently define custom ``finished = pyqtSignal(...)``
signals that shadow ``QThread.finished``. When a worker is cancelled and exits
early without emitting its custom signal, connecting only to the shadowed
attribute leaks the thread reference forever. These helpers connect directly
to the native ``QThread.finished`` signal so detached threads are released as
soon as the OS thread actually exits.
"""

from __future__ import annotations

from typing import Iterable, Optional, Set

from qgis.PyQt.QtCore import QThread

_LIVE_THREADS: Set[object] = set()

_DEFAULT_DISCONNECT_SIGNALS = ("finished", "error", "progress", "done")


def connect_native_finished(thread: object, slot) -> bool:
    """Connect ``slot`` to the native ``QThread.finished`` signal even if shadowed.

    Args:
        thread: Worker thread instance (typically a ``QThread`` subclass).
        slot: Callable to invoke when the thread finishes.

    Returns:
        True if at least one completion signal was connected, False otherwise.
    """
    if isinstance(thread, QThread):
        QThread.finished.__get__(thread, QThread).connect(slot)
        return True
    connected = False
    for sig_name in ("finished", "error"):
        sig = getattr(thread, sig_name, None)
        if sig is not None:
            sig.connect(slot)
            connected = True
    return connected


def keep_thread_alive(
    thread: object,
    *,
    live_threads: Optional[Set[object]] = None,
    disconnect_signals: Iterable[str] = _DEFAULT_DISCONNECT_SIGNALS,
) -> None:
    """Keep a still-running worker thread referenced until it exits cleanly.

    Disconnects UI-facing signals so callbacks cannot touch a destroyed widget,
    stores a strong reference in ``live_threads`` (or the shared
    ``_LIVE_THREADS`` set), and drops the reference when the native
    ``QThread.finished`` signal fires.

    Args:
        thread: Running worker thread to retain until completion.
        live_threads: Optional set used to retain the reference. Defaults to
            the module-level ``_LIVE_THREADS`` set.
        disconnect_signals: Signal attribute names to disconnect before
            retaining the thread.
    """
    registry = _LIVE_THREADS if live_threads is None else live_threads

    for sig_name in disconnect_signals:
        sig = getattr(thread, sig_name, None)
        if sig is not None:
            try:
                sig.disconnect()
            except (TypeError, RuntimeError):
                pass

    def _drop(*_args):
        registry.discard(thread)

    registry.add(thread)
    connect_native_finished(thread, _drop)

    is_running = getattr(thread, "isRunning", None)
    if callable(is_running) and not is_running():
        registry.discard(thread)
