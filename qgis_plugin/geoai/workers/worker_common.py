"""Shared helpers for persistent GeoAI QGIS worker subprocesses."""

from __future__ import annotations

import json
import os
import sys
import threading
from typing import Any, Optional

# Duplicate the original stdout fd so heartbeats reach the parent process even
# while redirect_stdout temporarily redirects sys.stdout to sys.stderr.
_HEARTBEAT_STREAM: Optional[Any] = None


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

    def __init__(self, interval: float = 30.0, stream: Optional[Any] = None):
        self._interval = interval
        self._stream = stream
        self._stop_event = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def _run(self) -> None:
        while not self._stop_event.wait(self._interval):
            target = self._stream if self._stream is not None else _HEARTBEAT_STREAM
            if target is None:
                continue
            try:
                target.write(json.dumps({"type": "heartbeat"}) + "\n")
                target.flush()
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
