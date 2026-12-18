"""Shared private I/O, path-pinning, sidecar, and lock helpers for raster/vector tools."""

from __future__ import annotations

from contextlib import contextmanager
import errno
import hashlib
import logging
import os
import secrets
import stat
import tempfile
import threading
import time
from typing import Any, Dict, List, Sequence, Tuple, Union

logger = logging.getLogger(__name__)

_PathLike = Union[str, os.PathLike]

GDAL_SIDECAR_EXTS = (".msk", ".aux.xml", ".ovr", ".OVR")
_RESERVED_INTERNAL_PREFIXES = (".geoai_bak_", ".geoai_stage_", ".geoai_lock_")
_PATH_LOCKS_GUARD = threading.Lock()
_PATH_LOCKS: Dict[str, List[Any]] = {}


def pin_destination_path(path: _PathLike) -> Tuple[str, str]:
    """Resolve parent symlinks without lexical collapse and return ``(parent, pinned)``."""
    raw = os.fspath(path)
    parent_raw, name = os.path.split(raw)
    if not name or name in (".", ".."):
        raise ValueError(f"Output path '{raw}' does not name a valid file.")
    real_parent = os.path.realpath(parent_raw or ".")
    return real_parent, os.path.join(real_parent, name)


def _lock_dir() -> str:
    """Return a private per-user lock directory under the system temp directory."""
    tmp_root = tempfile.gettempdir()
    if os.name == "posix" and hasattr(os, "getuid"):
        lock_dir = os.path.join(tmp_root, f"geoai_locks_{os.getuid()}")
        os.makedirs(lock_dir, mode=0o700, exist_ok=True)
    else:
        lock_dir = os.path.join(tmp_root, "geoai_locks")
        os.makedirs(lock_dir, exist_ok=True)

    st = os.lstat(lock_dir)
    if stat.S_ISLNK(st.st_mode) or not stat.S_ISDIR(st.st_mode):
        raise ValueError(f"Lock directory '{lock_dir}' must be a regular directory.")
    if os.name == "posix" and hasattr(os, "getuid"):
        if st.st_uid != os.getuid():
            raise PermissionError(
                f"Lock directory '{lock_dir}' is not owned by the current user."
            )
        if stat.S_IMODE(st.st_mode) & 0o077:
            os.chmod(lock_dir, 0o700)
    return lock_dir


def destination_lock_path(pinned_path: str) -> str:
    """Return a deterministic per-destination lock path in the temp lock directory."""
    normalized = os.path.normcase(os.path.normpath(pinned_path))
    digest = hashlib.sha256(normalized.encode("utf-8")).hexdigest()[:16]
    return os.path.join(_lock_dir(), f".geoai_lock_{digest}.lock")


@contextmanager
def publish_locks(pinned_paths: Sequence[str], timeout: float = 30.0):
    """Serialize publication across threads and processes per destination file."""
    lock_paths = sorted({destination_lock_path(p) for p in pinned_paths})
    deadline = time.monotonic() + float(timeout)
    held_entries: List[Tuple[str, List[Any]]] = []
    with _PATH_LOCKS_GUARD:
        for lp in lock_paths:
            entry = _PATH_LOCKS.get(lp)
            if entry is None:
                entry = [threading.Lock(), 0]
                _PATH_LOCKS[lp] = entry
            entry[1] += 1
            held_entries.append((lp, entry))

    acquired_tlocks: List[threading.Lock] = []
    opened_fds: List[int] = []
    locked_fds: List[int] = []
    try:
        for lp, entry in held_entries:
            tlock = entry[0]
            remaining = max(0.0, deadline - time.monotonic())
            if not tlock.acquire(timeout=remaining):
                raise TimeoutError(
                    f"Timed out after {timeout}s waiting for publish lock '{lp}'."
                )
            acquired_tlocks.append(tlock)

        for lock_path in lock_paths:
            if os.path.islink(lock_path):
                raise ValueError(f"Lock path '{lock_path}' cannot be a symlink.")
            fd = os.open(
                lock_path,
                os.O_CREAT | os.O_RDWR | getattr(os, "O_NOFOLLOW", 0),
                0o600,
            )
            opened_fds.append(fd)
            if os.name == "posix":
                import fcntl

                while True:
                    try:
                        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                        locked_fds.append(fd)
                        break
                    except OSError as lock_err:
                        if lock_err.errno in (
                            errno.EACCES,
                            errno.EAGAIN,
                            errno.EWOULDBLOCK,
                        ):
                            if time.monotonic() >= deadline:
                                raise TimeoutError(
                                    f"Timed out after {timeout}s waiting for "
                                    f"publish lock '{lock_path}'."
                                ) from lock_err
                            time.sleep(0.01)
                        else:
                            raise
            elif os.name == "nt":
                import msvcrt

                if os.fstat(fd).st_size < 1:
                    os.write(fd, b"\0")
                while True:
                    try:
                        os.lseek(fd, 0, os.SEEK_SET)
                        msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
                        locked_fds.append(fd)
                        break
                    except OSError as lock_err:
                        if lock_err.errno in (
                            errno.EACCES,
                            errno.EAGAIN,
                            errno.EDEADLK,
                        ):
                            if time.monotonic() >= deadline:
                                raise TimeoutError(
                                    f"Timed out after {timeout}s waiting for "
                                    f"publish lock '{lock_path}'."
                                ) from lock_err
                            time.sleep(0.01)
                        else:
                            raise
        yield
    finally:
        locked_set = set(locked_fds)
        for fd in reversed(opened_fds):
            if fd in locked_set:
                try:
                    if os.name == "posix":
                        import fcntl

                        fcntl.flock(fd, fcntl.LOCK_UN)
                    elif os.name == "nt":
                        import msvcrt

                        os.lseek(fd, 0, os.SEEK_SET)
                        msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
                except OSError:
                    pass
            try:
                os.close(fd)
            except OSError:
                pass
        for tlock in reversed(acquired_tlocks):
            tlock.release()
        with _PATH_LOCKS_GUARD:
            for lp, entry in held_entries:
                entry[1] -= 1
                if entry[1] <= 0 and _PATH_LOCKS.get(lp) is entry:
                    _PATH_LOCKS.pop(lp, None)


def preserve_existing_mode(tmp_path: str, existing_path: str) -> None:
    """Preserve restrictive POSIX permission bits when overwriting an existing file."""
    if os.name != "posix":
        return
    try:
        existing_stat = os.lstat(existing_path)
    except FileNotFoundError:
        return
    if stat.S_ISLNK(existing_stat.st_mode):
        return
    existing_mode = stat.S_IMODE(existing_stat.st_mode)
    tmp_mode = stat.S_IMODE(os.lstat(tmp_path).st_mode)
    tighter_mode = tmp_mode & existing_mode
    if tighter_mode != tmp_mode:
        os.chmod(tmp_path, tighter_mode)


def create_temp_path(directory: str, prefix: str, suffix: str) -> str:
    """Atomically reserve a unique temp path respecting the process umask."""
    flags = os.O_CREAT | os.O_EXCL | os.O_WRONLY
    for _ in range(32):
        candidate = os.path.join(directory, f"{prefix}{secrets.token_hex(8)}{suffix}")
        try:
            fd = os.open(candidate, flags, 0o666)
        except FileExistsError:
            continue
        os.close(fd)
        return candidate
    raise RuntimeError(f"Could not create a unique temporary file in '{directory}'.")


def validate_destination_path(pinned_out: str, *, check_sidecars: bool = True) -> None:
    """Validate a pinned destination against reserved names, links, and dirs."""
    base_lower = os.path.basename(pinned_out).lower()
    if base_lower in (".", "..") or base_lower.startswith(_RESERVED_INTERNAL_PREFIXES):
        raise ValueError(
            f"Output filename '{os.path.basename(pinned_out)}' conflicts with a "
            "reserved internal name."
        )
    try:
        dst_stat = os.lstat(pinned_out)
    except FileNotFoundError:
        dst_stat = None
    if dst_stat is not None:
        if stat.S_ISLNK(dst_stat.st_mode):
            raise ValueError(f"Output path '{pinned_out}' cannot be a symlink.")
        if stat.S_ISDIR(dst_stat.st_mode):
            raise IsADirectoryError(
                f"Output path '{pinned_out}' is an existing directory."
            )
    if check_sidecars:
        for sidecar_ext in GDAL_SIDECAR_EXTS:
            sidecar_path = f"{pinned_out}{sidecar_ext}"
            try:
                sc_stat = os.lstat(sidecar_path)
            except FileNotFoundError:
                continue
            if stat.S_ISLNK(sc_stat.st_mode) or stat.S_ISDIR(sc_stat.st_mode):
                raise ValueError(
                    f"Existing GDAL sidecar '{sidecar_path}' cannot be a symlink "
                    f"or directory next to '{pinned_out}'."
                )


def remove_stale_sidecars(pinned_out: str) -> None:
    """Best-effort removal of pre-existing regular GDAL sidecar files after replace."""
    for sidecar_ext in GDAL_SIDECAR_EXTS:
        sidecar_path = f"{pinned_out}{sidecar_ext}"
        try:
            sc_stat = os.lstat(sidecar_path)
        except FileNotFoundError:
            continue
        except OSError as exc:
            logger.warning("Could not inspect GDAL sidecar '%s': %s", sidecar_path, exc)
            continue
        if stat.S_ISREG(sc_stat.st_mode):
            try:
                os.remove(sidecar_path)
            except FileNotFoundError:
                continue
            except OSError as exc:
                logger.warning(
                    "Could not remove stale GDAL sidecar '%s': %s",
                    sidecar_path,
                    exc,
                )
