"""Virtual environment path discovery, pyvenv.cfg parsing, and executable helpers."""

import os
import platform
import re
import subprocess
import sys
from typing import List, Optional, Tuple


def resolve_venv_site_packages(venv_dir: str) -> str:
    """Resolve the site-packages directory within a virtual environment.

    Args:
        venv_dir: Path to the virtual environment directory.

    Returns:
        Path to the site-packages directory.
    """
    if sys.platform == "win32":
        return os.path.join(venv_dir, "Lib", "site-packages")

    lib_dir = os.path.join(venv_dir, "lib")
    if os.path.exists(lib_dir):
        for entry in os.listdir(lib_dir):
            if entry.startswith("python") and os.path.isdir(
                os.path.join(lib_dir, entry)
            ):
                site_packages = os.path.join(lib_dir, entry, "site-packages")
                if os.path.exists(site_packages):
                    return site_packages

    py_version = f"python{sys.version_info.major}.{sys.version_info.minor}"
    return os.path.join(venv_dir, "lib", py_version, "site-packages")


def resolve_venv_python_path(venv_dir: str) -> str:
    """Resolve the Python executable path within a virtual environment.

    Args:
        venv_dir: Path to the virtual environment directory.

    Returns:
        Path to the venv Python executable.
    """
    if sys.platform == "win32":
        return os.path.join(venv_dir, "Scripts", "python.exe")
    return os.path.join(venv_dir, "bin", "python3")


def resolve_venv_pip_path(venv_dir: str) -> str:
    """Resolve the pip executable path within a virtual environment.

    Args:
        venv_dir: Path to the virtual environment directory.

    Returns:
        Path to the venv pip executable.
    """
    if sys.platform == "win32":
        return os.path.join(venv_dir, "Scripts", "pip.exe")
    return os.path.join(venv_dir, "bin", "pip")


def read_pyvenv_cfg(venv_dir: str) -> dict:
    """Parse a venv's ``pyvenv.cfg`` into a dict with lower-cased keys.

    Args:
        venv_dir: Path to the virtual environment directory.

    Returns:
        The key/value pairs, or an empty dict when the file is unreadable.
    """
    cfg_path = os.path.join(venv_dir, "pyvenv.cfg")
    try:
        with open(cfg_path, "r", encoding="utf-8", errors="replace") as f:
            lines = f.readlines()
    except OSError:
        return {}

    values = {}
    for line in lines:
        key, sep, value = line.partition("=")
        if sep:
            values[key.strip().lower()] = value.strip()
    return values


def read_pyvenv_cfg_version(venv_dir: str) -> Optional[Tuple[int, int]]:
    """Read the Python major/minor version recorded in ``pyvenv.cfg``.

    uv writes ``version_info`` and the stdlib ``venv`` module writes
    ``version``; either is accepted.

    Args:
        venv_dir: Path to the virtual environment directory.

    Returns:
        ``(major, minor)``, or None when the file or key is missing or
        unparsable.
    """
    values = read_pyvenv_cfg(venv_dir)
    raw = values.get("version_info") or values.get("version")
    if not raw:
        return None
    match = re.match(r"(\d+)\.(\d+)", raw)
    if not match:
        return None
    return int(match.group(1)), int(match.group(2))


def get_subprocess_kwargs(cache_dir: str) -> dict:
    """Get platform-specific subprocess kwargs anchored at ``cache_dir``.

    Includes a safe ``cwd`` so that the venv Python never finds the QGIS
    plugin package (also named ``geoai``) via the current working directory.

    Args:
        cache_dir: Directory to create (if needed) and use as ``cwd``.

    Returns:
        Dict with ``cwd`` and Windows ``startupinfo``/``creationflags``.
    """
    os.makedirs(cache_dir, exist_ok=True)
    kwargs = {"cwd": cache_dir}
    if sys.platform == "win32":
        startupinfo = subprocess.STARTUPINFO()
        startupinfo.dwFlags |= subprocess.STARTF_USESHOWWINDOW
        startupinfo.wShowWindow = subprocess.SW_HIDE
        kwargs["startupinfo"] = startupinfo
        kwargs["creationflags"] = subprocess.CREATE_NO_WINDOW
    return kwargs


def _is_python_executable_name(path: str) -> bool:
    """Return True when a path name looks like a Python interpreter."""
    name = os.path.basename(path).lower()
    if name.endswith(".exe"):
        name = name[:-4]
    if name in ("python", "python3"):
        return True
    if not name.startswith("python"):
        return False
    suffix = name[6:].rstrip("dmtu")
    if "-" in suffix:
        return False
    return suffix.isdigit() or (
        suffix.count(".") == 1 and all(part.isdigit() for part in suffix.split("."))
    )


def _is_macos_qgis_app_bundle_python(path: str) -> bool:
    """Return True for unsafe Python launchers in QGIS.app/Contents/MacOS."""
    if not (platform.system() == "Darwin" or sys.platform == "darwin"):
        return False
    parts = os.path.abspath(path).split(os.sep)
    for idx, part in enumerate(parts):
        lower = part.lower()
        if not (lower.startswith("qgis") and lower.endswith(".app")):
            continue
        if idx + 2 >= len(parts):
            return False
        if parts[idx + 1].lower() != "contents" or parts[idx + 2].lower() != "macos":
            return False
        name = os.path.basename(path).lower()
        return name.startswith("qgis") or _is_python_executable_name(path)
    return False


def _is_qgis_fallback_python(python_path: Optional[str]) -> bool:
    """Return True when ``python_path`` is QGIS's own Python on Windows.

    Args:
        python_path: Interpreter chosen as the venv base.

    Returns:
        True for the Windows QGIS-Python fallback.
    """
    if sys.platform != "win32" or not python_path:
        return False
    try:
        return os.path.normcase(os.path.dirname(os.path.abspath(python_path))) == (
            os.path.normcase(os.path.abspath(sys.prefix))
        )
    except (TypeError, ValueError):
        return False


def _qgis_dll_directories() -> List[str]:
    """Return QGIS directories that hold the DLLs its Python depends on.

    OSGeo4W and the standalone QGIS installers keep ``libssl``/``libcrypto``
    in ``<root>/bin`` while the interpreter lives in ``<root>/apps/PythonXY``.

    Returns:
        Existing candidate directories, most specific first.
    """
    candidates = [
        os.path.dirname(sys.executable or ""),
        os.path.join(sys.prefix, "DLLs"),
    ]
    # Only trust <root>/bin for the known <root>/apps/PythonXY layout, so an
    # unrelated (possibly user-writable) directory is never added to the
    # DLL search path.
    apps_dir = os.path.dirname(os.path.abspath(sys.prefix))
    if os.path.basename(apps_dir).lower() == "apps":
        candidates.insert(1, os.path.join(os.path.dirname(apps_dir), "bin"))
    seen = []
    for path in candidates:
        if path and os.path.isdir(path) and path not in seen:
            seen.append(path)
    return seen
