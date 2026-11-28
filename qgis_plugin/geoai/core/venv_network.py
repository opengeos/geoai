"""Network, TLS, proxy, error classification, and subprocess env helpers for QGIS venv management."""

import importlib.util
import os
import re
import sys
import textwrap
from typing import List, Optional, Tuple


def _load_sibling_module(module_name: str):
    """Load a sibling module when imported standalone without a parent package."""
    module_key = f"_geoai_qgis_{module_name}"
    if module_key in sys.modules:
        return sys.modules[module_key]
    sibling_path = os.path.join(
        os.path.dirname(os.path.abspath(__file__)), f"{module_name}.py"
    )
    spec = importlib.util.spec_from_file_location(module_key, sibling_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load sibling module {sibling_path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[module_key] = mod
    spec.loader.exec_module(mod)
    return mod


if __package__:
    from . import venv_constants as _venv_constants
else:
    _venv_constants = _load_sibling_module("venv_constants")

CACHE_DIR = _venv_constants.CACHE_DIR
_ALLOW_INSECURE_TLS_ENV = _venv_constants._ALLOW_INSECURE_TLS_ENV
_ERROR_DETAIL_LIMIT = _venv_constants._ERROR_DETAIL_LIMIT
_INSECURE_PACKAGE_HOSTS = _venv_constants._INSECURE_PACKAGE_HOSTS
_NETWORK_ERROR_PATTERNS = _venv_constants._NETWORK_ERROR_PATTERNS
_SSL_ERROR_PATTERNS = _venv_constants._SSL_ERROR_PATTERNS
_SSL_WORD_RE = _venv_constants._SSL_WORD_RE
_WINDOWS_CRASH_CODES = _venv_constants._WINDOWS_CRASH_CODES
_looks_like_resolution_conflict = _venv_constants._looks_like_resolution_conflict
format_dependency_resolution_diagnostic = (
    _venv_constants.format_dependency_resolution_diagnostic
)


class _PipResult:
    """Lightweight result object compatible with subprocess.CompletedProcess."""

    def __init__(self, returncode: int, stdout: str, stderr: str):
        self.returncode = returncode
        self.stdout = stdout
        self.stderr = stderr


def _parse_pip_download_line(line: str) -> Optional[str]:
    """Extract a human-readable status from a pip stdout/stderr line.

    Args:
        line: A line from pip output.

    Returns:
        Human-readable download status string, or None.
    """
    m = re.search(r"Downloading\s+(\S+)\s+\(([^)]+)\)", line)
    if not m:
        return None

    raw_name = m.group(1)
    size = m.group(2)

    if "/" in raw_name:
        raw_name = raw_name.rsplit("/", 1)[-1]

    name_match = re.match(r"([A-Za-z][A-Za-z0-9_]*)", raw_name)
    pkg_name = name_match.group(1) if name_match else raw_name

    size_match = re.match(r"([\d.]+)\s*(kB|MB|GB)", size)
    if size_match:
        num = float(size_match.group(1))
        unit = size_match.group(2)
        if unit == "MB" and num >= 1000:
            size = "{:.1f} GB".format(num / 1000)

    return "Downloading {} ({})".format(pkg_name, size)


def _is_ssl_error(stderr: str) -> bool:
    """Detect SSL/certificate errors in pip output.

    Args:
        stderr: The error output from pip.

    Returns:
        True if SSL errors detected.
    """
    stderr_lower = stderr.lower()
    if _SSL_WORD_RE.search(stderr_lower):
        return True
    return any(pattern.lower() in stderr_lower for pattern in _SSL_ERROR_PATTERNS)


def _is_hash_mismatch(output: str) -> bool:
    """Detect pip hash mismatch errors.

    Args:
        output: The pip output to check.

    Returns:
        True if hash mismatch detected.
    """
    output_lower = output.lower()
    return "do not match the hashes" in output_lower or "hash mismatch" in output_lower


def _truncate_error(output: str, limit: int = _ERROR_DETAIL_LIMIT) -> str:
    """Shorten installer output while keeping both ends of the message.

    Installer failures put the headline at the start and the actual cause at
    the end (uv nests it under ``Caused by:``). A plain head slice drops the
    cause, so keep a head and a tail when the output is too long.

    Args:
        output: Raw stdout/stderr from the installer.
        limit: Maximum number of characters to keep.

    Returns:
        The output, elided in the middle if it exceeds ``limit``.
    """
    text = (output or "").strip()
    if len(text) <= limit:
        return text

    marker = "\n[...]\n"
    keep = limit - len(marker)
    head = keep // 2
    tail = keep - head
    return text[:head].rstrip() + marker + text[-tail:].lstrip()


def _get_pip_ssl_flags() -> List[str]:
    """Get pip flags to bypass SSL verification for corporate proxies.

    Returns:
        List of pip command-line flags.
    """
    flags = []
    for host in _INSECURE_PACKAGE_HOSTS:
        flags.extend(["--trusted-host", host])
    return flags


def _get_uv_ssl_flags() -> List[str]:
    """Get default uv TLS flags.

    Returns:
        List of uv command-line flags.
    """
    return ["--native-tls"]


def _get_uv_insecure_host_flags() -> List[str]:
    """Get uv flags to bypass SSL verification after a certificate failure.

    Returns:
        List of uv command-line flags.
    """
    flags = []
    for host in _INSECURE_PACKAGE_HOSTS:
        flags.extend(["--allow-insecure-host", host])
    return flags


def _append_space_separated_env(env: dict, key: str, values: Tuple[str, ...]) -> None:
    """Append unique values to a space-separated subprocess environment variable.

    Args:
        env: Environment dictionary to update in-place.
        key: Environment variable name.
        values: Values to append if missing.
    """
    existing = env.get(key, "")
    parts = [p for p in existing.split() if p]
    for value in values:
        if value not in parts:
            parts.append(value)
    if parts:
        env[key] = " ".join(parts)


def _apply_package_host_env(env: dict) -> None:
    """Apply default TLS settings to the subprocess environment.

    Enables native OS certificate store validation for uv without bypassing
    TLS verification. Explicit host allow-lists are only applied inside the
    SSL-error retry helpers after an initial verified attempt fails.

    Args:
        env: Environment dictionary to update in-place.
    """
    env.setdefault("UV_NATIVE_TLS", "true")


def _is_insecure_tls_allowed(
    allow_insecure_tls: Optional[bool] = None,
    env: Optional[dict] = None,
) -> bool:
    """Return True only when insecure TLS fallback is explicitly opted in."""
    if allow_insecure_tls is not None:
        return bool(allow_insecure_tls)
    raw = (
        (env.get(_ALLOW_INSECURE_TLS_ENV) if env is not None else None)
        or os.environ.get(_ALLOW_INSECURE_TLS_ENV)
        or ""
    )
    return str(raw).strip().lower() in ("1", "true", "yes")


def _is_network_error(output: str) -> bool:
    """Detect transient network/connection errors in pip output.

    Args:
        output: The pip output to check.

    Returns:
        True if network errors detected (excluding SSL).
    """
    output_lower = output.lower()
    if _is_ssl_error(output):
        return False
    return any(p in output_lower for p in _NETWORK_ERROR_PATTERNS)


def _is_antivirus_error(stderr: str) -> bool:
    """Detect antivirus/permission blocking in pip output.

    Args:
        stderr: The error output from pip.

    Returns:
        True if antivirus blocking detected.
    """
    stderr_lower = stderr.lower()
    patterns = [
        "access is denied",
        "winerror 5",
        "winerror 225",
        "permission denied",
        "operation did not complete successfully because the file contains a virus",
        "blocked by your administrator",
        "blocked by group policy",
        "applocker",
        "blocked by your organization",
    ]
    return any(p in stderr_lower for p in patterns)


def _is_proxy_auth_error(output: str) -> bool:
    """Detect proxy authentication errors (HTTP 407).

    Args:
        output: The pip output to check.

    Returns:
        True if proxy auth error detected.
    """
    output_lower = output.lower()
    patterns = [
        "407 proxy authentication",
        "proxy authentication required",
        "proxyerror",
    ]
    return any(p in output_lower for p in patterns)


def _is_windows_process_crash(returncode: int) -> bool:
    """Detect Windows process crashes.

    Args:
        returncode: The subprocess return code.

    Returns:
        True if the return code indicates a Windows crash.
    """
    if sys.platform != "win32":
        return False
    return returncode in _WINDOWS_CRASH_CODES


def _classify_batch_error(error_output: str, package_specs: List[str]) -> Optional[str]:
    """Identify which package in a batch install caused the failure.

    Extras are stripped before matching because resolver output typically
    prints the base distribution name (e.g. ``segment-geospatial``) without
    the extra (e.g. ``[samgeo3]``).

    Args:
        error_output: Combined stdout+stderr from the failed batch install.
        package_specs: List of package specifiers that were in the batch.

    Returns:
        The package name that likely caused the failure, or None.
    """
    error_lower = error_output.lower()
    for spec in package_specs:
        name = re.split(r"[><=!]", spec)[0].strip()
        base_name = re.sub(r"\[.*?\]", "", name)
        if base_name.lower().replace("-", "_") in error_lower.replace("-", "_"):
            return name
    return None


def _is_ssl_module_missing(output: str) -> bool:
    """Detect a Python interpreter that cannot import its ``ssl`` module.

    pip prints this when the interpreter behind the venv cannot load
    ``_ssl`` (for example a venv built on QGIS's own Python on Windows, whose
    OpenSSL DLLs live outside the interpreter directory). See issue #911.

    Args:
        output: Installer output to check.

    Returns:
        True if the output reports that the ssl module is unavailable.
    """
    output_lower = (output or "").lower()
    return (
        "ssl module in python is not available" in output_lower
        or "can't connect to https url because the ssl module" in output_lower
    )


def describe_install_failure(
    package_name: str,
    output: str,
    package_specs: List[str],
    returncode: Optional[int] = None,
    cache_dir: Optional[str] = None,
) -> str:
    """Turn installer output into a user-facing failure message.

    Transport problems (TLS, proxy, network) are checked before resolver
    conflicts: pip reports a download it could not make as "No matching
    distribution found", which used to be shown as an impossible version
    constraint (issue #911). Every message keeps a bounded copy of the
    installer output so a support report contains the actual cause
    (issue #977).

    Args:
        package_name: Package the failure is attributed to.
        output: Combined stdout/stderr from the installer.
        package_specs: Requirement specifiers in the failed install.
        returncode: Installer exit code, if known.
        cache_dir: Optional cache directory path for error guidance.

    Returns:
        A message suitable for the install dialog.
    """
    resolved_cache_dir = cache_dir if cache_dir is not None else CACHE_DIR
    output = output or ""
    detail = _truncate_error(output)

    if _is_ssl_module_missing(output):
        return (
            "Failed to install {}: the Python interpreter used for the GeoAI "
            "environment cannot load its SSL module, so it cannot download "
            "packages over HTTPS. This happens when the standalone Python "
            "download failed and QGIS's own Python was used instead. Check "
            "that github.com is reachable, delete the folder {} and click "
            "Install Dependencies again.\n\nInstaller output:\n{}"
        ).format(package_name, resolved_cache_dir, detail)
    if _is_ssl_error(output):
        return (
            "Failed to install {}: SSL certificate error. A proxy, VPN or "
            "antivirus that inspects HTTPS traffic is the usual cause. Ask "
            "your IT team for the root certificate and add it to the Windows "
            "certificate store (or point SSL_CERT_FILE at it), then retry."
            "\n\nInstaller output:\n{}"
        ).format(package_name, detail)
    if _is_proxy_auth_error(output):
        return (
            "Failed to install {}: proxy authentication required. Set the "
            "proxy user and password in QGIS Settings > Options > Network."
            "\n\nInstaller output:\n{}"
        ).format(package_name, detail)
    # pip prints retry warnings for transient connection drops and may still
    # end in a genuine conflict; only blame the network when the resolver saw
    # no versions at all or reported no conflict.
    if _is_network_error(output) and (
        not _looks_like_resolution_conflict(output)
        or "from versions: none" in output.lower()
    ):
        return (
            "Failed to install {}: network error. Check your internet "
            "connection and retry; the installer resumes from its cache."
            "\n\nInstaller output:\n{}"
        ).format(package_name, detail)
    if _looks_like_resolution_conflict(output):
        return format_dependency_resolution_diagnostic(
            output,
            package_specs=package_specs,
            python_version="{}.{}".format(
                sys.version_info.major, sys.version_info.minor
            ),
            platform_name=sys.platform,
        )
    if _is_antivirus_error(output):
        return (
            "Failed to install {}: blocked by antivirus or security policy."
            "\n\nInstaller output:\n{}"
        ).format(package_name, detail)
    if returncode is not None and _is_windows_process_crash(returncode):
        return (
            "Failed to install {}: process crashed (code {})"
            "\n\nInstaller output:\n{}"
        ).format(package_name, returncode, detail)
    return "Failed to install {}: {}".format(package_name, detail)


def build_clean_env_for_venv(
    proxy_url: Optional[str] = None,
    strip_openmp_override: bool = False,
) -> dict:
    """Build a sanitized environment dictionary for venv subprocess calls.

    Strips QGIS-specific variables to prevent interference, discovers CUDA
    library directories, applies optional proxy variables, and enables native
    TLS settings.

    Args:
        proxy_url: Optional proxy URL to inject into HTTP_PROXY/HTTPS_PROXY.
        strip_openmp_override: If True, removes ``KMP_DUPLICATE_LIB_OK``.

    Returns:
        A clean copy of ``os.environ``.
    """
    env = os.environ.copy()
    for var in (
        "PYTHONPATH",
        "PYTHONHOME",
        "PYTHONEXECUTABLE",
        "__PYVENV_LAUNCHER__",
        "PYTHONUSERBASE",
        "PYTHONSTARTUP",
        "VIRTUAL_ENV",
        "QGIS_PREFIX_PATH",
        "QGIS_PLUGINPATH",
        "PROJ_DATA",
        "PROJ_LIB",
        "GDAL_DATA",
        "GDAL_DRIVER_PATH",
    ):
        env.pop(var, None)
    if strip_openmp_override:
        env.pop("KMP_DUPLICATE_LIB_OK", None)
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONNOUSERSITE"] = "1"

    cuda_lib_dirs = []
    cuda_path = env.get("CUDA_PATH", "")
    if cuda_path:
        cuda_lib_dirs.append(os.path.join(cuda_path, "lib64"))
    for candidate in ("/opt/cuda/lib64", "/usr/local/cuda/lib64"):
        if os.path.isdir(candidate) and candidate not in cuda_lib_dirs:
            cuda_lib_dirs.append(candidate)
    if cuda_lib_dirs:
        existing = env.get("LD_LIBRARY_PATH", "")
        parts = [p for p in existing.split(":") if p]
        for d in cuda_lib_dirs:
            if d not in parts:
                parts.append(d)
        env["LD_LIBRARY_PATH"] = ":".join(parts)

    if proxy_url:
        env.setdefault("HTTP_PROXY", proxy_url)
        env.setdefault("HTTPS_PROXY", proxy_url)

    _apply_package_host_env(env)
    return env


def _get_pip_proxy_args() -> List[str]:
    """Return an empty list; proxy settings are passed via environment variables.

    Proxy URLs (which may contain credentials) are injected exclusively via
    ``HTTP_PROXY`` and ``HTTPS_PROXY`` in ``_get_clean_env_for_venv()`` so
    credentials never appear in process command-line arguments.

    Returns:
        An empty list.
    """
    return []


def _get_windows_dll_setup_code() -> str:
    """Return Python code that registers venv DLL directories on Windows.

    Returns:
        A Python source string that is safe to prepend to isolated subprocess
        probes before importing packages with native PyTorch dependencies.
    """
    return textwrap.dedent("""
        import os as _geoai_os
        import sys as _geoai_sys

        if _geoai_sys.platform == "win32":
            try:
                import sysconfig as _geoai_sysconfig

                _geoai_site_packages = (
                    _geoai_sysconfig.get_paths().get("platlib")
                    or _geoai_sysconfig.get_paths().get("purelib")
                )
            except Exception:
                _geoai_site_packages = None

            if _geoai_site_packages:
                _geoai_dll_dirs = [
                    _geoai_os.path.join(_geoai_site_packages, "torch", "lib"),
                    _geoai_os.path.join(_geoai_site_packages, "torch", "bin"),
                    _geoai_os.path.join(_geoai_site_packages, "torchvision"),
                ]
                _geoai_path_parts = [
                    p for p in _geoai_os.environ.get("PATH", "").split(_geoai_os.pathsep)
                    if p
                ]
                _geoai_dll_handles = []
                for _geoai_dll_dir in _geoai_dll_dirs:
                    if not _geoai_os.path.isdir(_geoai_dll_dir):
                        continue
                    if hasattr(_geoai_os, "add_dll_directory"):
                        try:
                            _geoai_dll_handles.append(
                                _geoai_os.add_dll_directory(_geoai_dll_dir)
                            )
                        except OSError:
                            pass
                    if _geoai_dll_dir not in _geoai_path_parts:
                        _geoai_path_parts.insert(0, _geoai_dll_dir)
                _geoai_os.environ["PATH"] = _geoai_os.pathsep.join(_geoai_path_parts)
                _geoai_sys._geoai_dll_handles = _geoai_dll_handles
        """).strip()
