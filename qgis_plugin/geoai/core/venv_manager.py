"""Virtual environment manager for GeoAI QGIS Plugin.

Manages the creation, package installation, and verification of a
virtual environment used to isolate GeoAI's Python dependencies
from the QGIS environment.

This script is adapted from the QGIS AI-Segmentation plugin's venv_manager.py. Created by the TerraLabAI team.
Source: https://github.com/TerraLabAI/QGIS_AI-Segmentation/blob/main/src/core/venv_manager.py
"""

import hashlib
import os
import platform
import re
import shutil
import subprocess
import sys
import tempfile
import textwrap
import time
from typing import Callable, List, Optional, Tuple

from qgis.core import Qgis, QgsMessageLog

PYTHON_VERSION = f"py{sys.version_info.major}.{sys.version_info.minor}"
CACHE_DIR = (
    os.environ.get("GEOAI_CACHE_DIR")
    or os.environ.get("GEOAI_VENV_DIR")
    or os.path.expanduser("~/.qgis_geoai")
)
VENV_DIR = os.path.join(CACHE_DIR, f"venv_{PYTHON_VERSION}")

REQUIRED_PACKAGES = [
    ("torch", ">=2.0.0"),
    ("torchvision", ">=0.15.0"),
    ("geoai-py", ">=0.39.0"),
    ("segment-geospatial[samgeo3]", ""),
    ("sam3", ""),
    ("deepforest", ">=2.1.0"),
    ("omniwatermask", ""),
    ("torchange", ""),
    # Version is kept at or above the geoai-py runtime requirement so the
    # QGIS managed environment can resolve on Windows/Python 3.12.
    # Older exact pins caused impossible constraints when geoai-py required a
    # newer transformers release.
    ("transformers", ">=4.56.2"),
]

DEPS_HASH_FILE = os.path.join(VENV_DIR, "deps_hash.txt")
CUDA_FLAG_FILE = os.path.join(VENV_DIR, "cuda_installed.txt")

# Bump when install logic changes significantly to force re-install.
_INSTALL_LOGIC_VERSION = "15"

# Bump independently for CUDA-specific install logic changes.
_CUDA_LOGIC_VERSION = "1"

# Minimum NVIDIA driver versions for each CUDA toolkit version.
_CUDA_DRIVER_REQUIREMENTS = {
    "cu128": 570,
    "cu126": 560,
    "cu124": 550,
    "cu121": 530,
}

# Blackwell (sm_120+) requires cu128.
# On Windows, prefer cu126 for broader compatibility with newer packages
# (e.g., sam3) when the driver supports it; otherwise fall back to cu124.
_MIN_COMPUTE_CAP_FOR_CU128 = 12.0

# Cache for detect_nvidia_gpu() — avoids re-running nvidia-smi.
_gpu_detect_cache = None  # type: Optional[Tuple[bool, dict]]


def _log(message: str, level=Qgis.Info):
    """Log a message to the QGIS message log.

    Args:
        message: The message to log.
        level: The log level (default: Qgis.Info).
    """
    QgsMessageLog.logMessage(message, "GeoAI", level=level)


def _log_system_info():
    """Log system information for debugging installation issues."""
    try:
        qgis_version = Qgis.QGIS_VERSION
    except Exception:
        qgis_version = "Unknown"

    info_lines = [
        "=" * 50,
        "Installation Environment:",
        f"  OS: {sys.platform} ({platform.system()} {platform.release()})",
        f"  Architecture: {platform.machine()}",
        f"  Python: {sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}",
        f"  QGIS: {qgis_version}",
    ]
    if os.environ.get("GEOAI_CACHE_DIR"):
        info_lines.append(f"  GEOAI_CACHE_DIR: {os.environ['GEOAI_CACHE_DIR']}")
    elif os.environ.get("GEOAI_VENV_DIR"):
        info_lines.append(f"  GEOAI_VENV_DIR: {os.environ['GEOAI_VENV_DIR']}")
    info_lines.append(f"  Cache directory: {CACHE_DIR}")
    info_lines.append("=" * 50)
    for line in info_lines:
        _log(line, Qgis.Info)


def _check_rosetta_warning() -> Optional[str]:
    """Detect if running under Rosetta on macOS ARM.

    Returns:
        Warning message if Rosetta detected, None otherwise.
    """
    if sys.platform != "darwin":
        return None

    machine = platform.machine()
    if machine == "x86_64":
        try:
            result = subprocess.run(
                ["sysctl", "-n", "machdep.cpu.brand_string"],
                capture_output=True,
                text=True,
                timeout=5,
            )
            if "Apple" in result.stdout:
                return (
                    "Warning: QGIS is running under Rosetta (x86_64 emulation) "
                    "on Apple Silicon. This may cause compatibility issues. "
                    "Consider using the native ARM64 version of QGIS."
                )
        except Exception:
            pass
    return None


# ---------------------------------------------------------------------------
# CUDA flag persistence
# ---------------------------------------------------------------------------


def _write_cuda_flag(value: str):
    """Persist CUDA install state.

    Args:
        value: One of 'cuda', 'cpu', or 'cuda_fallback'.
    """
    if value == "cuda_fallback":
        content = f"cuda_fallback:{_CUDA_LOGIC_VERSION}"
    else:
        content = value
    try:
        os.makedirs(os.path.dirname(CUDA_FLAG_FILE), exist_ok=True)
        with open(CUDA_FLAG_FILE, "w", encoding="utf-8") as f:
            f.write(content)
    except (OSError, IOError) as e:
        _log(f"Failed to write CUDA flag: {e}", Qgis.Warning)


def _read_cuda_flag() -> Optional[str]:
    """Read CUDA install state.

    Returns:
        One of 'cuda', 'cpu', 'cuda_fallback', or None.
    """
    try:
        with open(CUDA_FLAG_FILE, "r", encoding="utf-8") as f:
            value = f.read().strip()
        base = value.split(":")[0]
        if base in ("cuda", "cpu", "cuda_fallback"):
            return base
    except (OSError, IOError):
        pass
    return None


# ---------------------------------------------------------------------------
# Dependency hash tracking
# ---------------------------------------------------------------------------


def _compute_deps_hash() -> str:
    """Compute MD5 hash of REQUIRED_PACKAGES + install logic version.

    Returns:
        Hex digest string.
    """
    data = repr(_get_required_packages()).encode("utf-8")
    data += _INSTALL_LOGIC_VERSION.encode("utf-8")
    return hashlib.md5(data, usedforsecurity=False).hexdigest()


def _get_required_packages_for_platform(platform_name: str) -> List[Tuple[str, str]]:
    """Return dependency list for a target platform.

    Args:
        platform_name: Python platform name such as ``win32``, ``darwin``, or
            ``linux``.

    Returns:
        Platform-aware dependency tuples of distribution name and specifier.
    """
    packages = list(REQUIRED_PACKAGES)
    if platform_name == "darwin":
        # Keep sam3 as a separate optional package on macOS. Installing the
        # samgeo3 extra would make segment-geospatial require sam3 and block
        # fallback when sam3 cannot be installed.
        packages = [
            (
                ("segment-geospatial", ver)
                if name == "segment-geospatial[samgeo3]"
                else (name, ver)
            )
            for name, ver in packages
        ]
    if platform_name == "win32":
        sam3_idx = next(
            (i for i, (name, _) in enumerate(packages) if name == "sam3"),
            len(packages),
        )
        packages.insert(sam3_idx, ("triton-windows", ""))
    return packages


def _get_required_packages() -> List[Tuple[str, str]]:
    """Return platform-aware dependency list.

    On Windows, install ``triton-windows`` so SamGeo3/SAM3 imports can resolve
    ``import triton`` in the managed venv subprocess worker.
    """
    return _get_required_packages_for_platform(sys.platform)


def get_qgis_dependency_specs(
    platform_name: Optional[str] = None,
    python_version: str = "3.12",
    include_python: bool = True,
) -> List[str]:
    """Return QGIS plugin dependency specifiers for resolver dry-runs.

    Args:
        platform_name: Target Python platform. Defaults to the running platform.
        python_version: Target Python version used by the QGIS plugin workflow.
        include_python: Include a synthetic Python constraint for diagnostics.

    Returns:
        Requirement specifier strings suitable for resolver checks.
    """
    target_platform = platform_name or sys.platform
    specs = []
    if include_python:
        specs.append("python=={}.*".format(python_version))
    for name, version_spec in _get_required_packages_for_platform(target_platform):
        specs.append("{}{}".format(name, version_spec))
    return specs


def _uv_platform_name(platform_name: str) -> str:
    """Map Python ``sys.platform`` names to uv resolver platform names."""
    if platform_name == "win32":
        return "windows"
    if platform_name == "darwin":
        return "macos"
    return "linux"


def _looks_like_resolution_conflict(output: str) -> bool:
    """Return True if resolver output describes unsatisfiable constraints."""
    output_lower = (output or "").lower()
    patterns = (
        "no solution found",
        "resolutionimpossible",
        "resolution impossible",
        "unsatisfiable",
        "cannot install",
        "conflicting dependencies",
        "because you require",
        "no matching distribution found",
        "has no wheels",
        "requires-python",
    )
    return any(pattern in output_lower for pattern in patterns)


def _extract_relevant_specs(output: str, package_specs: List[str]) -> List[str]:
    """Find requested specs mentioned by resolver output."""
    output_key = (output or "").lower().replace("_", "-")
    relevant = []
    for spec in package_specs:
        name = re.split(r"[><=!]", spec, maxsplit=1)[0].strip()
        if name and name.lower().replace("_", "-") in output_key:
            relevant.append(spec)
    return relevant


def format_dependency_resolution_diagnostic(
    output: str,
    package_specs: List[str],
    python_version: str,
    platform_name: str,
) -> str:
    """Format resolver failures as actionable user-facing diagnostics.

    Args:
        output: Combined stdout/stderr from the dependency resolver.
        package_specs: Requirement specifiers involved in the attempted resolve.
        python_version: Target Python version.
        platform_name: Target Python platform.

    Returns:
        Concise diagnostic text for QGIS users and CI logs.
    """
    platform_label = {
        "win32": "Windows",
        "darwin": "macOS",
        "linux": "Linux",
    }.get(platform_name, platform_name)
    relevant = _extract_relevant_specs(output, package_specs)
    conflict = _looks_like_resolution_conflict(output)
    lines = [
        "Dependency resolution failed before installation for the GeoAI QGIS plugin.",
        "Target environment: {} + Python {}.".format(platform_label, python_version),
    ]
    if conflict:
        lines.append(
            "The resolver reported unsatisfiable or impossible version constraints."
        )
    if relevant:
        lines.append("Relevant constraints: {}.".format(", ".join(relevant[:8])))
    lines.append(
        "Try updating the pinned package versions in qgis_plugin/geoai/core/"
        "venv_manager.py, or relax exact pins when upstream packages do not "
        "publish wheels for this Python/platform combination."
    )
    if output:
        lines.append("Resolver output: {}".format(output.strip()[:1200]))
    return "\n".join(lines)


def resolve_qgis_dependencies(
    python_version: str = "3.12",
    platform_name: str = "win32",
    resolver: str = "uv",
    timeout: int = 600,
    cuda_index: Optional[str] = None,
) -> Tuple[bool, str]:
    """Dry-run dependency resolution for the QGIS plugin install environment.

    This is intended for CI and support diagnostics. It resolves the dependency
    set without installing large AI packages.

    Args:
        python_version: Target Python version, e.g. ``3.12``.
        platform_name: Target Python platform, e.g. ``win32``.
        resolver: Resolver backend. Currently only ``uv`` is supported.
        timeout: Subprocess timeout in seconds.
        cuda_index: Optional PyTorch CUDA wheel index (e.g. ``cu126``). When
            set, the resolve mirrors the real GPU install by adding the
            PyTorch ``--extra-index-url`` and the multi-index strategy so CI
            reproduces the index configuration users actually hit. See
            https://github.com/opengeos/geoai/issues/829.

    Returns:
        Tuple of success flag and diagnostic message.
    """
    if resolver != "uv":
        return False, "Unsupported resolver: {}".format(resolver)

    package_specs = get_qgis_dependency_specs(
        platform_name=platform_name,
        python_version=python_version,
        include_python=False,
    )
    cmd = [
        "uv",
        "pip",
        "compile",
        "--python-version",
        python_version,
        "--python-platform",
        _uv_platform_name(platform_name),
        "--quiet",
    ]
    if cuda_index:
        cmd.extend(
            [
                "--extra-index-url",
                "https://download.pytorch.org/whl/{}".format(cuda_index),
            ]
        )
        cmd.extend(_UV_MULTI_INDEX_STRATEGY)
    cmd.append("-")
    requirements = "\n".join(package_specs) + "\n"
    try:
        result = subprocess.run(
            cmd,
            input=requirements,
            capture_output=True,
            text=True,
            timeout=timeout,
        )
    except FileNotFoundError:
        return False, "uv is not installed; install uv to run dependency resolution."
    except subprocess.TimeoutExpired:
        return False, "Dependency resolution timed out after {} seconds.".format(
            timeout
        )

    output = (result.stderr or result.stdout or "").strip()
    if result.returncode == 0:
        return (
            True,
            "Dependency resolution succeeded for QGIS plugin on {} Python {}.".format(
                {"win32": "Windows"}.get(platform_name, platform_name), python_version
            ),
        )
    return (
        False,
        format_dependency_resolution_diagnostic(
            output,
            package_specs=package_specs,
            python_version=python_version,
            platform_name=platform_name,
        ),
    )


def _read_deps_hash() -> Optional[str]:
    """Read stored deps hash from the venv directory.

    Returns:
        The stored hash string, or None if not found.
    """
    try:
        with open(DEPS_HASH_FILE, "r", encoding="utf-8") as f:
            return f.read().strip()
    except (OSError, IOError):
        return None


def _write_deps_hash():
    """Write the current deps hash to the venv directory."""
    try:
        os.makedirs(os.path.dirname(DEPS_HASH_FILE), exist_ok=True)
        with open(DEPS_HASH_FILE, "w", encoding="utf-8") as f:
            f.write(_compute_deps_hash())
    except (OSError, IOError) as e:
        _log(f"Failed to write deps hash: {e}", Qgis.Warning)


# ---------------------------------------------------------------------------
# GPU detection
# ---------------------------------------------------------------------------


def detect_nvidia_gpu() -> Tuple[bool, dict]:
    """Detect if an NVIDIA GPU is present by querying nvidia-smi.

    Results are cached for the lifetime of the QGIS session.

    Returns:
        Tuple of (has_gpu, info_dict). info_dict keys: name, compute_cap,
        driver_version, memory_mb (any key may be missing).
    """
    global _gpu_detect_cache
    if _gpu_detect_cache is not None:
        return _gpu_detect_cache

    try:
        subprocess_kwargs = _get_subprocess_kwargs()
        result = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=name,compute_cap,driver_version,memory.total",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=5,
            **subprocess_kwargs,
        )
        if result.returncode == 0 and result.stdout.strip():
            lines = result.stdout.strip().split("\n")
            best_gpu = {}
            best_compute_cap = -1.0

            for line in lines:
                line = line.strip()
                if not line:
                    continue
                parts = [p.strip() for p in line.split(",")]

                gpu_info = {}
                if len(parts) >= 1 and parts[0]:
                    gpu_info["name"] = parts[0]
                if len(parts) >= 2 and parts[1]:
                    try:
                        gpu_info["compute_cap"] = float(parts[1])
                    except ValueError:
                        pass
                if len(parts) >= 3 and parts[2]:
                    gpu_info["driver_version"] = parts[2]
                if len(parts) >= 4 and parts[3]:
                    try:
                        gpu_info["memory_mb"] = int(float(parts[3]))
                    except ValueError:
                        pass

                cc = gpu_info.get("compute_cap", 0.0)
                if cc > best_compute_cap:
                    best_compute_cap = cc
                    best_gpu = gpu_info

            if not best_gpu:
                _gpu_detect_cache = (False, {})
                return _gpu_detect_cache

            _log(
                "NVIDIA GPU detected (best of {}): {}".format(len(lines), best_gpu),
                Qgis.Info,
            )
            _gpu_detect_cache = (True, best_gpu)
            return _gpu_detect_cache
    except FileNotFoundError:
        pass
    except subprocess.TimeoutExpired:
        _log("nvidia-smi timed out", Qgis.Warning)
    except Exception as e:
        _log(f"nvidia-smi check failed: {e}", Qgis.Warning)

    _gpu_detect_cache = (False, {})
    return _gpu_detect_cache


def _select_cuda_index(gpu_info: dict) -> Optional[str]:
    """Choose the correct PyTorch CUDA wheel index based on GPU info.

    Args:
        gpu_info: Dict with GPU information from detect_nvidia_gpu().

    Returns:
        'cu128', 'cu126', 'cu124', or None if driver is too old.
    """
    compute_cap = gpu_info.get("compute_cap")
    gpu_name = gpu_info.get("name", "")

    if compute_cap is not None:
        needs_cu128 = compute_cap >= _MIN_COMPUTE_CAP_FOR_CU128
    else:
        needs_cu128 = "RTX 50" in gpu_name.upper()

    driver_str = gpu_info.get("driver_version", "")
    driver_major = None
    if driver_str:
        try:
            driver_major = int(driver_str.split(".")[0])
        except (ValueError, IndexError):
            _log(
                f"Could not parse driver version: {driver_str}",
                Qgis.Warning,
            )

    if needs_cu128:
        cuda_index = "cu128"
    else:
        # On Windows, prefer cu126 when the driver is recent enough. This
        # improves compatibility with newer packages that expect CUDA 12.6+.
        if (
            sys.platform == "win32"
            and driver_major is not None
            and driver_major >= _CUDA_DRIVER_REQUIREMENTS.get("cu126", 0)
        ):
            cuda_index = "cu126"
        else:
            cuda_index = "cu124"

    if driver_major is not None:
        required = _CUDA_DRIVER_REQUIREMENTS.get(cuda_index, 0)
        if driver_major < required:
            _log(
                "NVIDIA driver {} too old for {} (needs >= {}), "
                "will use CPU instead".format(driver_str, cuda_index, required),
                Qgis.Warning,
            )
            return None

    return cuda_index


# ---------------------------------------------------------------------------
# Error detection helpers
# ---------------------------------------------------------------------------

# Keep these specific: a bare "ssl" substring also matches package names
# such as ``pyopenssl`` and misreports resolver failures as TLS problems.
_SSL_ERROR_PATTERNS = [
    "certificate verify failed",
    "CERTIFICATE_VERIFY_FAILED",
    "SSLCertVerificationError",
    "tlsv1 alert",
    "tls error",
    "unable to get local issuer certificate",
    "self signed certificate in certificate chain",
    "invalid peer certificate",
    "invalid certificate",
    "unknownissuer",
    "unknown issuer",
    "certificate unknown",
]

# "ssl:", "ssl error", "ssl module" and "sslerror" as a standalone word, so
# that "[SSL: ...]" and "requests.exceptions.SSLError" match but a package
# name such as "pyopenssl:" does not.
_SSL_WORD_RE = re.compile(r"(?<![a-z0-9_-])ssl(?::| error| module|error)")

_NETWORK_ERROR_PATTERNS = [
    "connectionreseterror",
    "connection aborted",
    "connection was forcibly closed",
    "remotedisconnected",
    "connectionerror",
    "newconnectionerror",
    "maxretryerror",
    "protocolerror",
    "readtimeouterror",
    "connecttimeouterror",
    "network is unreachable",
    "temporary failure in name resolution",
    "name or service not known",
]

# Windows NTSTATUS crash codes
_WINDOWS_CRASH_CODES = {
    3221225477,  # 0xC0000005 unsigned - ACCESS_VIOLATION
    -1073741819,  # 0xC0000005 signed
    3221225725,  # 0xC00000FD unsigned - STACK_OVERFLOW
    -1073741571,  # 0xC00000FD signed
    3221225781,  # 0xC0000135 unsigned - DLL_NOT_FOUND
    -1073741515,  # 0xC0000135 signed
}

_INSECURE_PACKAGE_HOSTS = (
    "pypi.org",
    "pypi.python.org",
    "files.pythonhosted.org",
    "download.pytorch.org",
)

_TORCH_DISTRIBUTIONS = ("torch", "torchvision")

# Characters of installer output kept in a user-facing error message. Large
# enough that uv's nested "Caused by:" chain survives; the message is also
# written to the QGIS log in full.
_ERROR_DETAIL_LIMIT = 1200

# Characters of installer output kept for failure classification. Generous
# enough that a TLS error in the middle of a long resolve survives, while a
# runaway multi-megabyte log cannot flood the QGIS log or the dialog.
_CLASSIFY_OUTPUT_LIMIT = 50000

# When a uv install also points at the PyTorch wheel index via
# ``--extra-index-url``, uv defaults to the "first-index" strategy and only
# considers a package on the first index that lists it. The PyTorch index
# hosts stale copies of common packages (e.g. ``requests==2.28.1``), which
# makes geoai-py's transitive requirement of ``requests>=2.32.2`` (via
# ``datasets``) unsatisfiable and aborts the whole install. Telling uv to
# consider all indexes lets the newest compatible version win (pulled from
# PyPI) while ``torch``/``torchvision`` still come from the PyTorch index.
# See https://github.com/opengeos/geoai/issues/829.
#
# Tradeoff: uv documents ``unsafe-best-match`` as relaxing its dependency-
# confusion protection, since it lets any configured index supply the winning
# version for a given package name. That is acceptable here because both
# indexes (PyPI and download.pytorch.org) are official and trusted, and the
# torch distributions themselves stay pinned to the installed build via the
# ``--constraint`` file written alongside these args.
_UV_MULTI_INDEX_STRATEGY = ("--index-strategy", "unsafe-best-match")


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


def _describe_install_failure(
    package_name: str,
    output: str,
    package_specs: List[str],
    returncode: Optional[int] = None,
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

    Returns:
        A message suitable for the install dialog.
    """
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
        ).format(package_name, CACHE_DIR, detail)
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


# ---------------------------------------------------------------------------
# Subprocess helpers
# ---------------------------------------------------------------------------


def _get_clean_env_for_venv() -> dict:
    """Get a clean environment dict for subprocess calls.

    Strips QGIS-specific variables to prevent interference.

    Returns:
        A clean copy of os.environ.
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
    # Workers load a single OpenMP runtime, so keep libomp's duplicate check
    # on there when the plugin (not the user) relaxed it for QGIS itself.
    if _OPENMP_OVERRIDE_SET_BY_PLUGIN:
        env.pop("KMP_DUPLICATE_LIB_OK", None)
    env["PYTHONIOENCODING"] = "utf-8"
    # Never let packages from the user site (e.g. %APPDATA%\Python\Python312)
    # shadow the managed venv. Issue #977 had a stale geoai-py imported from
    # there while the venv's own packages were invisible.
    env["PYTHONNOUSERSITE"] = "1"

    # Ensure CUDA libraries are discoverable for GPU-accelerated torch.
    # QGIS desktop launchers may not inherit the user's shell profile,
    # so CUDA_PATH and LD_LIBRARY_PATH may be empty.
    _cuda_lib_dirs = []
    cuda_path = env.get("CUDA_PATH", "")
    if cuda_path:
        _cuda_lib_dirs.append(os.path.join(cuda_path, "lib64"))
    for candidate in ("/opt/cuda/lib64", "/usr/local/cuda/lib64"):
        if os.path.isdir(candidate) and candidate not in _cuda_lib_dirs:
            _cuda_lib_dirs.append(candidate)
    if _cuda_lib_dirs:
        existing = env.get("LD_LIBRARY_PATH", "")
        parts = [p for p in existing.split(":") if p]
        for d in _cuda_lib_dirs:
            if d not in parts:
                parts.append(d)
        env["LD_LIBRARY_PATH"] = ":".join(parts)

    proxy_url = _get_qgis_proxy_settings()
    if proxy_url:
        env.setdefault("HTTP_PROXY", proxy_url)
        env.setdefault("HTTPS_PROXY", proxy_url)

    _apply_package_host_env(env)
    return env


def _get_subprocess_kwargs() -> dict:
    """Get platform-specific subprocess kwargs.

    Includes a safe ``cwd`` so that the venv Python never finds the QGIS
    plugin package (also named ``geoai``) via the current working directory.

    Returns:
        Dict with cwd and startupinfo (Windows).
    """
    os.makedirs(CACHE_DIR, exist_ok=True)
    kwargs = {"cwd": CACHE_DIR}
    if sys.platform == "win32":
        startupinfo = subprocess.STARTUPINFO()
        startupinfo.dwFlags |= subprocess.STARTF_USESHOWWINDOW
        startupinfo.wShowWindow = subprocess.SW_HIDE
        kwargs["startupinfo"] = startupinfo
        kwargs["creationflags"] = subprocess.CREATE_NO_WINDOW
    return kwargs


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


def _get_qgis_proxy_settings() -> Optional[str]:
    """Read proxy configuration from QGIS settings.

    Returns:
        A proxy URL string, or None if not configured.
    """
    try:
        from qgis.core import QgsSettings
        from urllib.parse import quote as url_quote

        settings = QgsSettings()
        enabled = settings.value("proxy/proxyEnabled", False, type=bool)
        if not enabled:
            return None

        host = settings.value("proxy/proxyHost", "", type=str)
        if not host:
            return None

        port = settings.value("proxy/proxyPort", "", type=str)
        user = settings.value("proxy/proxyUser", "", type=str)
        password = settings.value("proxy/proxyPassword", "", type=str)

        proxy_url = "http://"
        if user:
            proxy_url += url_quote(user, safe="")
            if password:
                proxy_url += ":" + url_quote(password, safe="")
            proxy_url += "@"
        proxy_url += host
        if port:
            proxy_url += f":{port}"
        return proxy_url
    except Exception as e:
        _log(f"Could not read QGIS proxy settings: {e}", Qgis.Warning)
        return None


def _get_pip_proxy_args() -> List[str]:
    """Return an empty list; proxy settings are passed via environment variables.

    Proxy URLs (which may contain credentials) are injected exclusively via
    ``HTTP_PROXY`` and ``HTTPS_PROXY`` in ``_get_clean_env_for_venv()`` so
    credentials never appear in process command-line arguments.

    Returns:
        An empty list.
    """
    return []


# ---------------------------------------------------------------------------
# Venv path helpers
# ---------------------------------------------------------------------------


def get_venv_dir() -> str:
    """Get the venv directory path.

    Returns:
        Path to the virtual environment directory.
    """
    return VENV_DIR


def get_venv_site_packages(venv_dir: str = None) -> str:
    """Get the site-packages directory within the venv.

    Args:
        venv_dir: Optional venv directory path. Uses VENV_DIR if None.

    Returns:
        Path to the site-packages directory.
    """
    if venv_dir is None:
        venv_dir = VENV_DIR

    if sys.platform == "win32":
        return os.path.join(venv_dir, "Lib", "site-packages")
    else:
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


def get_venv_python_path(venv_dir: str = None) -> str:
    """Get the Python executable path within the venv.

    Args:
        venv_dir: Optional venv directory path. Uses VENV_DIR if None.

    Returns:
        Path to the venv Python executable.
    """
    if venv_dir is None:
        venv_dir = VENV_DIR

    if sys.platform == "win32":
        return os.path.join(venv_dir, "Scripts", "python.exe")
    else:
        return os.path.join(venv_dir, "bin", "python3")


def get_venv_pip_path(venv_dir: str = None) -> str:
    """Get the pip executable path within the venv.

    Args:
        venv_dir: Optional venv directory path. Uses VENV_DIR if None.

    Returns:
        Path to the venv pip executable.
    """
    if venv_dir is None:
        venv_dir = VENV_DIR

    if sys.platform == "win32":
        return os.path.join(venv_dir, "Scripts", "pip.exe")
    else:
        return os.path.join(venv_dir, "bin", "pip")


def venv_exists(venv_dir: str = None) -> bool:
    """Check if the venv exists and has a Python executable.

    Args:
        venv_dir: Optional venv directory path. Uses VENV_DIR if None.

    Returns:
        True if the venv Python executable exists.
    """
    if venv_dir is None:
        venv_dir = VENV_DIR
    python_path = get_venv_python_path(venv_dir)
    return os.path.exists(python_path)


def _read_pyvenv_cfg(venv_dir: str = None) -> dict:
    """Parse a venv's ``pyvenv.cfg`` into a dict with lower-cased keys.

    Args:
        venv_dir: Optional venv directory path. Uses VENV_DIR if None.

    Returns:
        The key/value pairs, or an empty dict when the file is unreadable.
    """
    if venv_dir is None:
        venv_dir = VENV_DIR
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


def _read_pyvenv_cfg_version(venv_dir: str = None) -> Optional[Tuple[int, int]]:
    """Read the Python major/minor version recorded in ``pyvenv.cfg``.

    uv writes ``version_info`` and the stdlib ``venv`` module writes
    ``version``; either is accepted.

    Args:
        venv_dir: Optional venv directory path. Uses VENV_DIR if None.

    Returns:
        ``(major, minor)``, or None when the file or key is missing or
        unparsable.
    """
    values = _read_pyvenv_cfg(venv_dir)
    raw = values.get("version_info") or values.get("version")
    if not raw:
        return None
    match = re.match(r"(\d+)\.(\d+)", raw)
    if not match:
        return None
    return int(match.group(1)), int(match.group(2))


def venv_python_version_matches(venv_dir: str = None) -> bool:
    """Check that the venv was built for the Python version QGIS runs.

    The cache directory is shared across QGIS upgrades, so a venv (or the
    standalone interpreter it points at) can be left over from an older
    Python. uv trusts ``pyvenv.cfg`` and then installs wheels for the wrong
    ABI, e.g. ``cp39`` wheels into a Python 3.12 venv, which crash on import.
    See issue #964.

    This only reads ``pyvenv.cfg``, so it is cheap enough for the main thread.

    Args:
        venv_dir: Optional venv directory path. Uses VENV_DIR if None.

    Returns:
        False when ``pyvenv.cfg`` records a different major/minor version
        than the running QGIS Python, True otherwise (including when the
        version cannot be read).
    """
    recorded = _read_pyvenv_cfg_version(venv_dir)
    if recorded is None:
        return True
    expected = (sys.version_info.major, sys.version_info.minor)
    if recorded != expected:
        _log(
            "Venv pyvenv.cfg records Python {}.{} but QGIS runs Python {}.{}".format(
                recorded[0], recorded[1], expected[0], expected[1]
            ),
            Qgis.Warning,
        )
        return False
    return True


def venv_python_works(venv_dir: str = None) -> bool:
    """Check that the venv interpreter exists *and* actually runs.

    ``venv_exists`` only stats the executable, so a venv left half-created by
    an interrupted install (or with its interpreter quarantined by antivirus)
    looks healthy and is reused forever. uv then fails with "Failed to inspect
    Python interpreter", which no reinstall can clear. See issue #850.

    Args:
        venv_dir: Optional venv directory path. Uses VENV_DIR if None.

    Returns:
        True if the interpreter runs successfully.
    """
    if not venv_exists(venv_dir):
        return False

    if not venv_python_version_matches(venv_dir):
        return False

    # Exit 1: the interpreter runs but does not activate the venv (issue #951).
    # Exit 2: it runs a different Python than QGIS, e.g. a standalone
    # interpreter replaced under an older venv (issue #964).
    expected = (sys.version_info.major, sys.version_info.minor)
    probe = (
        "import sys; venv_ok = sys.prefix != sys.base_prefix; "
        "sys.exit(2 if tuple(sys.version_info[:2]) != {!r} "
        "else (0 if venv_ok else 1))"
    ).format(expected)

    python_path = get_venv_python_path(venv_dir)
    try:
        result = subprocess.run(
            [python_path, "-c", probe],
            capture_output=True,
            text=True,
            timeout=60,
            env=_get_clean_env_for_venv(),
            **_get_subprocess_kwargs(),
        )
    except subprocess.TimeoutExpired:
        # A slow first launch (antivirus scanning a fresh interpreter) is not
        # proof of breakage, and the caller reacts by deleting the venv. Keep
        # it: a real fault resurfaces as an install error with full output.
        _log(
            "Venv interpreter check timed out; assuming it is usable",
            Qgis.Warning,
        )
        return True
    except (OSError, subprocess.SubprocessError) as e:
        _log("Venv interpreter is not runnable: {}".format(e), Qgis.Warning)
        return False

    if result.returncode != 0:
        _log(
            "Venv interpreter exited with code {}: {}".format(
                result.returncode,
                _truncate_error(result.stderr or result.stdout or ""),
            ),
            Qgis.Warning,
        )
        return False
    return True


def ensure_venv_packages_available() -> bool:
    """Add the venv site-packages to sys.path so packages can be imported.

    Returns:
        True if packages were made available, False otherwise.
    """
    if not venv_exists():
        _log("Venv does not exist, cannot load packages", Qgis.Warning)
        return False

    site_packages = get_venv_site_packages()
    if not os.path.exists(site_packages):
        _log(f"Venv site-packages not found: {site_packages}", Qgis.Warning)
        return False

    if site_packages not in sys.path:
        sys.path.insert(0, site_packages)
        _log(f"Added venv site-packages to sys.path: {site_packages}", Qgis.Info)

    # Fix PROJ database for the venv's pyproj / rasterio / pyogrio.
    # QGIS may set PROJ_LIB to its own PROJ data, but the venv's pyproj
    # bundles its own proj.db and needs PROJ_DATA to point there.
    _fix_proj_data(site_packages)

    # On macOS, the venv's torch bundles its own libomp. When QGIS has
    # already loaded another OpenMP runtime (conda-forge QGIS does), the
    # in-process torch import used by several panels aborts QGIS unless
    # duplicate runtimes are allowed.
    if sys.platform == "darwin":
        _allow_duplicate_openmp_runtime()

    # On Windows, register DLL directories for native packages (torch, etc.)
    # so that the OS loader can find their DLLs when importing from the venv
    # inside QGIS's process.  Also patch geoai/__init__.py to guard
    # torch-dependent imports against DLL load failures (WinError 127).
    if sys.platform == "win32":
        _add_windows_dll_directories(site_packages)
        _repair_corrupted_geoai_init(site_packages)
        patch_geoai_init_for_torch_guard(site_packages)

    # Fix stale typing_extensions (QGIS may load old version missing TypeIs)
    if "typing_extensions" in sys.modules:
        try:
            typing_ext = sys.modules["typing_extensions"]
            if not hasattr(typing_ext, "TypeIs"):
                old_ver = getattr(typing_ext, "__version__", "unknown")
                del sys.modules["typing_extensions"]
                import typing_extensions as new_te

                _log(
                    "Reloaded typing_extensions {} -> {} from venv".format(
                        old_ver, new_te.__version__
                    ),
                    Qgis.Info,
                )
        except Exception:
            _log(
                "Failed to reload typing_extensions, torch may fail",
                Qgis.Warning,
            )

    return True


def _add_windows_dll_directories(site_packages: str) -> None:
    """Register DLL search directories for native packages on Windows.

    Torch and other native packages ship DLLs in subdirectories (e.g.
    ``torch/lib/``) that the OS loader doesn't search by default when loading
    from a foreign venv inside QGIS's process.  We add them via
    ``os.add_dll_directory()`` and also prepend to ``PATH`` to cover legacy
    ``LoadLibrary`` calls without search flags.

    Args:
        site_packages: Path to the venv site-packages directory.
    """
    dll_dirs = [
        os.path.join(site_packages, "torch", "lib"),
        os.path.join(site_packages, "torch", "bin"),
        os.path.join(site_packages, "torchvision"),
    ]

    path_parts = os.environ.get("PATH", "").split(os.pathsep)
    for dll_dir in dll_dirs:
        if os.path.isdir(dll_dir):
            try:
                os.add_dll_directory(dll_dir)
                _log(f"Added DLL directory: {dll_dir}", Qgis.Info)
            except OSError as exc:
                _log(f"add_dll_directory({dll_dir}) failed: {exc}", Qgis.Warning)
            if dll_dir not in path_parts:
                path_parts.insert(0, dll_dir)

    os.environ["PATH"] = os.pathsep.join(path_parts)


def _repair_corrupted_geoai_init(site_packages: str) -> None:
    """Detect and repair a corrupted geoai/__init__.py in the venv.

    A previous version of the patching logic could produce invalid Python
    (empty ``try:`` blocks).  If the file fails to compile, reinstall
    geoai-py to get a clean copy.

    Args:
        site_packages: Path to venv site-packages directory.
    """
    init_path = os.path.join(site_packages, "geoai", "__init__.py")
    if not os.path.exists(init_path):
        return

    try:
        with open(init_path, "r", encoding="utf-8") as f:
            source = f.read()
        compile(source, init_path, "exec")
        # File compiles OK — nothing to repair.
        return
    except SyntaxError as exc:
        _log(
            "geoai/__init__.py has syntax error (line {}), "
            "reinstalling geoai-py to repair...".format(exc.lineno),
            Qgis.Warning,
        )

    # Reinstall geoai-py to get a clean copy.
    from .uv_manager import get_uv_path, uv_exists

    python_path = get_venv_python_path()
    env = _get_clean_env_for_venv()
    subprocess_kwargs = _get_subprocess_kwargs()

    try:
        if uv_exists():
            cmd = [
                get_uv_path(),
                "pip",
                "install",
                "--python",
                python_path,
                "--force-reinstall",
                "--no-deps",
                "geoai-py",
            ]
        else:
            cmd = [
                python_path,
                "-m",
                "pip",
                "install",
                "--force-reinstall",
                "--no-deps",
                "--no-warn-script-location",
                "--disable-pip-version-check",
                "geoai-py",
            ]
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=120,
            env=env,
            **subprocess_kwargs,
        )
        if result.returncode == 0:
            _log("Repaired geoai-py via reinstall", Qgis.Success)
        else:
            err = result.stderr or result.stdout or ""
            _log(
                "Failed to repair geoai-py: {}".format(err[:200]),
                Qgis.Warning,
            )
    except Exception as exc:
        _log("Exception repairing geoai-py: {}".format(exc), Qgis.Warning)


def patch_geoai_init_for_torch_guard(site_packages: str = None) -> bool:
    """Patch the venv's geoai package for Windows DLL load failures.

    On Windows, torch DLLs may fail to load inside QGIS's Python process
    (WinError 127), raising ``OSError`` instead of ``ImportError``.

    This function applies two transformations:

    1. **Widen existing guards**: ``except ImportError:`` →
       ``except (ImportError, OSError):`` so existing try/except blocks
       also catch DLL load failures.

    2. **Wrap bare imports**: Any torch-dependent ``from .xxx import ...``
       that is NOT already inside a ``try`` block gets wrapped in
       ``try: ... except (ImportError, OSError): pass``.

    Both ``geoai/__init__.py`` and ``geoai/tools/__init__.py`` are patched.
    The result is verified with ``compile()`` before writing — if the
    patched code would have a syntax error, the file is left unchanged.

    This is idempotent — already-patched files are left unchanged.

    Args:
        site_packages: Path to venv site-packages. Uses default if None.

    Returns:
        True if patched (or already patched), False on failure.
    """
    if site_packages is None:
        site_packages = get_venv_site_packages()

    geoai_dir = os.path.join(site_packages, "geoai")

    # Files to patch with the simple except replacement.
    simple_targets = [
        os.path.join(geoai_dir, "__init__.py"),
        os.path.join(geoai_dir, "tools", "__init__.py"),
    ]

    any_patched = False

    for filepath in simple_targets:
        if not os.path.exists(filepath):
            continue

        try:
            with open(filepath, "r", encoding="utf-8") as f:
                content = f.read()

            new_content = content.replace(
                "except ImportError:", "except (ImportError, OSError):"
            )

            if new_content != content:
                with open(filepath, "w", encoding="utf-8") as f:
                    f.write(new_content)
                rel = os.path.relpath(filepath, site_packages)
                _log("Patched {} (except widening)".format(rel), Qgis.Info)
                any_patched = True

        except Exception as exc:
            rel = os.path.relpath(filepath, site_packages)
            _log("Failed to patch {}: {}".format(rel, exc), Qgis.Warning)

    # Wrap bare torch-dependent imports in geoai/__init__.py.
    init_path = os.path.join(geoai_dir, "__init__.py")
    if os.path.exists(init_path):
        try:
            any_patched |= _wrap_bare_imports(init_path)
        except Exception as exc:
            _log("Failed to wrap bare imports: {}".format(exc), Qgis.Warning)

    if not any_patched:
        _log("geoai package already patched, no changes needed", Qgis.Info)

    return True


def _wrap_bare_imports(filepath: str) -> bool:
    """Wrap bare torch-dependent imports in try/except guards.

    Processes the file line-by-line to find import statements that match
    known torch-dependent patterns and are NOT already inside a try block.
    Wraps them in ``try: ... except (ImportError, OSError): pass``.

    The patched content is verified with ``compile()`` before writing.

    Args:
        filepath: Path to the Python file to patch.

    Returns:
        True if the file was modified.
    """
    # Patterns that indicate torch-dependent imports.
    bare_patterns = [
        "from .geoai import",
        "from .dinov3 import",
        "from .timm_train import",
        "from .recognize import",
        "from .timm_segment import",
        "from .timm_regress import",
        "from . import tools",
        "from .tools import",
        "from .object_detect import",
        "from .water import",
        "from .canopy import",
        "from .change_detection import",
        "from .prithvi import",
        "from .moondream import",
        "from .map_widgets import",
        "from .onnx import",
    ]

    with open(filepath, "r", encoding="utf-8") as f:
        lines = f.readlines()

    new_lines = []
    i = 0
    modified = False

    while i < len(lines):
        line = lines[i]
        stripped = line.strip()

        # Check if this line starts a bare import matching our patterns.
        matches_pattern = any(stripped.startswith(p) for p in bare_patterns)

        if matches_pattern:
            # Check if already inside a try block (look at preceding
            # non-blank lines for "try:").
            already_guarded = False
            for j in range(len(new_lines) - 1, max(len(new_lines) - 5, -1), -1):
                prev = new_lines[j].strip()
                if prev == "try:":
                    already_guarded = True
                    break
                if prev and not prev.startswith("#"):
                    break  # Non-blank, non-comment line that isn't try:

            if already_guarded:
                new_lines.append(line)
                i += 1
                continue

            # Collect the full import statement (may span multiple lines
            # if it uses parentheses).
            import_lines = [line]
            if "(" in line and ")" not in line:
                i += 1
                while i < len(lines):
                    import_lines.append(lines[i])
                    if ")" in lines[i]:
                        i += 1
                        break
                    i += 1
            else:
                i += 1

            # Determine indentation from the original line.
            indent = line[: len(line) - len(line.lstrip())]

            # Build the wrapped block.
            new_lines.append("{}try:\n".format(indent))
            for imp_line in import_lines:
                # Add 4 spaces of indentation to the import line.
                if imp_line.strip():
                    new_lines.append("{}    {}\n".format(indent, imp_line.strip()))
                else:
                    new_lines.append("\n")
            new_lines.append("{}except (ImportError, OSError):\n".format(indent))
            new_lines.append("{}    pass\n".format(indent))
            modified = True
        else:
            new_lines.append(line)
            i += 1

    if not modified:
        return False

    new_content = "".join(new_lines)

    # Safety check: verify the patched code compiles.
    try:
        compile(new_content, filepath, "exec")
    except SyntaxError as exc:
        _log(
            "Patched {} would have syntax error at line {}, "
            "skipping write".format(filepath, exc.lineno),
            Qgis.Warning,
        )
        return False

    with open(filepath, "w", encoding="utf-8") as f:
        f.write(new_content)
    _log(
        "Wrapped bare imports in {}".format(os.path.basename(filepath)),
        Qgis.Info,
    )
    return True


_OPENMP_RUNTIME_NAMES = ("libomp.dylib", "libiomp5.dylib", "libgomp.1.dylib")

# True once _allow_duplicate_openmp_runtime() set KMP_DUPLICATE_LIB_OK, so
# worker subprocesses can be started without it.
_OPENMP_OVERRIDE_SET_BY_PLUGIN = False


def _loaded_openmp_runtimes() -> List[str]:
    """List the OpenMP runtimes already loaded into this macOS process.

    Uses dyld's image list, so nothing new is loaded.

    Returns:
        Paths of loaded images whose file name is a known OpenMP runtime.
        Empty when the list cannot be read.
    """
    try:
        import ctypes

        libc = ctypes.CDLL("/usr/lib/libSystem.B.dylib")
        libc._dyld_image_count.restype = ctypes.c_uint32
        libc._dyld_get_image_name.restype = ctypes.c_char_p
        libc._dyld_get_image_name.argtypes = [ctypes.c_uint32]
        loaded = []
        for index in range(libc._dyld_image_count()):
            name = libc._dyld_get_image_name(index)
            if not name:
                continue
            path = name.decode("utf-8", "replace")
            if os.path.basename(path) in _OPENMP_RUNTIME_NAMES:
                loaded.append(path)
        return loaded
    except Exception:
        return []


def _allow_duplicate_openmp_runtime() -> None:
    """Let the venv's OpenMP runtime start next to one QGIS already loaded.

    PyTorch wheels for macOS ship their own ``libomp.dylib``. Importing
    torch from the venv into a QGIS process that has already loaded a
    different OpenMP runtime (for example a conda-forge QGIS) makes libomp
    abort the whole process with "OMP: Error #15".

    This sets ``KMP_DUPLICATE_LIB_OK=TRUE``, only when such a runtime is
    already loaded and the variable is unset or empty. It is a workaround:
    LLVM and Intel document two OpenMP runtimes in one process as
    unsupported, with possible thread oversubscription or wrong results,
    and the variable applies to the whole QGIS process. The alternative in
    this situation is QGIS aborting, so the risk is accepted there and
    nowhere else. ``_get_clean_env_for_venv`` drops the variable again for
    worker subprocesses, which run the heavy work with a single runtime.
    Only runtimes loaded when this runs are seen; one loaded later by
    another plugin is not.
    """
    global _OPENMP_OVERRIDE_SET_BY_PLUGIN
    if os.environ.get("KMP_DUPLICATE_LIB_OK"):
        return
    loaded = _loaded_openmp_runtimes()
    if not loaded:
        return
    os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
    _OPENMP_OVERRIDE_SET_BY_PLUGIN = True
    _log(
        "QGIS already loaded an OpenMP runtime ({}); set "
        "KMP_DUPLICATE_LIB_OK=TRUE so the venv's PyTorch can load its "
        "own instead of aborting QGIS".format(", ".join(loaded)),
        Qgis.Warning,
    )


def _fix_proj_data(site_packages: str) -> None:
    """Configure PROJ and GDAL data paths for the venv's geospatial libraries.

    Configures pyproj via its Python API (``pyproj.datadir.set_data_dir()``)
    instead of setting ``PROJ_DATA``/``PROJ_LIB`` environment variables.
    This avoids conflicts with pyogrio, which validates that ``PROJ_DATA``
    points to its own bundled data and raises
    "Could not correctly detect PROJ data files" otherwise.

    Args:
        site_packages: Path to the venv's site-packages directory.
    """
    # --- PROJ database ---
    proj_candidates = [
        os.path.join(site_packages, "pyproj", "proj_dir", "share", "proj"),
        os.path.join(site_packages, "rasterio", "proj_data"),
        os.path.join(site_packages, "pyogrio", "proj_data"),
    ]

    proj_data_dir = None
    for candidate in proj_candidates:
        proj_db = os.path.join(candidate, "proj.db")
        if os.path.exists(proj_db):
            proj_data_dir = candidate
            break

    if proj_data_dir:
        # Configure pyproj via its internal API instead of setting
        # PROJ_DATA/PROJ_LIB env vars.  Setting those env vars globally
        # causes pyogrio to fail ("Could not correctly detect PROJ data
        # files"); any temporary clearing needed for pyogrio writes is
        # handled by safe_to_file() in proj_utils.py.
        try:
            import pyproj.datadir

            pyproj.datadir.set_data_dir(proj_data_dir)
            _log(f"Set pyproj.datadir={proj_data_dir}", Qgis.Info)
        except Exception as exc:
            # Fallback: if pyproj API is unavailable, set env vars
            os.environ["PROJ_DATA"] = proj_data_dir
            os.environ["PROJ_LIB"] = proj_data_dir
            _log(
                f"Set PROJ_DATA={proj_data_dir} " f"(pyproj API unavailable: {exc})",
                Qgis.Info,
            )
    else:
        _log("No venv proj.db found; PROJ_DATA unchanged", Qgis.Warning)

    # --- GDAL data ---
    gdal_candidates = [
        os.path.join(site_packages, "rasterio", "gdal_data"),
        os.path.join(site_packages, "pyogrio", "gdal_data"),
    ]

    for candidate in gdal_candidates:
        if os.path.isdir(candidate):
            os.environ["GDAL_DATA"] = candidate
            _log(f"Set GDAL_DATA={candidate}", Qgis.Info)
            break


# ---------------------------------------------------------------------------
# System Python resolution
# ---------------------------------------------------------------------------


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


def _get_qgis_python() -> Optional[str]:
    """Get the path to QGIS's bundled Python on Windows.

    Returns:
        Path to the Python executable, or None if not found.
    """
    if sys.platform != "win32":
        return None

    python_path = os.path.join(sys.prefix, "python.exe")
    if not os.path.exists(python_path):
        python_path = os.path.join(sys.prefix, "python3.exe")

    if not os.path.exists(python_path):
        _log("QGIS bundled Python not found at sys.prefix", Qgis.Warning)
        return None

    try:
        env = os.environ.copy()
        env["PYTHONIOENCODING"] = "utf-8"
        subprocess_kwargs = _get_subprocess_kwargs()

        result = subprocess.run(
            [python_path, "-c", "import sys; print(sys.version)"],
            capture_output=True,
            text=True,
            timeout=15,
            env=env,
            **subprocess_kwargs,
        )
        if result.returncode == 0:
            _log(f"QGIS Python verified: {result.stdout.strip()}", Qgis.Info)
            return python_path
        else:
            _log(
                f"QGIS Python failed verification: {result.stderr}",
                Qgis.Warning,
            )
            return None
    except Exception as e:
        _log(f"QGIS Python verification error: {e}", Qgis.Warning)
        return None


def _get_linux_system_python() -> Optional[str]:
    """Get a suitable system Python on Linux for creating venvs.

    Searches for python3 on PATH, verifies that its major/minor version
    matches the QGIS Python and that the venv module is available.

    Returns:
        Path to a suitable Python executable, or None if not found.
    """
    if sys.platform == "win32" or sys.platform == "darwin":
        return None

    candidates = []

    for name in ("python3", "python"):
        path = shutil.which(name)
        if path and path not in candidates:
            candidates.append(path)

    if sys.executable and os.path.isfile(sys.executable):
        real_path = os.path.realpath(sys.executable)
        if _is_python_executable_name(real_path) and real_path not in candidates:
            candidates.append(real_path)

    for candidate in candidates:
        try:
            env = _get_clean_env_for_venv()
            env["PYTHONIOENCODING"] = "utf-8"
            subprocess_kwargs = _get_subprocess_kwargs()

            result = subprocess.run(
                [
                    candidate,
                    "-c",
                    (
                        "import sys, venv; "
                        "print(sys.version_info.major, "
                        "sys.version_info.minor, "
                        "sys.version_info.micro)"
                    ),
                ],
                capture_output=True,
                text=True,
                timeout=15,
                env=env,
                **subprocess_kwargs,
            )
            if result.returncode != 0:
                stderr = result.stderr.strip()
                if "No module named" in stderr and "venv" in stderr:
                    _log(
                        "System Python {} lacks the venv module. "
                        "Install it with: sudo apt install python3-venv".format(
                            candidate
                        ),
                        Qgis.Warning,
                    )
                else:
                    _log(
                        "System Python {} failed verification: {}".format(
                            candidate, stderr
                        ),
                        Qgis.Warning,
                    )
                continue

            parts = result.stdout.strip().split()
            if len(parts) == 3:
                major, minor, micro = int(parts[0]), int(parts[1]), int(parts[2])
                expected = (sys.version_info.major, sys.version_info.minor)
                if (major, minor) == expected:
                    _log(
                        "System Python verified: {} ({}.{}.{})".format(
                            candidate, major, minor, micro
                        ),
                        Qgis.Info,
                    )
                    return candidate
                else:
                    # A venv on another minor version is rejected by
                    # venv_python_version_matches() and would be rebuilt on
                    # every install, so only a matching Python qualifies.
                    _log(
                        "System Python {} version {}.{}.{} does not match "
                        "QGIS Python {}.{}".format(
                            candidate, major, minor, micro, expected[0], expected[1]
                        ),
                        Qgis.Warning,
                    )
            else:
                _log(
                    "Unexpected version output from {}: {}".format(
                        candidate, result.stdout.strip()
                    ),
                    Qgis.Warning,
                )
        except Exception as e:
            _log(
                "Error checking system Python {}: {}".format(candidate, e),
                Qgis.Warning,
            )
            continue

    _log("No suitable system Python found on Linux", Qgis.Warning)
    return None


def _get_system_python() -> str:
    """Get the path to the Python executable for creating venvs.

    Uses standalone Python downloaded by python_manager, with fallback
    to QGIS's bundled Python on Windows or system Python on Linux.

    Returns:
        Path to the Python executable.

    Raises:
        RuntimeError: If no suitable Python is found.
    """
    from .python_manager import get_standalone_python_path, standalone_python_exists

    if standalone_python_exists():
        python_path = get_standalone_python_path()
        _log(f"Using standalone Python: {python_path}", Qgis.Info)
        return python_path

    if sys.platform == "win32":
        qgis_python = _get_qgis_python()
        if qgis_python:
            _log(
                "Standalone Python unavailable, using QGIS Python as fallback",
                Qgis.Warning,
            )
            return qgis_python
    elif _is_macos_qgis_app_bundle_python(sys.executable):
        raise RuntimeError(
            "QGIS app-bundle Python is not safe for creating virtual "
            "environments; use uv-managed Python instead."
        )
    elif sys.platform.startswith("linux"):
        linux_python = _get_linux_system_python()
        if linux_python:
            _log(
                "Standalone Python unavailable, using system Python as fallback",
                Qgis.Warning,
            )
            return linux_python

    if sys.platform.startswith("linux"):
        raise RuntimeError(
            "Python standalone not installed and no system Python {}.{} found. "
            "Please ensure python3 and python3-venv are installed "
            "(e.g., sudo apt install python3-venv) and click "
            "'Install Dependencies'.".format(
                sys.version_info.major, sys.version_info.minor
            )
        )
    raise RuntimeError(
        "Python standalone not installed. "
        "Please click 'Install Dependencies' to download Python automatically."
    )


# ---------------------------------------------------------------------------
# Venv creation
# ---------------------------------------------------------------------------


def _cleanup_partial_venv(venv_dir: str):
    """Remove a partially-created venv directory.

    Args:
        venv_dir: Path to the venv directory to clean up.
    """
    if os.path.exists(venv_dir):
        try:
            shutil.rmtree(venv_dir, ignore_errors=True)
            _log(f"Cleaned up partial venv: {venv_dir}", Qgis.Info)
        except Exception:
            _log(f"Could not clean up partial venv: {venv_dir}", Qgis.Warning)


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


def _venv_can_import_ssl(venv_dir: str, env: dict, subprocess_kwargs: dict) -> bool:
    """Check whether the venv interpreter can import ``ssl``.

    Args:
        venv_dir: The venv to probe.
        env: Subprocess environment.
        subprocess_kwargs: Extra subprocess keyword arguments.

    Returns:
        True if ``import ssl`` succeeds in the venv.
    """
    try:
        result = subprocess.run(
            [get_venv_python_path(venv_dir), "-c", "import ssl"],
            capture_output=True,
            text=True,
            timeout=60,
            env=env,
            **subprocess_kwargs,
        )
    except (OSError, subprocess.SubprocessError):
        return False
    return result.returncode == 0


def _ensure_venv_ssl(
    venv_dir: str, env: dict, subprocess_kwargs: dict
) -> Tuple[bool, str]:
    """Make ``ssl`` importable in a venv built on QGIS's Python (Windows).

    Python 3.8+ no longer searches ``PATH`` for an extension module's DLLs,
    so ``_ssl.pyd`` from QGIS's Python fails to find ``libssl`` in the QGIS
    ``bin`` folder once it runs outside QGIS, and pip then refuses every
    HTTPS index (issue #911). A ``.pth`` file that registers those
    directories with ``os.add_dll_directory`` fixes the lookup.

    Args:
        venv_dir: The venv to repair.
        env: Subprocess environment.
        subprocess_kwargs: Extra subprocess keyword arguments.

    Returns:
        Tuple of (success, message).
    """
    if _venv_can_import_ssl(venv_dir, env, subprocess_kwargs):
        return True, "ssl available"

    dll_dirs = _qgis_dll_directories()
    if dll_dirs:
        pth_path = os.path.join(get_venv_site_packages(venv_dir), "geoai_qgis_dlls.pth")
        line = (
            "import os; [os.add_dll_directory(p) for p in {!r} "
            "if hasattr(os, 'add_dll_directory') and os.path.isdir(p)]\n"
        ).format(dll_dirs)
        try:
            os.makedirs(os.path.dirname(pth_path), exist_ok=True)
            with open(pth_path, "w", encoding="utf-8") as f:
                f.write(line)
            _log(
                "Registered QGIS DLL directories for venv ssl: {}".format(dll_dirs),
                Qgis.Info,
            )
        except OSError as e:
            _log("Could not write {}: {}".format(pth_path, e), Qgis.Warning)

        if _venv_can_import_ssl(venv_dir, env, subprocess_kwargs):
            return True, "ssl available"

    return False, (
        "The virtual environment was created from QGIS's Python because the "
        "standalone Python download failed, but that Python cannot load its "
        "SSL module outside QGIS, so packages cannot be downloaded. Check "
        "that github.com is reachable (or configure the proxy in QGIS "
        "Settings > Options > Network) and click Install Dependencies again."
    )


def create_venv(
    venv_dir: str = None,
    progress_callback: Optional[Callable[[int, str], None]] = None,
) -> Tuple[bool, str]:
    """Create a virtual environment.

    Args:
        venv_dir: Optional directory for the venv. Uses VENV_DIR if None.
        progress_callback: Optional function called with (percent, message).

    Returns:
        Tuple of (success, message).
    """
    if venv_dir is None:
        venv_dir = VENV_DIR

    _log(f"Creating virtual environment at: {venv_dir}", Qgis.Info)

    if progress_callback:
        progress_callback(10, "Creating virtual environment...")

    system_python = None
    python_lookup_error = ""
    try:
        system_python = _get_system_python()
    except RuntimeError as exc:
        python_lookup_error = str(exc)
    if python_lookup_error and system_python is None:
        _log(
            "Python lookup failed; falling back to uv-managed Python if "
            f"available: {python_lookup_error}",
            Qgis.Warning,
        )
    if system_python:
        _log(f"Using Python: {system_python}", Qgis.Info)

    from .uv_manager import get_uv_path, uv_exists

    use_uv = uv_exists()

    if use_uv:
        uv_path = get_uv_path()
        uv_python = (
            system_python or f"{sys.version_info.major}.{sys.version_info.minor}"
        )
        cmd = [uv_path, "venv"]
        if system_python is None:
            cmd.append("--managed-python")
        cmd += ["--python", uv_python, venv_dir]
        _log(f"Creating venv with uv: {uv_path}", Qgis.Info)
    else:
        if system_python is None:
            return False, python_lookup_error
        cmd = [system_python, "-m", "venv", venv_dir]
        _log("Creating venv with python -m venv", Qgis.Info)

    try:
        env = _get_clean_env_for_venv()
        subprocess_kwargs = _get_subprocess_kwargs()

        result = None
        if use_uv and system_python and _is_qgis_fallback_python(system_python):
            # QGIS's own Python makes a poor venv base on Windows: its
            # OpenSSL DLLs sit outside the interpreter directory, so the
            # venv cannot import ssl (issue #911). Let uv fetch a managed
            # CPython first and only use QGIS's Python if that fails.
            managed_cmd = [
                uv_path,
                "venv",
                "--managed-python",
                "--python",
                "{}.{}".format(sys.version_info.major, sys.version_info.minor),
                venv_dir,
            ]
            _log("Trying a uv-managed Python before QGIS's Python", Qgis.Info)
            try:
                result = subprocess.run(
                    managed_cmd,
                    capture_output=True,
                    text=True,
                    timeout=600,
                    env=env,
                    **subprocess_kwargs,
                )
            except subprocess.TimeoutExpired:
                result = subprocess.CompletedProcess(
                    managed_cmd, 1, stdout="", stderr="timed out after 600s"
                )
            if result.returncode == 0:
                system_python = None
            else:
                _log(
                    "uv-managed Python unavailable ({}), using QGIS Python".format(
                        _truncate_error(result.stderr or result.stdout or "", 300)
                    ),
                    Qgis.Warning,
                )
                _cleanup_partial_venv(venv_dir)
                result = None

        if result is None:
            result = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=120,
                env=env,
                **subprocess_kwargs,
            )

        if result.returncode != 0 and use_uv and system_python:
            # uv venv failed; fall back to stdlib venv
            _log(
                "uv venv failed ({}), falling back to python -m venv".format(
                    result.stderr.strip() if result.stderr else result.returncode
                ),
                Qgis.Warning,
            )
            from .uv_manager import remove_uv

            remove_uv()
            use_uv = False
            _cleanup_partial_venv(venv_dir)
            cmd = [system_python, "-m", "venv", venv_dir]
            result = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=120,
                env=env,
                **subprocess_kwargs,
            )

        if result.returncode == 0:
            _log("Virtual environment created successfully", Qgis.Success)

            # When using uv, pip is not needed in the venv (uv handles
            # installs directly).  Only bootstrap pip for stdlib venvs.
            if not use_uv:
                pip_path = get_venv_pip_path(venv_dir)
                if not os.path.exists(pip_path):
                    _log(
                        "pip not found in venv, bootstrapping with ensurepip...",
                        Qgis.Info,
                    )
                    python_in_venv = get_venv_python_path(venv_dir)
                    ensurepip_cmd = [
                        python_in_venv,
                        "-m",
                        "ensurepip",
                        "--upgrade",
                    ]
                    try:
                        ensurepip_result = subprocess.run(
                            ensurepip_cmd,
                            capture_output=True,
                            text=True,
                            timeout=120,
                            env=env,
                            **subprocess_kwargs,
                        )
                        if ensurepip_result.returncode == 0:
                            _log("pip bootstrapped via ensurepip", Qgis.Success)
                        else:
                            err = ensurepip_result.stderr or ensurepip_result.stdout
                            _log(f"ensurepip failed: {err[:200]}", Qgis.Warning)
                            _cleanup_partial_venv(venv_dir)
                            return (
                                False,
                                f"Failed to bootstrap pip: {err[:200]}",
                            )
                    except Exception as e:
                        _log(f"ensurepip exception: {e}", Qgis.Warning)
                        _cleanup_partial_venv(venv_dir)
                        return (
                            False,
                            f"Failed to bootstrap pip: {str(e)[:200]}",
                        )

            if system_python and _is_qgis_fallback_python(system_python):
                ssl_ok, ssl_msg = _ensure_venv_ssl(venv_dir, env, subprocess_kwargs)
                if not ssl_ok:
                    _cleanup_partial_venv(venv_dir)
                    return False, ssl_msg

            if progress_callback:
                progress_callback(15, "Virtual environment created")
            return True, "Virtual environment created"
        else:
            error_msg = (
                result.stderr or result.stdout or f"Return code {result.returncode}"
            )
            _log(f"Failed to create venv: {error_msg}", Qgis.Critical)
            _cleanup_partial_venv(venv_dir)
            return False, f"Failed to create venv: {_truncate_error(error_msg)}"

    except subprocess.TimeoutExpired:
        _log("Virtual environment creation timed out", Qgis.Critical)
        _cleanup_partial_venv(venv_dir)
        return False, "Virtual environment creation timed out"
    except FileNotFoundError:
        missing_executable = cmd[0] if cmd else system_python
        _log(f"Venv creation executable not found: {missing_executable}", Qgis.Critical)
        return False, f"Executable not found: {missing_executable}"
    except Exception as e:
        _log(f"Exception during venv creation: {str(e)}", Qgis.Critical)
        _cleanup_partial_venv(venv_dir)
        return False, f"Error: {str(e)[:200]}"


# ---------------------------------------------------------------------------
# Pip install with progress
# ---------------------------------------------------------------------------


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


def _run_pip_install(
    cmd: List[str],
    timeout: int,
    env: dict,
    subprocess_kwargs: dict,
    label: str,
    progress_start: int,
    progress_end: int,
    progress_callback: Optional[Callable[[int, str], None]] = None,
    cancel_check: Optional[Callable[[], bool]] = None,
) -> _PipResult:
    """Run a pip/uv install command with real-time progress updates.

    Args:
        cmd: The install command to run.
        timeout: Maximum time in seconds.
        env: Environment variables dict.
        subprocess_kwargs: Platform-specific kwargs for subprocess.
        label: Human-readable label for progress messages
            (e.g. "GPU PyTorch (~2.5 GB)" or "remaining dependencies").
        progress_start: Start percentage for this install's progress range.
        progress_end: End percentage for this install's progress range.
        progress_callback: Optional progress callback.
        cancel_check: Optional cancellation check callback.

    Returns:
        _PipResult with returncode, stdout, and stderr.
    """
    poll_interval = 2

    stdout_fd, stdout_path = tempfile.mkstemp(suffix="_stdout.txt", prefix="pip_")
    stderr_fd, stderr_path = tempfile.mkstemp(suffix="_stderr.txt", prefix="pip_")

    try:
        stdout_file = os.fdopen(stdout_fd, "w", encoding="utf-8")
        stderr_file = os.fdopen(stderr_fd, "w", encoding="utf-8")
    except Exception:
        try:
            os.close(stdout_fd)
        except Exception:
            pass
        try:
            os.close(stderr_fd)
        except Exception:
            pass
        raise

    process = None
    try:
        process = subprocess.Popen(
            cmd,
            stdout=stdout_file,
            stderr=stderr_file,
            text=True,
            env=env,
            **subprocess_kwargs,
        )

        start_time = time.monotonic()
        last_download_status = ""

        while True:
            try:
                process.wait(timeout=poll_interval)
                break
            except subprocess.TimeoutExpired:
                pass

            elapsed = int(time.monotonic() - start_time)

            if cancel_check and cancel_check():
                process.terminate()
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait(timeout=5)
                return _PipResult(-1, "", "Installation cancelled")

            if elapsed >= timeout:
                process.terminate()
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait(timeout=5)
                raise subprocess.TimeoutExpired(cmd, timeout)

            # Read last lines to find download progress
            try:
                with open(stdout_path, "r", encoding="utf-8", errors="replace") as f:
                    f.seek(0, 2)
                    file_size = f.tell()
                    read_from = max(0, file_size - 4096)
                    f.seek(read_from)
                    tail = f.read()
                    lines = tail.strip().split("\n")
                    for line in reversed(lines):
                        parsed = _parse_pip_download_line(line)
                        if parsed:
                            last_download_status = parsed
                            break
            except Exception:
                pass

            if elapsed >= 60:
                elapsed_str = "{}m {}s".format(elapsed // 60, elapsed % 60)
            else:
                elapsed_str = "{}s".format(elapsed)

            if last_download_status:
                msg = "{}... {}".format(last_download_status, elapsed_str)
            else:
                msg = "Installing {}... {}".format(label, elapsed_str)

            progress_range = progress_end - progress_start
            if timeout > 0:
                fraction = min(elapsed / timeout, 0.9)
            else:
                fraction = 0
            interpolated = progress_start + int(progress_range * fraction)
            interpolated = min(interpolated, progress_end - 1)

            if progress_callback:
                progress_callback(interpolated, msg)

        stdout_file.close()
        stderr_file.close()
        stdout_file = None
        stderr_file = None

        try:
            with open(stdout_path, "r", encoding="utf-8", errors="replace") as f:
                full_stdout = f.read()
        except Exception:
            full_stdout = ""

        try:
            with open(stderr_path, "r", encoding="utf-8", errors="replace") as f:
                full_stderr = f.read()
        except Exception:
            full_stderr = ""

        return _PipResult(process.returncode, full_stdout, full_stderr)

    except subprocess.TimeoutExpired:
        raise
    except Exception:
        if process and process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=5)
            except Exception:
                process.kill()
        raise
    finally:
        if stdout_file is not None:
            try:
                stdout_file.close()
            except Exception:
                pass
        if stderr_file is not None:
            try:
                stderr_file.close()
            except Exception:
                pass
        try:
            os.unlink(stdout_path)
        except Exception:
            pass
        try:
            os.unlink(stderr_path)
        except Exception:
            pass


_ALLOW_INSECURE_TLS_ENV = "GEOAI_ALLOW_INSECURE_TLS"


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


def _retry_uv_install_with_insecure_hosts(
    result: _PipResult,
    cmd: List[str],
    timeout: int,
    env: dict,
    subprocess_kwargs: dict,
    label: str,
    progress_start: int,
    progress_end: int,
    progress_callback: Optional[Callable[[int, str], None]] = None,
    cancel_check: Optional[Callable[[], bool]] = None,
    allow_insecure_tls: Optional[bool] = None,
) -> _PipResult:
    """Retry a failed uv install with explicit insecure package hosts.

    Requires explicit opt-in via ``allow_insecure_tls=True`` or setting
    ``GEOAI_ALLOW_INSECURE_TLS=1`` in the environment.

    Args:
        result: The failed install result to inspect.
        cmd: The original uv install command.
        timeout: Maximum time in seconds.
        env: Environment variables dict.
        subprocess_kwargs: Platform-specific kwargs for subprocess.
        label: Human-readable label for progress messages.
        progress_start: Start percentage for this install's progress range.
        progress_end: End percentage for this install's progress range.
        progress_callback: Optional progress callback.
        cancel_check: Optional cancellation check callback.
        allow_insecure_tls: Explicit opt-in override for insecure TLS retry.

    Returns:
        Original result if no SSL retry is needed or opt-in is not enabled,
        otherwise the retry result.
    """
    if result.returncode == 0:
        return result

    error_output = result.stderr or result.stdout or ""
    if not _is_ssl_error(error_output):
        return result

    if not _is_insecure_tls_allowed(allow_insecure_tls, env):
        _log(
            "uv TLS verification failed; insecure host retry is disabled by "
            f"default. Set {_ALLOW_INSECURE_TLS_ENV}=1 to explicitly opt in "
            "to retrying with --allow-insecure-host exceptions.",
            Qgis.Warning,
        )
        return result

    _log(
        "WARNING: uv TLS verification failed; retrying with insecure host "
        "exceptions for known package indexes.",
        Qgis.Warning,
    )
    if progress_callback:
        progress_callback(
            progress_start,
            "SSL certificate error, retrying with trusted package hosts...",
        )
    if cancel_check and cancel_check():
        return _PipResult(-1, "", "Installation cancelled")

    retry_env = dict(env)
    _append_space_separated_env(retry_env, "UV_INSECURE_HOST", _INSECURE_PACKAGE_HOSTS)
    return _run_pip_install(
        cmd=cmd + _get_uv_insecure_host_flags(),
        timeout=timeout,
        env=retry_env,
        subprocess_kwargs=subprocess_kwargs,
        label="{} (SSL retry)".format(label),
        progress_start=progress_start,
        progress_end=progress_end,
        progress_callback=progress_callback,
        cancel_check=cancel_check,
    )


def _retry_pip_install_with_insecure_hosts(
    result: _PipResult,
    cmd: List[str],
    timeout: int,
    env: dict,
    subprocess_kwargs: dict,
    label: str,
    progress_start: int,
    progress_end: int,
    progress_callback: Optional[Callable[[int, str], None]] = None,
    cancel_check: Optional[Callable[[], bool]] = None,
    allow_insecure_tls: Optional[bool] = None,
) -> _PipResult:
    """Retry a failed pip install with explicit trusted package hosts.

    Requires explicit opt-in via ``allow_insecure_tls=True`` or setting
    ``GEOAI_ALLOW_INSECURE_TLS=1`` in the environment.

    Args:
        result: The failed install result to inspect.
        cmd: The original pip install command.
        timeout: Maximum time in seconds.
        env: Environment variables dict.
        subprocess_kwargs: Platform-specific kwargs for subprocess.
        label: Human-readable label for progress messages.
        progress_start: Start percentage for this install's progress range.
        progress_end: End percentage for this install's progress range.
        progress_callback: Optional progress callback.
        cancel_check: Optional cancellation check callback.
        allow_insecure_tls: Explicit opt-in override for insecure TLS retry.

    Returns:
        Original result if no SSL retry is needed or opt-in is not enabled,
        otherwise the retry result.
    """
    if result.returncode == 0:
        return result

    error_output = result.stderr or result.stdout or ""
    if not _is_ssl_error(error_output):
        return result

    if not _is_insecure_tls_allowed(allow_insecure_tls, env):
        _log(
            "pip TLS verification failed; insecure host retry is disabled by "
            f"default. Set {_ALLOW_INSECURE_TLS_ENV}=1 to explicitly opt in "
            "to retrying with --trusted-host exceptions.",
            Qgis.Warning,
        )
        return result

    _log(
        "WARNING: pip TLS verification failed; retrying with --trusted-host "
        "exceptions for known package indexes.",
        Qgis.Warning,
    )
    if progress_callback:
        progress_callback(
            progress_start,
            "SSL certificate error, retrying with trusted package hosts...",
        )
    if cancel_check and cancel_check():
        return _PipResult(-1, "", "Installation cancelled")

    retry_env = dict(env)
    _append_space_separated_env(retry_env, "PIP_TRUSTED_HOST", _INSECURE_PACKAGE_HOSTS)
    return _run_pip_install(
        cmd=cmd + _get_pip_ssl_flags(),
        timeout=timeout,
        env=retry_env,
        subprocess_kwargs=subprocess_kwargs,
        label="{} (SSL retry)".format(label),
        progress_start=progress_start,
        progress_end=progress_end,
        progress_callback=progress_callback,
        cancel_check=cancel_check,
    )


# ---------------------------------------------------------------------------
# Dependency installation
# ---------------------------------------------------------------------------


def _is_cpu_torch_installed(
    python_path: str, env: dict, subprocess_kwargs: dict
) -> bool:
    """Check if installed torch has no CUDA support (CPU-only build).

    Args:
        python_path: Path to the venv Python.
        env: Environment dict for subprocess.
        subprocess_kwargs: Platform-specific subprocess kwargs.

    Returns:
        True if CPU-only torch is installed.
    """
    try:
        result = subprocess.run(
            [python_path, "-c", "import torch; print(torch.version.cuda)"],
            capture_output=True,
            text=True,
            timeout=30,
            env=env,
            **subprocess_kwargs,
        )
        if result.returncode == 0:
            return result.stdout.strip() == "None"
    except Exception:
        pass
    return False


def _reinstall_cpu_torch(
    venv_dir: str,
    progress_callback: Optional[Callable[[int, str], None]] = None,
):
    """Reinstall CPU-only torch/torchvision after CUDA failure.

    Args:
        venv_dir: Path to the virtual environment.
        progress_callback: Optional progress callback.
    """
    from .uv_manager import get_uv_path, uv_exists

    python_path = get_venv_python_path(venv_dir)
    env = _get_clean_env_for_venv()
    subprocess_kwargs = _get_subprocess_kwargs()
    _use_uv = uv_exists()
    _uv_path = get_uv_path() if _use_uv else None

    _log("Reinstalling CPU-only torch/torchvision...", Qgis.Warning)
    if progress_callback:
        progress_callback(96, "CUDA failed, reinstalling CPU torch...")

    try:
        if _use_uv:
            uninstall_cmd = [
                _uv_path,
                "pip",
                "uninstall",
                "--python",
                python_path,
                "torch",
                "torchvision",
            ]
        else:
            uninstall_cmd = [
                python_path,
                "-m",
                "pip",
                "uninstall",
                "-y",
                "torch",
                "torchvision",
            ]
        subprocess.run(
            uninstall_cmd,
            capture_output=True,
            text=True,
            timeout=120,
            env=env,
            **subprocess_kwargs,
        )
    except Exception as e:
        _log(f"torch uninstall error (continuing): {e}", Qgis.Warning)

    for pkg in ("torch>=2.0.0", "torchvision>=0.15.0"):
        try:
            if _use_uv:
                cmd = (
                    [
                        _uv_path,
                        "pip",
                        "install",
                        "--python",
                        python_path,
                        "--upgrade",
                    ]
                    + _get_uv_ssl_flags()
                    + [pkg]
                )
            else:
                cmd = [
                    python_path,
                    "-m",
                    "pip",
                    "install",
                    "--no-warn-script-location",
                    "--disable-pip-version-check",
                    "--prefer-binary",
                    pkg,
                ]
            result = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=600,
                env=env,
                **subprocess_kwargs,
            )
            if result.returncode == 0:
                _log(f"Installed {pkg} (CPU)", Qgis.Success)
            else:
                err = result.stderr or result.stdout or ""
                if _is_ssl_error(err):
                    retry_env = dict(env)
                    if _use_uv:
                        _log(
                            "WARNING: CPU torch reinstall hit a uv TLS error; "
                            "retrying with insecure host exceptions.",
                            Qgis.Warning,
                        )
                        _append_space_separated_env(
                            retry_env, "UV_INSECURE_HOST", _INSECURE_PACKAGE_HOSTS
                        )
                        retry_cmd = cmd + _get_uv_insecure_host_flags()
                    else:
                        _log(
                            "WARNING: CPU torch reinstall hit a pip TLS error; "
                            "retrying with --trusted-host exceptions.",
                            Qgis.Warning,
                        )
                        _append_space_separated_env(
                            retry_env, "PIP_TRUSTED_HOST", _INSECURE_PACKAGE_HOSTS
                        )
                        retry_cmd = cmd + _get_pip_ssl_flags()
                    retry_result = subprocess.run(
                        retry_cmd,
                        capture_output=True,
                        text=True,
                        timeout=600,
                        env=retry_env,
                        **subprocess_kwargs,
                    )
                    if retry_result.returncode == 0:
                        _log(f"Installed {pkg} (CPU)", Qgis.Success)
                        continue
                    err = retry_result.stderr or retry_result.stdout or err
                _log(f"Failed to install {pkg} (CPU): {err[:200]}", Qgis.Warning)
        except Exception as e:
            _log(f"Exception installing {pkg} (CPU): {e}", Qgis.Warning)

    if progress_callback:
        progress_callback(98, "CPU torch installed, re-verifying...")


def _get_installed_distribution_version(
    python_path: str,
    dist_name: str,
    env: dict,
    subprocess_kwargs: dict,
) -> Optional[str]:
    """Read an installed distribution version from the managed venv.

    Args:
        python_path: Path to the venv Python.
        dist_name: Distribution name to query.
        env: Environment dict for subprocess.
        subprocess_kwargs: Platform-specific subprocess kwargs.

    Returns:
        Installed version string, or None if it cannot be read.
    """
    script = (
        "import importlib.metadata as metadata; "
        "print(metadata.version({!r}))".format(dist_name)
    )
    try:
        result = subprocess.run(
            [python_path, "-c", script],
            capture_output=True,
            text=True,
            timeout=30,
            env=env,
            **subprocess_kwargs,
        )
    except Exception as exc:
        _log(
            "Could not read installed {} version: {}".format(dist_name, exc),
            Qgis.Warning,
        )
        return None

    if result.returncode != 0:
        output = (result.stderr or result.stdout or "").strip()
        _log(
            "Could not read installed {} version: {}".format(
                dist_name, output[:200] or result.returncode
            ),
            Qgis.Warning,
        )
        return None

    version = result.stdout.strip()
    return version or None


def _get_installed_torch_constraints(
    python_path: str,
    env: dict,
    subprocess_kwargs: dict,
) -> List[str]:
    """Build constraints that preserve installed PyTorch wheel variants.

    Args:
        python_path: Path to the venv Python.
        env: Environment dict for subprocess.
        subprocess_kwargs: Platform-specific subprocess kwargs.

    Returns:
        Constraint lines for installed torch distributions.
    """
    constraints = []
    for dist_name in _TORCH_DISTRIBUTIONS:
        version = _get_installed_distribution_version(
            python_path,
            dist_name,
            env,
            subprocess_kwargs,
        )
        if version:
            constraints.append("{}=={}".format(dist_name, version))
    return constraints


def _build_constraint_args(
    constraints_file: str,
    subprocess_kwargs: dict,
    use_uv: bool,
) -> List[str]:
    """Build the ``--constraint`` flag for an installer command.

    uv splits the value of ``--constraint`` on whitespace so that
    ``UV_CONSTRAINT`` can name several files, which shreds an absolute path
    under a home directory containing a space (``C:\\Users\\Louis Roy\\...``)
    into separate, bogus file names. See issue #853.

    The constraints file is written into ``CACHE_DIR`` and installs run with
    ``cwd=CACHE_DIR``, so the bare file name resolves and can never contain a
    space. pip does not split, so it keeps the unambiguous absolute path.

    Args:
        constraints_file: Absolute path to the constraints file.
        subprocess_kwargs: Kwargs the installer runs with; supplies ``cwd``.
        use_uv: True when the command is a uv invocation.

    Returns:
        Constraint flag and value, or an empty list if no safe value exists.
    """
    if not use_uv:
        return ["--constraint", constraints_file]

    cwd = (subprocess_kwargs or {}).get("cwd")
    if cwd:
        try:
            relative = os.path.relpath(constraints_file, cwd)
        except ValueError:  # Different drive on Windows.
            relative = None
        if relative and not any(c.isspace() for c in relative):
            return ["--constraint", relative]

    if not any(c.isspace() for c in constraints_file):
        return ["--constraint", constraints_file]

    # Constraints only pin already-installed torch builds, so dropping them is
    # a resolution risk, not a failure; passing a value uv would mis-split is.
    _log(
        "Skipping torch constraints: no whitespace-free path for {}".format(
            constraints_file
        ),
        Qgis.Warning,
    )
    return []


def _write_constraints_file(constraints: List[str]) -> Optional[str]:
    """Write temporary pip constraints for dependency installation.

    Args:
        constraints: Requirement constraint lines.

    Returns:
        Path to the temporary constraints file, or None when no constraints
        were written.
    """
    if not constraints:
        return None

    try:
        os.makedirs(CACHE_DIR, exist_ok=True)
        fd, path = tempfile.mkstemp(
            prefix="geoai_torch_constraints_",
            suffix=".txt",
            dir=CACHE_DIR,
            text=True,
        )
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write("\n".join(constraints) + "\n")
        return path
    except Exception as exc:
        _log(f"Failed to write torch constraints file: {exc}", Qgis.Warning)
        return None


def _remove_temp_file(path: Optional[str]) -> None:
    """Remove a temporary file if it exists.

    Args:
        path: File path to remove.
    """
    if not path:
        return
    try:
        os.remove(path)
    except OSError:
        pass


def _verify_cuda_in_venv(venv_dir: str) -> bool:
    """Run a CUDA smoke test inside the venv.

    Args:
        venv_dir: Path to the virtual environment.

    Returns:
        True if CUDA is functional.
    """
    python_path = get_venv_python_path(venv_dir)
    env = _get_clean_env_for_venv()
    subprocess_kwargs = _get_subprocess_kwargs()

    cuda_test_code = (
        _get_windows_dll_setup_code() + "\n"
        "import torch; "
        "print('torch=' + torch.__version__); "
        "print('cuda_built=' + str(torch.version.cuda)); "
        "assert torch.cuda.is_available(), 'CUDA not available'; "
        "print('device=' + torch.cuda.get_device_name(0)); "
        "t = torch.zeros(1, device='cuda'); "
        "torch.cuda.synchronize(); "
        "print('CUDA OK')"
    )

    try:
        # Retry once because CUDA initialization can be transiently slow/flaky
        # immediately after installation on some Windows systems.
        for attempt in (1, 2):
            result = subprocess.run(
                [python_path, "-c", cuda_test_code],
                capture_output=True,
                text=True,
                timeout=180 if attempt == 2 else 120,
                env=env,
                **subprocess_kwargs,
            )
            if result.returncode == 0 and "CUDA OK" in result.stdout:
                _log(
                    "CUDA verification passed: {}".format(result.stdout.strip()[:400]),
                    Qgis.Success,
                )
                return True

            out = result.stdout or ""
            err = result.stderr or ""
            _log(
                "CUDA verification attempt {} failed (rc={}).\nstdout: {}\nstderr: {}".format(
                    attempt, result.returncode, out[:400], err[:400]
                ),
                Qgis.Warning,
            )
            if attempt == 1:
                time.sleep(2)
        return False
    except Exception as e:
        _log(f"CUDA verification exception: {e}", Qgis.Warning)
        return False


def _is_torch_related_verify_failure(message: str) -> bool:
    """Return True if a venv verification failure is likely caused by torch/CUDA.

    This is used to decide whether it is appropriate to auto-fallback from CUDA
    torch to CPU torch. Non-torch package verification failures (e.g. ``sam3``)
    should NOT trigger a torch reinstall.
    """
    msg = (message or "").lower()
    if not msg:
        return False

    # Do not treat optional package import failures as torch/CUDA verification
    # failures, even if their traceback mentions torch imports internally.
    if "package sam3 is broken" in msg:
        return False

    torch_markers = (
        "package torch is broken",
        "package torchvision is broken",
        "package geoai-py is broken",
        "verification error: torch",
        "verification error: torchvision",
        "torch not compiled with cuda",
        "cuda not available",
        "shm.dll",
        "torch dll",
    )
    return any(marker in msg for marker in torch_markers)


def _is_optional_verify_package(
    package_name: str, platform_name: Optional[str] = None
) -> bool:
    """Return True if verification failure for this package can be non-fatal.

    Some packages are installed as optional feature backends and may fail to
    import on specific platforms due to upstream native dependency issues
    without breaking the core plugin functionality.

    Args:
        package_name: Distribution name to check.
        platform_name: Target platform name. Defaults to the current platform.

    Returns:
        True if verification failure for the package should be non-fatal.
    """
    target_platform = platform_name or sys.platform
    if target_platform == "win32" and package_name == "triton-windows":
        return True
    if target_platform == "darwin" and package_name == "sam3":
        return True
    return False


def _is_optional_install_package(
    package_name: str, platform_name: Optional[str] = None
) -> bool:
    """Return True if install failure for this package can be non-fatal.

    Args:
        package_name: Distribution name to check.
        platform_name: Target platform name. Defaults to the current platform.

    Returns:
        True if installation failure for the package should be non-fatal.
    """
    target_platform = platform_name or sys.platform
    if target_platform == "win32" and package_name == "triton-windows":
        return True
    if target_platform == "darwin" and package_name == "sam3":
        return True
    return False


def install_dependencies(
    venv_dir: str = None,
    progress_callback: Optional[Callable[[int, str], None]] = None,
    cancel_check: Optional[Callable[[], bool]] = None,
    cuda_enabled: bool = False,
) -> Tuple[bool, str]:
    """Install all required packages into the virtual environment.

    Args:
        venv_dir: Optional venv directory path. Uses VENV_DIR if None.
        progress_callback: Optional function called with (percent, message).
        cancel_check: Optional function returning True to cancel.
        cuda_enabled: Whether to install CUDA-enabled PyTorch.

    Returns:
        Tuple of (success, message).
    """
    if venv_dir is None:
        venv_dir = VENV_DIR

    if not venv_exists(venv_dir):
        return False, "Virtual environment does not exist"

    from .uv_manager import get_uv_path, uv_exists

    use_uv = uv_exists()
    uv_path = get_uv_path() if use_uv else None
    if use_uv:
        _log(f"Installing dependencies using uv: {uv_path}", Qgis.Info)
    else:
        pip_path = get_venv_pip_path(venv_dir)
        _log(f"Installing dependencies using pip: {pip_path}", Qgis.Info)
    if cuda_enabled:
        _log("CUDA mode enabled - will install GPU-accelerated PyTorch", Qgis.Info)

    _cuda_fell_back = False
    _driver_too_old = False

    required_packages = _get_required_packages()
    base_progress = 20
    progress_range = 80
    python_path = get_venv_python_path(venv_dir)
    env = _get_clean_env_for_venv()
    subprocess_kwargs = _get_subprocess_kwargs()

    # -- Partition packages into CUDA (individual) and batch groups -----------
    cuda_packages: List[Tuple[str, str]] = []
    batch_packages: List[Tuple[str, str]] = []
    for pkg_name, ver_spec in required_packages:
        if cuda_enabled and pkg_name in ("torch", "torchvision"):
            cuda_packages.append((pkg_name, ver_spec))
        else:
            batch_packages.append((pkg_name, ver_spec))

    # Progress allocation: CUDA phase then batch phase
    cuda_progress_weight = 40 if cuda_packages else 0
    cuda_start = base_progress
    cuda_end = base_progress + int(progress_range * cuda_progress_weight / 100)
    batch_start = cuda_end
    batch_end = base_progress + progress_range  # == 100

    # -- Phase A: CUDA packages (individual installs) -------------------------
    _force_cuda_reinstall = False
    _cuda_index_for_batch = None
    if cuda_packages:
        _precheck_env = _get_clean_env_for_venv()
        _precheck_kwargs = _get_subprocess_kwargs()
        if _is_cpu_torch_installed(python_path, _precheck_env, _precheck_kwargs):
            _force_cuda_reinstall = True
            _log(
                "CPU torch detected in venv, CUDA packages will use "
                "--force-reinstall",
                Qgis.Info,
            )

        num_cuda = len(cuda_packages)
        for ci, (package_name, version_spec) in enumerate(cuda_packages):
            if cancel_check and cancel_check():
                _log("Installation cancelled by user", Qgis.Warning)
                return False, "Installation cancelled"

            package_spec = f"{package_name}{version_spec}"
            pkg_start = cuda_start + int((cuda_end - cuda_start) * ci / num_cuda)
            pkg_end = cuda_start + int((cuda_end - cuda_start) * (ci + 1) / num_cuda)

            if package_name == "torch":
                label = "GPU PyTorch (~2.5 GB)"
            else:
                label = "{} (CUDA)".format(package_name)

            if progress_callback:
                progress_callback(
                    pkg_start,
                    "Installing GPU dependencies... ({}/{})".format(ci + 1, num_cuda),
                )
            _log(
                "[CUDA {}/{}] Installing {}...".format(ci + 1, num_cuda, package_spec),
                Qgis.Info,
            )

            # Build install args
            if use_uv:
                pip_args = [
                    "pip",
                    "install",
                    "--python",
                    python_path,
                    "--upgrade",
                ]
                pip_args.extend(_get_uv_ssl_flags())
                pip_args.append(package_spec)
            else:
                pip_args = [
                    "install",
                    "--upgrade",
                    "--no-warn-script-location",
                    "--disable-pip-version-check",
                    "--prefer-binary",
                ]
                pip_args.append(package_spec)

            is_cuda_package = True
            _, gpu_info = detect_nvidia_gpu()
            cuda_index = _select_cuda_index(gpu_info)
            if cuda_index is None:
                _log(
                    "Driver too old for CUDA, installing CPU {} instead".format(
                        package_name
                    ),
                    Qgis.Warning,
                )
                is_cuda_package = False
                _driver_too_old = True
            else:
                _cuda_index_for_batch = cuda_index
                pip_args.extend(
                    [
                        "--index-url",
                        "https://download.pytorch.org/whl/{}".format(cuda_index),
                        "--no-cache" if use_uv else "--no-cache-dir",
                    ]
                )
                _log(
                    "Using CUDA {} index for {}".format(cuda_index, package_name),
                    Qgis.Info,
                )

            # Uninstall CPU torch before CUDA install
            if _force_cuda_reinstall and is_cuda_package:
                _log(
                    "Uninstalling CPU {} before CUDA install".format(package_name),
                    Qgis.Info,
                )
                try:
                    if use_uv:
                        uninstall_cmd = [
                            uv_path,
                            "pip",
                            "uninstall",
                            "--python",
                            python_path,
                            package_name,
                        ]
                    else:
                        uninstall_cmd = [
                            python_path,
                            "-m",
                            "pip",
                            "uninstall",
                            "-y",
                            package_name,
                        ]
                    subprocess.run(
                        uninstall_cmd,
                        capture_output=True,
                        text=True,
                        timeout=120,
                        env=env,
                        **subprocess_kwargs,
                    )
                except Exception as exc:
                    _log(
                        f"Failed to uninstall CPU {package_name}: {exc}",
                        Qgis.Warning,
                    )

            if use_uv:
                base_cmd = [uv_path] + pip_args
            else:
                base_cmd = [python_path, "-m", "pip"] + pip_args

            install_failed = False
            install_error_msg = ""
            last_returncode = None
            pkg_timeout = 2400

            try:
                result = _run_pip_install(
                    cmd=base_cmd,
                    timeout=pkg_timeout,
                    env=env,
                    subprocess_kwargs=subprocess_kwargs,
                    label=label,
                    progress_start=pkg_start,
                    progress_end=pkg_end,
                    progress_callback=progress_callback,
                    cancel_check=cancel_check,
                )

                if (
                    result.returncode == -1
                    and "cancelled" in (result.stderr or "").lower()
                ):
                    return False, "Installation cancelled"

                # Retry on hash mismatch
                if result.returncode != 0:
                    error_output = result.stderr or result.stdout or ""
                    if _is_hash_mismatch(error_output):
                        _log(
                            "Hash mismatch, retrying with --no-cache...",
                            Qgis.Warning,
                        )
                        nocache_flag = "--no-cache" if use_uv else "--no-cache-dir"
                        result = _run_pip_install(
                            cmd=base_cmd + [nocache_flag],
                            timeout=pkg_timeout,
                            env=env,
                            subprocess_kwargs=subprocess_kwargs,
                            label=label,
                            progress_start=pkg_start,
                            progress_end=pkg_end,
                            progress_callback=progress_callback,
                            cancel_check=cancel_check,
                        )
                        if (
                            result.returncode == -1
                            and "cancelled" in (result.stderr or "").lower()
                        ) or (cancel_check and cancel_check()):
                            return False, "Installation cancelled"

                if result.returncode != 0:
                    if use_uv:
                        result = _retry_uv_install_with_insecure_hosts(
                            result=result,
                            cmd=base_cmd,
                            timeout=pkg_timeout,
                            env=env,
                            subprocess_kwargs=subprocess_kwargs,
                            label=label,
                            progress_start=pkg_start,
                            progress_end=pkg_end,
                            progress_callback=progress_callback,
                            cancel_check=cancel_check,
                        )
                    else:
                        result = _retry_pip_install_with_insecure_hosts(
                            result=result,
                            cmd=base_cmd,
                            timeout=pkg_timeout,
                            env=env,
                            subprocess_kwargs=subprocess_kwargs,
                            label=label,
                            progress_start=pkg_start,
                            progress_end=pkg_end,
                            progress_callback=progress_callback,
                            cancel_check=cancel_check,
                        )
                    if (
                        result.returncode == -1
                        and "cancelled" in (result.stderr or "").lower()
                    ) or (cancel_check and cancel_check()):
                        return False, "Installation cancelled"

                # Retry on network errors
                if result.returncode != 0:
                    error_output = result.stderr or result.stdout or ""
                    if _is_network_error(error_output):
                        for attempt in range(1, 3):
                            _log(
                                "Network error, retrying in 5s "
                                "(attempt {}/2)...".format(attempt),
                                Qgis.Warning,
                            )
                            if progress_callback:
                                progress_callback(
                                    pkg_start,
                                    "Network error, retrying {}...".format(
                                        package_name
                                    ),
                                )
                            time.sleep(5)
                            if cancel_check and cancel_check():
                                return False, "Installation cancelled"
                            result = _run_pip_install(
                                cmd=base_cmd,
                                timeout=pkg_timeout,
                                env=env,
                                subprocess_kwargs=subprocess_kwargs,
                                label=label,
                                progress_start=pkg_start,
                                progress_end=pkg_end,
                                progress_callback=progress_callback,
                                cancel_check=cancel_check,
                            )
                            if (
                                result.returncode == -1
                                and "cancelled" in (result.stderr or "").lower()
                            ) or (cancel_check and cancel_check()):
                                return False, "Installation cancelled"
                            if result.returncode == 0:
                                break
                            if use_uv:
                                result = _retry_uv_install_with_insecure_hosts(
                                    result=result,
                                    cmd=base_cmd,
                                    timeout=pkg_timeout,
                                    env=env,
                                    subprocess_kwargs=subprocess_kwargs,
                                    label=label,
                                    progress_start=pkg_start,
                                    progress_end=pkg_end,
                                    progress_callback=progress_callback,
                                    cancel_check=cancel_check,
                                )
                            else:
                                result = _retry_pip_install_with_insecure_hosts(
                                    result=result,
                                    cmd=base_cmd,
                                    timeout=pkg_timeout,
                                    env=env,
                                    subprocess_kwargs=subprocess_kwargs,
                                    label=label,
                                    progress_start=pkg_start,
                                    progress_end=pkg_end,
                                    progress_callback=progress_callback,
                                    cancel_check=cancel_check,
                                )
                            if (
                                result.returncode == -1
                                and "cancelled" in (result.stderr or "").lower()
                            ) or (cancel_check and cancel_check()):
                                return False, "Installation cancelled"
                            if result.returncode == 0:
                                break

                if result.returncode == 0:
                    _log(
                        "Successfully installed {}".format(package_spec),
                        Qgis.Success,
                    )
                    if progress_callback:
                        progress_callback(pkg_end, "{} installed".format(package_name))
                else:
                    error_msg = (
                        result.stderr
                        or result.stdout
                        or "Return code {}".format(result.returncode)
                    )
                    _log(
                        "Failed to install {}: {}".format(package_spec, error_msg),
                        Qgis.Critical,
                    )
                    install_failed = True
                    # Keep the full output: _describe_install_failure()
                    # classifies it before truncating what it displays.
                    install_error_msg = _truncate_error(
                        error_msg, _CLASSIFY_OUTPUT_LIMIT
                    )
                    last_returncode = result.returncode

            except subprocess.TimeoutExpired:
                _log(
                    "Installation of {} timed out".format(package_spec),
                    Qgis.Critical,
                )
                install_failed = True
                install_error_msg = "Installation of {} timed out".format(package_name)
            except Exception as e:
                _log(
                    "Exception installing {}: {}".format(package_spec, e),
                    Qgis.Critical,
                )
                install_failed = True
                install_error_msg = "Error installing {}: {}".format(
                    package_name, _truncate_error(str(e))
                )

            # CUDA -> CPU fallback
            if install_failed and is_cuda_package:
                if cancel_check and cancel_check():
                    _log("Installation cancelled by user", Qgis.Warning)
                    return False, "Installation cancelled"
                _log(
                    "CUDA install of {} failed, falling back to CPU...".format(
                        package_name
                    ),
                    Qgis.Warning,
                )
                if progress_callback:
                    progress_callback(
                        pkg_start,
                        "CUDA failed, installing {} (CPU)...".format(package_name),
                    )
                if use_uv:
                    cpu_pip_args = [
                        "pip",
                        "install",
                        "--python",
                        python_path,
                        "--upgrade",
                    ]
                    cpu_pip_args.extend(_get_uv_ssl_flags())
                    cpu_pip_args.append(package_spec)
                    cpu_cmd = [uv_path] + cpu_pip_args
                else:
                    cpu_pip_args = [
                        "install",
                        "--upgrade",
                        "--no-warn-script-location",
                        "--disable-pip-version-check",
                        "--prefer-binary",
                    ]
                    cpu_pip_args.append(package_spec)
                    cpu_cmd = [python_path, "-m", "pip"] + cpu_pip_args
                try:
                    cpu_result = _run_pip_install(
                        cmd=cpu_cmd,
                        timeout=600,
                        env=env,
                        subprocess_kwargs=subprocess_kwargs,
                        label="{} (CPU fallback)".format(package_name),
                        progress_start=pkg_start,
                        progress_end=pkg_end,
                        progress_callback=progress_callback,
                        cancel_check=cancel_check,
                    )
                    if (
                        cpu_result.returncode == -1
                        and "cancelled" in (cpu_result.stderr or "").lower()
                    ) or (cancel_check and cancel_check()):
                        return False, "Installation cancelled"
                    if cpu_result.returncode != 0:
                        if use_uv:
                            cpu_result = _retry_uv_install_with_insecure_hosts(
                                result=cpu_result,
                                cmd=cpu_cmd,
                                timeout=600,
                                env=env,
                                subprocess_kwargs=subprocess_kwargs,
                                label="{} (CPU fallback)".format(package_name),
                                progress_start=pkg_start,
                                progress_end=pkg_end,
                                progress_callback=progress_callback,
                                cancel_check=cancel_check,
                            )
                        else:
                            cpu_result = _retry_pip_install_with_insecure_hosts(
                                result=cpu_result,
                                cmd=cpu_cmd,
                                timeout=600,
                                env=env,
                                subprocess_kwargs=subprocess_kwargs,
                                label="{} (CPU fallback)".format(package_name),
                                progress_start=pkg_start,
                                progress_end=pkg_end,
                                progress_callback=progress_callback,
                                cancel_check=cancel_check,
                            )
                        if (
                            cpu_result.returncode == -1
                            and "cancelled" in (cpu_result.stderr or "").lower()
                        ) or (cancel_check and cancel_check()):
                            return False, "Installation cancelled"
                    if cpu_result.returncode == 0:
                        _log(
                            "Successfully installed {} (CPU)".format(package_spec),
                            Qgis.Success,
                        )
                        if progress_callback:
                            progress_callback(
                                pkg_end,
                                "{} installed (CPU)".format(package_name),
                            )
                        install_failed = False
                        _cuda_fell_back = True
                    else:
                        cpu_err = cpu_result.stderr or cpu_result.stdout or ""
                        last_returncode = cpu_result.returncode
                        _log(
                            "Failed to install {} (CPU fallback): {}".format(
                                package_spec, cpu_err
                            ),
                            Qgis.Critical,
                        )
                        install_error_msg = (
                            "CUDA and CPU install both failed for {}: {}".format(
                                package_name,
                                _truncate_error(cpu_err, _CLASSIFY_OUTPUT_LIMIT),
                            )
                        )
                except subprocess.TimeoutExpired:
                    last_returncode = None
                    _log(
                        "Installation of {} (CPU fallback) timed out".format(
                            package_spec
                        ),
                        Qgis.Critical,
                    )
                    install_error_msg = (
                        "CUDA and CPU install both timed out for {}".format(
                            package_name
                        )
                    )
                except Exception as e:
                    last_returncode = None
                    _log(
                        "Exception installing {} (CPU fallback): {}".format(
                            package_spec, e
                        ),
                        Qgis.Critical,
                    )
                    install_error_msg = (
                        "CUDA and CPU install both failed for {}: {}".format(
                            package_name, _truncate_error(str(e))
                        )
                    )

            if install_failed:
                _log(
                    "pip error output: {}".format(install_error_msg),
                    Qgis.Critical,
                )
                return (
                    False,
                    _describe_install_failure(
                        package_name,
                        install_error_msg,
                        [package_spec],
                        returncode=last_returncode,
                    ),
                )

    # -- Phase B: Batch install remaining packages ----------------------------
    if batch_packages:
        if cancel_check and cancel_check():
            _log("Installation cancelled by user", Qgis.Warning)
            return False, "Installation cancelled"

        batch_specs = ["{}{}".format(name, ver) for name, ver in batch_packages]
        # On Linux CUDA, omit the [samgeo3] extra to avoid a triton conflict:
        # torch 2.6.0+cu124 pins triton==3.2.0, but the samgeo3 extra requires
        # triton>=3.5.1. Installing plain segment-geospatial + sam3 separately
        # lets torch's triton satisfy the runtime without an impossible resolve.
        if sys.platform == "linux" and cuda_enabled:
            batch_specs = [
                s.replace("segment-geospatial[samgeo3]", "segment-geospatial")
                for s in batch_specs
            ]
        constraint_args: List[str] = []
        torch_index_args: List[str] = []
        constraints_file = None
        if cuda_enabled and not _cuda_fell_back and not _driver_too_old:
            torch_constraints = _get_installed_torch_constraints(
                python_path,
                env,
                subprocess_kwargs,
            )
            constraints_file = _write_constraints_file(torch_constraints)
            if constraints_file:
                constraint_args = _build_constraint_args(
                    constraints_file, subprocess_kwargs, use_uv
                )
                if _cuda_index_for_batch:
                    torch_index_args = [
                        "--extra-index-url",
                        "https://download.pytorch.org/whl/{}".format(
                            _cuda_index_for_batch
                        ),
                    ]
                if constraint_args:
                    _log(
                        "Constraining batch install to existing PyTorch packages: "
                        "{}".format(", ".join(torch_constraints)),
                        Qgis.Info,
                    )
        _log(
            "Installing {} packages in batch: {}".format(
                len(batch_specs), ", ".join(batch_specs)
            ),
            Qgis.Info,
        )
        if progress_callback:
            progress_callback(batch_start, "Installing dependencies...")

        if use_uv:
            pip_args = [
                "pip",
                "install",
                "--python",
                python_path,
                "--upgrade",
            ]
            pip_args.extend(_get_uv_ssl_flags())
            pip_args.extend(torch_index_args)
            if torch_index_args:
                pip_args.extend(_UV_MULTI_INDEX_STRATEGY)
            pip_args.extend(constraint_args)
            pip_args.extend(batch_specs)
            base_cmd = [uv_path] + pip_args
        else:
            pip_args = [
                "install",
                "--upgrade",
                "--no-warn-script-location",
                "--disable-pip-version-check",
                "--prefer-binary",
            ]
            pip_args.extend(torch_index_args)
            pip_args.extend(constraint_args)
            pip_args.extend(batch_specs)
            base_cmd = [python_path, "-m", "pip"] + pip_args

        batch_timeout = 3600  # 60 min for entire batch

        try:
            result = _run_pip_install(
                cmd=base_cmd,
                timeout=batch_timeout,
                env=env,
                subprocess_kwargs=subprocess_kwargs,
                label="dependencies",
                progress_start=batch_start,
                progress_end=batch_end,
                progress_callback=progress_callback,
                cancel_check=cancel_check,
            )

            if result.returncode == -1 and "cancelled" in (result.stderr or "").lower():
                return False, "Installation cancelled"

            # Retry on hash mismatch
            if result.returncode != 0:
                error_output = result.stderr or result.stdout or ""
                if _is_hash_mismatch(error_output):
                    _log(
                        "Hash mismatch, retrying batch with --no-cache...",
                        Qgis.Warning,
                    )
                    nocache_flag = "--no-cache" if use_uv else "--no-cache-dir"
                    result = _run_pip_install(
                        cmd=base_cmd + [nocache_flag],
                        timeout=batch_timeout,
                        env=env,
                        subprocess_kwargs=subprocess_kwargs,
                        label="dependencies (no-cache retry)",
                        progress_start=batch_start,
                        progress_end=batch_end,
                        progress_callback=progress_callback,
                        cancel_check=cancel_check,
                    )

            if result.returncode != 0:
                if use_uv:
                    result = _retry_uv_install_with_insecure_hosts(
                        result=result,
                        cmd=base_cmd,
                        timeout=batch_timeout,
                        env=env,
                        subprocess_kwargs=subprocess_kwargs,
                        label="dependencies",
                        progress_start=batch_start,
                        progress_end=batch_end,
                        progress_callback=progress_callback,
                        cancel_check=cancel_check,
                    )
                else:
                    result = _retry_pip_install_with_insecure_hosts(
                        result=result,
                        cmd=base_cmd,
                        timeout=batch_timeout,
                        env=env,
                        subprocess_kwargs=subprocess_kwargs,
                        label="dependencies",
                        progress_start=batch_start,
                        progress_end=batch_end,
                        progress_callback=progress_callback,
                        cancel_check=cancel_check,
                    )
                if (
                    result.returncode == -1
                    and "cancelled" in (result.stderr or "").lower()
                ) or (cancel_check and cancel_check()):
                    return False, "Installation cancelled"

            # Retry on network errors
            if result.returncode != 0:
                error_output = result.stderr or result.stdout or ""
                if _is_network_error(error_output):
                    for attempt in range(1, 3):
                        _log(
                            "Network error, retrying batch in 5s "
                            "(attempt {}/2)...".format(attempt),
                            Qgis.Warning,
                        )
                        if progress_callback:
                            progress_callback(
                                batch_start,
                                "Network error, retrying...",
                            )
                        time.sleep(5)
                        if cancel_check and cancel_check():
                            return False, "Installation cancelled"
                        result = _run_pip_install(
                            cmd=base_cmd,
                            timeout=batch_timeout,
                            env=env,
                            subprocess_kwargs=subprocess_kwargs,
                            label="dependencies (retry {})".format(attempt),
                            progress_start=batch_start,
                            progress_end=batch_end,
                            progress_callback=progress_callback,
                            cancel_check=cancel_check,
                        )
                        if (
                            result.returncode == -1
                            and "cancelled" in (result.stderr or "").lower()
                        ) or (cancel_check and cancel_check()):
                            return False, "Installation cancelled"
                        if result.returncode == 0:
                            break
                        if use_uv:
                            result = _retry_uv_install_with_insecure_hosts(
                                result=result,
                                cmd=base_cmd,
                                timeout=batch_timeout,
                                env=env,
                                subprocess_kwargs=subprocess_kwargs,
                                label="dependencies (retry {})".format(attempt),
                                progress_start=batch_start,
                                progress_end=batch_end,
                                progress_callback=progress_callback,
                                cancel_check=cancel_check,
                            )
                        else:
                            result = _retry_pip_install_with_insecure_hosts(
                                result=result,
                                cmd=base_cmd,
                                timeout=batch_timeout,
                                env=env,
                                subprocess_kwargs=subprocess_kwargs,
                                label="dependencies (retry {})".format(attempt),
                                progress_start=batch_start,
                                progress_end=batch_end,
                                progress_callback=progress_callback,
                                cancel_check=cancel_check,
                            )
                        if (
                            result.returncode == -1
                            and "cancelled" in (result.stderr or "").lower()
                        ) or (cancel_check and cancel_check()):
                            return False, "Installation cancelled"
                        if result.returncode == 0:
                            break

            # If batch failed, check if an optional package caused it
            if result.returncode != 0:
                error_output = result.stderr or result.stdout or ""
                failed_pkg = _classify_batch_error(error_output, batch_specs)
                if failed_pkg and _is_optional_install_package(failed_pkg):
                    _log(
                        "Optional package {} failed in batch; "
                        "retrying without it...".format(failed_pkg),
                        Qgis.Warning,
                    )
                    # Strip only the failed package, keeping extras on remaining
                    # specs. For example, dropping "sam3" must keep
                    # "segment-geospatial[samgeo3]" intact.
                    retry_specs = []
                    for spec in batch_specs:
                        spec_name = re.split(r"[><=!]", spec)[0].strip()
                        spec_base = re.sub(r"\[.*?\]", "", spec_name)
                        if spec_base == failed_pkg:
                            continue
                        retry_specs.append(spec)
                    if retry_specs:
                        if use_uv:
                            retry_args = [
                                "pip",
                                "install",
                                "--python",
                                python_path,
                                "--upgrade",
                            ]
                            retry_args.extend(_get_uv_ssl_flags())
                            retry_args.extend(torch_index_args)
                            if torch_index_args:
                                retry_args.extend(_UV_MULTI_INDEX_STRATEGY)
                            retry_args.extend(constraint_args)
                            retry_args.extend(retry_specs)
                            retry_cmd = [uv_path] + retry_args
                        else:
                            retry_args = [
                                "install",
                                "--upgrade",
                                "--no-warn-script-location",
                                "--disable-pip-version-check",
                                "--prefer-binary",
                            ]
                            retry_args.extend(torch_index_args)
                            retry_args.extend(constraint_args)
                            retry_args.extend(retry_specs)
                            retry_cmd = [
                                python_path,
                                "-m",
                                "pip",
                            ] + retry_args

                        result = _run_pip_install(
                            cmd=retry_cmd,
                            timeout=batch_timeout,
                            env=env,
                            subprocess_kwargs=subprocess_kwargs,
                            label="dependencies (without {})".format(failed_pkg),
                            progress_start=batch_start,
                            progress_end=batch_end,
                            progress_callback=progress_callback,
                            cancel_check=cancel_check,
                        )
                        if (
                            result.returncode == -1
                            and "cancelled" in (result.stderr or "").lower()
                        ) or (cancel_check and cancel_check()):
                            return False, "Installation cancelled"
                        if result.returncode != 0:
                            if use_uv:
                                result = _retry_uv_install_with_insecure_hosts(
                                    result=result,
                                    cmd=retry_cmd,
                                    timeout=batch_timeout,
                                    env=env,
                                    subprocess_kwargs=subprocess_kwargs,
                                    label="dependencies (without {})".format(
                                        failed_pkg
                                    ),
                                    progress_start=batch_start,
                                    progress_end=batch_end,
                                    progress_callback=progress_callback,
                                    cancel_check=cancel_check,
                                )
                            else:
                                result = _retry_pip_install_with_insecure_hosts(
                                    result=result,
                                    cmd=retry_cmd,
                                    timeout=batch_timeout,
                                    env=env,
                                    subprocess_kwargs=subprocess_kwargs,
                                    label="dependencies (without {})".format(
                                        failed_pkg
                                    ),
                                    progress_start=batch_start,
                                    progress_end=batch_end,
                                    progress_callback=progress_callback,
                                    cancel_check=cancel_check,
                                )
                        if result.returncode == 0:
                            _log(
                                "Batch succeeded without optional "
                                "package {}".format(failed_pkg),
                                Qgis.Warning,
                            )

            if result.returncode == 0:
                _log("Batch install succeeded for all packages", Qgis.Success)
                if progress_callback:
                    progress_callback(batch_end, "All dependencies installed")
            else:
                error_output = result.stderr or result.stdout or ""
                failed_pkg = (
                    _classify_batch_error(error_output, batch_specs) or "dependencies"
                )
                _log(
                    "Batch install failed: {}".format(error_output),
                    Qgis.Critical,
                )
                return (
                    False,
                    _describe_install_failure(
                        failed_pkg,
                        error_output,
                        batch_specs,
                        returncode=result.returncode,
                    ),
                )

        except subprocess.TimeoutExpired:
            _log("Batch install timed out", Qgis.Critical)
            return False, "Dependency installation timed out"
        except Exception as e:
            _log("Exception during batch install: {}".format(e), Qgis.Critical)
            return False, "Error installing dependencies: {}".format(
                _truncate_error(str(e))
            )
        finally:
            _remove_temp_file(constraints_file)

    if progress_callback:
        progress_callback(100, "All dependencies installed")

    _log("=" * 50, Qgis.Success)
    _log("All dependencies installed successfully!", Qgis.Success)
    _log(f"Virtual environment: {venv_dir}", Qgis.Success)
    _log("=" * 50, Qgis.Success)

    if _driver_too_old:
        return True, "All dependencies installed successfully [DRIVER_TOO_OLD]"
    if _cuda_fell_back:
        return True, "All dependencies installed successfully [CUDA_FALLBACK]"
    return True, "All dependencies installed successfully"


# ---------------------------------------------------------------------------
# Verification
# ---------------------------------------------------------------------------


def _get_verification_timeout(package_name: str) -> int:
    """Get verification timeout for a package.

    Args:
        package_name: The package name.

    Returns:
        Timeout in seconds.
    """
    if package_name == "torch":
        return 120
    elif package_name in (
        "torchvision",
        "geoai-py",
        "segment-geospatial",
        "segment-geospatial[samgeo3]",
        "triton-windows",
        "sam3",
        "transformers",
        "deepforest",
    ):
        return 120
    else:
        return 60


def _get_verification_code(package_name: str) -> str:
    """Get verification code that tests the package works.

    Args:
        package_name: The package name.

    Returns:
        Python code string to verify the package.
    """
    prefix = _get_windows_dll_setup_code() + "\n"
    if package_name == "torch":
        code = "import torch; t = torch.tensor([1, 2, 3]); print(t.sum())"
    elif package_name == "torchvision":
        code = "import torchvision; print(torchvision.__version__)"
    elif package_name == "geoai-py":
        code = "import geoai; print(geoai.__version__)"
    elif package_name == "segment-geospatial" or package_name.startswith(
        "segment-geospatial["
    ):
        code = "import torch; import samgeo; print(samgeo.__version__)"
    elif package_name == "sam3":
        code = "import torch; import sam3; import sam3.model_builder; print('ok')"
    elif package_name == "transformers":
        code = (
            "import transformers; "
            "from packaging.version import parse as _v; "
            "v = transformers.__version__; "
            "assert _v(v) >= _v('4.56.2'), f'Expected >=4.56.2, got {v}'; "
            "print(v)"
        )
    elif package_name == "triton-windows":
        code = "import triton; print('ok')"
    elif package_name == "deepforest":
        code = "\n".join(
            [
                "import torch",
                "try:",
                "    import deepforest",
                "except Exception as e:",
                "    try:",
                "        from importlib.metadata import version as _dist_version",
                "        v = _dist_version('deepforest')",
                "    except Exception:",
                "        raise",
                "    from packaging.version import parse as _v",
                "    if _v(v) < _v('2.1.0'):",
                "        raise RuntimeError(f'Expected >=2.1.0, got {v}') from e",
                "    raise",
                "from packaging.version import parse as _v",
                "v = getattr(deepforest, '__version__', '0')",
                "if _v(v) < _v('2.1.0'):",
                "    raise RuntimeError(f'Expected >=2.1.0, got {v}')",
                "try:",
                "    from deepforest import main",
                "except Exception as e:",
                "    raise RuntimeError(f'DeepForest {v} import failed: {e}') from e",
                "print(v)",
            ]
        )
    elif package_name == "omniwatermask":
        code = "import torch; import omniwatermask; print('ok')"
    elif package_name == "torchange":
        code = (
            "import torch; "
            "from torchange.models.segment_any_change import AnyChange; "
            "print('ok')"
        )
    else:
        import_name = package_name.replace("-", "_")
        code = f"import {import_name}"
    return prefix + code


def verify_venv(
    venv_dir: str = None,
    progress_callback: Optional[Callable[[int, str], None]] = None,
) -> Tuple[bool, str]:
    """Verify all required packages are importable in the venv.

    Args:
        venv_dir: Optional venv directory path. Uses VENV_DIR if None.
        progress_callback: Optional function called with (percent, message).

    Returns:
        Tuple of (success, message).
    """
    if venv_dir is None:
        venv_dir = VENV_DIR

    if not venv_exists(venv_dir):
        return False, "Virtual environment not found"

    python_path = get_venv_python_path(venv_dir)
    env = _get_clean_env_for_venv()
    subprocess_kwargs = _get_subprocess_kwargs()

    required_packages = _get_required_packages()
    total_packages = len(required_packages)
    optional_failures: List[str] = []
    for i, (package_name, _) in enumerate(required_packages):
        if progress_callback:
            percent = int((i / total_packages) * 100)
            progress_callback(
                percent,
                f"Verifying {package_name}... ({i + 1}/{total_packages})",
            )

        verify_code = _get_verification_code(package_name)
        cmd = [python_path, "-c", verify_code]
        pkg_timeout = _get_verification_timeout(package_name)

        try:
            result = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=pkg_timeout,
                env=env,
                **subprocess_kwargs,
            )

            if result.returncode != 0:
                error_detail = _truncate_error(result.stderr or result.stdout or "")
                _log(
                    "Package {} verification failed: {}".format(
                        package_name, error_detail
                    ),
                    Qgis.Warning,
                )
                if _is_optional_verify_package(package_name):
                    _log(
                        "Package {} verification failed but is optional on this "
                        "platform; continuing.".format(package_name),
                        Qgis.Warning,
                    )
                    optional_failures.append(package_name)
                    continue
                return False, "Package {} is broken: {}".format(
                    package_name, error_detail
                )

        except subprocess.TimeoutExpired:
            _log(
                "Verification of {} timed out ({}s), retrying...".format(
                    package_name, pkg_timeout
                ),
                Qgis.Info,
            )
            try:
                result = subprocess.run(
                    cmd,
                    capture_output=True,
                    text=True,
                    timeout=pkg_timeout,
                    env=env,
                    **subprocess_kwargs,
                )
                if result.returncode != 0:
                    error_detail = _truncate_error(result.stderr or result.stdout or "")
                    if _is_optional_verify_package(package_name):
                        _log(
                            "Package {} verification failed on retry but is optional "
                            "on this platform; continuing.".format(package_name),
                            Qgis.Warning,
                        )
                        optional_failures.append(package_name)
                        continue
                    return False, "Package {} is broken: {}".format(
                        package_name, error_detail
                    )
            except subprocess.TimeoutExpired:
                if _is_optional_verify_package(package_name):
                    _log(
                        "Verification of {} timed out but package is optional on "
                        "this platform; continuing.".format(package_name),
                        Qgis.Warning,
                    )
                    optional_failures.append(package_name)
                    continue
                return False, "Verification error: {} (timed out)".format(package_name)
            except Exception as e:
                if _is_optional_verify_package(package_name):
                    _log(
                        "Verification error for {} but package is optional on this "
                        "platform; continuing: {}".format(package_name, str(e)[:120]),
                        Qgis.Warning,
                    )
                    optional_failures.append(package_name)
                    continue
                return False, "Verification error: {} ({})".format(
                    package_name, str(e)[:100]
                )

        except Exception as e:
            _log(
                "Failed to verify {}: {}".format(package_name, str(e)),
                Qgis.Warning,
            )
            return False, "Verification error: {}".format(package_name)

    if progress_callback:
        progress_callback(100, "Verification complete")

    if optional_failures:
        unique_optional = sorted(set(optional_failures))
        _log(
            "Virtual environment verified with optional package failures: {}".format(
                ", ".join(unique_optional)
            ),
            Qgis.Warning,
        )
        return (
            True,
            "Virtual environment ready (optional packages unavailable: {})".format(
                ", ".join(unique_optional)
            ),
        )

    _log("Virtual environment verified successfully", Qgis.Success)
    return True, "Virtual environment ready"


# ---------------------------------------------------------------------------
# Cleanup helpers
# ---------------------------------------------------------------------------


def cleanup_old_venv_directories() -> List[str]:
    """Remove old venv directories that don't match current Python version.

    Returns:
        List of removed directory paths.
    """
    current_venv_name = f"venv_{PYTHON_VERSION}"
    removed = []

    try:
        if not os.path.exists(CACHE_DIR):
            return removed
        for entry in os.listdir(CACHE_DIR):
            entry_cmp = os.path.normcase(entry)
            current_cmp = os.path.normcase(current_venv_name)
            if (
                entry_cmp.startswith(os.path.normcase("venv_py"))
                and entry_cmp != current_cmp
            ):
                old_path = os.path.join(CACHE_DIR, entry)
                if os.path.isdir(old_path):
                    try:
                        shutil.rmtree(old_path)
                        _log(f"Cleaned up old venv: {old_path}", Qgis.Info)
                        removed.append(old_path)
                    except Exception as e:
                        _log(
                            f"Failed to remove old venv {old_path}: {e}",
                            Qgis.Warning,
                        )
    except Exception as e:
        _log(f"Error scanning for old venvs: {e}", Qgis.Warning)

    return removed


# ---------------------------------------------------------------------------
# Quick check & status
# ---------------------------------------------------------------------------


def _normalize_dist_name(name: str) -> str:
    """Normalize a Python distribution name for metadata comparisons.

    Extras are stripped because the ``Name:`` field in ``METADATA`` never
    includes them, so ``segment-geospatial[samgeo3]`` must compare equal to
    the installed distribution ``segment-geospatial``.

    Args:
        name: Distribution name, optionally with extras.

    Returns:
        Normalized distribution name.
    """
    base_name = re.sub(r"\[.*?\]", "", name)
    return re.sub(r"[-_.]+", "-", base_name).lower()


def _read_dist_version(site_packages: str, dist_name: str) -> Optional[str]:
    """Read installed distribution version from ``*.dist-info/METADATA``.

    Args:
        site_packages: Path to the venv site-packages directory.
        dist_name: Distribution name to look up.

    Returns:
        Installed version string, or None if metadata was not found.
    """
    expected_name = _normalize_dist_name(dist_name)
    try:
        entries = os.listdir(site_packages)
    except OSError:
        return None

    for entry in entries:
        if not entry.endswith(".dist-info"):
            continue
        metadata_path = os.path.join(site_packages, entry, "METADATA")
        try:
            with open(metadata_path, "r", encoding="utf-8") as f:
                metadata = f.read()
        except OSError:
            continue

        found_name = None
        found_version = None
        for line in metadata.splitlines():
            if line.startswith("Name:"):
                found_name = line.split(":", 1)[1].strip()
            elif line.startswith("Version:"):
                found_version = line.split(":", 1)[1].strip()
            if found_name and found_version:
                break

        if found_name and _normalize_dist_name(found_name) == expected_name:
            return found_version

    return None


def _fallback_version_parts(version: str) -> Tuple[Tuple[int, ...], int]:
    """Convert a version string to fallback comparable parts.

    Args:
        version: Version string.

    Returns:
        Tuple of numeric release components and prerelease rank.
    """
    match = re.match(r"(\d+(?:\.\d+)*)(.*)", version or "")
    if not match:
        return (), -1
    release = tuple(int(part) for part in match.group(1).split("."))
    suffix = match.group(2).lower().lstrip(".-")
    if not suffix:
        return release, 0
    if suffix.startswith(("dev", "a", "b", "rc")):
        return release, -1
    if suffix.startswith("post"):
        return release, 1
    return release, -1


def _compare_versions(version: str, other: str) -> int:
    """Compare two version strings using PEP 440 when available.

    Args:
        version: First version string.
        other: Second version string.

    Returns:
        -1 if version is lower, 0 if equal, 1 if higher.
    """
    try:
        from packaging.version import parse as parse_version

        parsed_version = parse_version(version)
        parsed_other = parse_version(other)
        if parsed_version < parsed_other:
            return -1
        if parsed_version > parsed_other:
            return 1
        return 0
    except Exception:
        version_release, version_rank = _fallback_version_parts(version)
        other_release, other_rank = _fallback_version_parts(other)
        max_len = max(len(version_release), len(other_release))
        version_key = version_release + (0,) * (max_len - len(version_release))
        other_key = other_release + (0,) * (max_len - len(other_release))
        if version_key < other_key:
            return -1
        if version_key > other_key:
            return 1
        if version_rank < other_rank:
            return -1
        if version_rank > other_rank:
            return 1
        return 0


def _version_satisfies(version: str, spec: str) -> bool:
    """Check whether a version satisfies a simple requirement specifier.

    Args:
        version: Installed version string.
        spec: Requirement specifier. Supports ``>=`` and ``==``.

    Returns:
        True if the version satisfies the specifier.
    """
    spec = (spec or "").strip()
    if not spec:
        return True
    if spec.startswith(">="):
        return _compare_versions(version, spec[2:].strip()) >= 0
    if spec.startswith("=="):
        return _compare_versions(version, spec[2:].strip()) == 0
    return False


def _package_dir_name(package_name: str) -> str:
    """Return the import package directory expected in site-packages.

    Extras are stripped before lookup so ``segment-geospatial[samgeo3]``
    resolves to ``samgeo`` instead of ``segment_geospatial[samgeo3]``.

    Args:
        package_name: Distribution name, optionally with extras.

    Returns:
        Expected import package directory name.
    """
    base_name = re.sub(r"\[.*?\]", "", package_name)
    package_markers = {
        "geoai-py": "geoai",
        "segment-geospatial": "samgeo",
        "triton-windows": "triton",
    }
    return package_markers.get(base_name, base_name.replace("-", "_"))


def _quick_check_packages(venv_dir: str = None) -> Tuple[bool, str]:
    """Fast filesystem check that packages exist in site-packages.

    Does NOT spawn subprocesses -- safe for the main thread. Also checks
    simple version constraints from installed distribution metadata, so a
    stale managed environment is not treated as ready only because package
    directories exist.

    Args:
        venv_dir: Optional venv directory path. Uses VENV_DIR if None.

    Returns:
        Tuple of (packages_found, message).
    """
    if venv_dir is None:
        venv_dir = VENV_DIR

    site_packages = get_venv_site_packages(venv_dir)
    if not os.path.exists(site_packages):
        return False, "site-packages directory not found"

    for package_name, _ in _get_required_packages():
        if _is_optional_verify_package(package_name):
            continue
        dir_name = _package_dir_name(package_name)
        pkg_dir = os.path.join(site_packages, dir_name)
        if not os.path.exists(pkg_dir):
            _log(
                "Quick check: {} not found at {}".format(package_name, pkg_dir),
                Qgis.Warning,
            )
            return False, "Package {} not found".format(package_name)

    for package_name, version_spec in _get_required_packages():
        if not version_spec:
            continue
        installed_version = _read_dist_version(site_packages, package_name)
        if installed_version is None:
            _log(
                "Quick check: distribution metadata not found for {}".format(
                    package_name
                ),
                Qgis.Warning,
            )
            return False, "Package {} metadata not found".format(package_name)
        if not _version_satisfies(installed_version, version_spec):
            _log(
                "Quick check: {} {} does not satisfy {}".format(
                    package_name, installed_version, version_spec
                ),
                Qgis.Warning,
            )
            return (
                False,
                "Package {} {} does not satisfy {}".format(
                    package_name, installed_version, version_spec
                ),
            )

    _log(
        "Quick check: all packages found in {}".format(site_packages),
        Qgis.Info,
    )
    return True, "All packages found"


def get_venv_status() -> Tuple[bool, str]:
    """Get the status of the complete installation.

    Performs a quick filesystem check (no subprocess calls).
    Safe to call from the main thread.

    Returns:
        Tuple of (is_ready, message).
    """
    from .python_manager import get_python_full_version, standalone_python_exists

    if not standalone_python_exists():
        # Also check for QGIS Python fallback on Windows or system Python
        # fallback on Linux
        if (
            sys.platform == "win32" or sys.platform.startswith("linux")
        ) and venv_exists():
            pass  # venv was created with fallback Python
        else:
            _log("get_venv_status: standalone Python not found", Qgis.Info)
            return False, "Dependencies not installed"

    if not venv_exists():
        _log(f"get_venv_status: venv not found at {VENV_DIR}", Qgis.Info)
        return False, "Virtual environment not configured"

    if not venv_python_version_matches():
        return (
            False,
            "Virtual environment was built for a different Python version; "
            "please reinstall dependencies",
        )

    is_present, msg = _quick_check_packages()
    if is_present:
        stored_hash = _read_deps_hash()
        current_hash = _compute_deps_hash()
        if stored_hash is not None and stored_hash != current_hash:
            _log(
                "get_venv_status: deps hash mismatch "
                "(stored={}, current={})".format(stored_hash, current_hash),
                Qgis.Warning,
            )
            return False, "Dependencies need updating"
        if stored_hash is None:
            _log(
                "get_venv_status: no deps hash file, writing current hash",
                Qgis.Info,
            )
            _write_deps_hash()
        python_version = get_python_full_version()
        _log("get_venv_status: ready (quick check passed)", Qgis.Success)
        return True, "Ready (Python {})".format(python_version)
    else:
        _log(f"get_venv_status: quick check failed: {msg}", Qgis.Warning)
        return False, "Virtual environment incomplete: {}".format(msg)


def remove_venv(venv_dir: str = None) -> Tuple[bool, str]:
    """Remove the virtual environment.

    Args:
        venv_dir: Optional venv directory path. Uses VENV_DIR if None.

    Returns:
        Tuple of (success, message).
    """
    if venv_dir is None:
        venv_dir = VENV_DIR

    if not os.path.exists(venv_dir):
        return True, "Virtual environment does not exist"

    try:
        shutil.rmtree(venv_dir)
        _log(f"Removed virtual environment: {venv_dir}", Qgis.Success)
        return True, "Virtual environment removed"
    except Exception as e:
        _log(f"Failed to remove venv: {e}", Qgis.Warning)
        return False, f"Failed to remove venv: {str(e)[:200]}"


# ---------------------------------------------------------------------------
# Full orchestration
# ---------------------------------------------------------------------------


def create_venv_and_install(
    progress_callback: Optional[Callable[[int, str], None]] = None,
    cancel_check: Optional[Callable[[], bool]] = None,
    cuda_enabled: bool = False,
) -> Tuple[bool, str]:
    """Complete installation: download Python + uv + create venv + install.

    Progress breakdown:
    - 0-10%: Download Python standalone (~50MB)
    - 10-13%: Download uv package installer (~15MB)
    - 13-18%: Create virtual environment
    - 18-95%: Install packages
    - 95-100%: Verify installation

    Args:
        progress_callback: Optional function called with (percent, message).
        cancel_check: Optional function returning True to cancel.
        cuda_enabled: Whether to install CUDA-enabled PyTorch.

    Returns:
        Tuple of (success, message).
    """
    from .python_manager import (
        download_python_standalone,
        get_python_full_version,
        remove_standalone_python,
        standalone_has_installed_packages,
        standalone_python_exists,
        standalone_python_matches_qgis,
    )
    from .uv_manager import download_uv
    from .uv_manager import uv_exists as _uv_exists

    _log_system_info()

    # Early check: verify cache directory is writable
    try:
        os.makedirs(CACHE_DIR, exist_ok=True)
        test_file = os.path.join(CACHE_DIR, ".write_test")
        with open(test_file, "w") as f:
            f.write("test")
        os.remove(test_file)
    except OSError as e:
        if os.environ.get("GEOAI_CACHE_DIR") or os.environ.get("GEOAI_VENV_DIR"):
            hint = f"The GEOAI_CACHE_DIR is set to: {CACHE_DIR}"
        else:
            hint = (
                "Set the GEOAI_CACHE_DIR environment variable to a "
                "writable directory before launching QGIS."
            )
        return False, f"Cannot write to installation directory: {CACHE_DIR}\n{hint}"

    rosetta_warning = _check_rosetta_warning()
    if rosetta_warning:
        _log(rosetta_warning, Qgis.Warning)

    removed_venvs = cleanup_old_venv_directories()
    if removed_venvs:
        _log(f"Removed {len(removed_venvs)} old venv directories", Qgis.Info)

    # Step 0: Replace a standalone Python that no longer fits. It is shared
    # across QGIS upgrades (issue #964) and older plugin versions could
    # install packages straight into it (issue #925). The venv points at the
    # standalone, so it has to be rebuilt too.
    if standalone_python_exists():
        stale_reason = None
        if not standalone_python_matches_qgis():
            stale_reason = "it does not match the QGIS Python version"
        elif standalone_has_installed_packages():
            stale_reason = "packages were installed into it directly"
        if stale_reason:
            _log(
                "Replacing standalone Python because {}".format(stale_reason),
                Qgis.Warning,
            )
            if progress_callback:
                progress_callback(1, "Replacing outdated Python runtime...")
            removed, remove_msg = remove_standalone_python()
            if not removed:
                return False, (
                    "Cannot replace the outdated Python runtime in {}: {}. "
                    "Close QGIS, delete that folder and try again."
                ).format(os.path.join(CACHE_DIR, "python_standalone"), remove_msg)
            _cleanup_partial_venv(VENV_DIR)

    # Step 1: Download Python standalone (0-10%)
    if not standalone_python_exists():
        python_version = get_python_full_version()
        _log(f"Downloading Python {python_version} standalone...", Qgis.Info)

        def python_progress(percent, msg):
            if progress_callback:
                progress_callback(int(percent * 0.10), msg)

        success, msg = download_python_standalone(
            progress_callback=python_progress,
            cancel_check=cancel_check,
        )

        if not success:
            if sys.platform == "win32":
                qgis_python = _get_qgis_python()
                if qgis_python:
                    if sys.version_info < (3, 9):
                        py_ver = "{}.{}.{}".format(
                            sys.version_info.major,
                            sys.version_info.minor,
                            sys.version_info.micro,
                        )
                        return (
                            False,
                            "Python {} is too old. Please upgrade QGIS.".format(py_ver),
                        )
                    _log(
                        "Standalone Python download failed, "
                        "falling back to QGIS Python: {}".format(msg),
                        Qgis.Warning,
                    )
                    if progress_callback:
                        progress_callback(10, "Using QGIS Python (fallback)...")
                else:
                    return False, f"Failed to download Python: {msg}"
            elif sys.platform.startswith("linux"):
                linux_python = _get_linux_system_python()
                if linux_python:
                    _log(
                        "Standalone Python download failed, "
                        "falling back to system Python: {}".format(msg),
                        Qgis.Warning,
                    )
                    if progress_callback:
                        progress_callback(10, "Using system Python (fallback)...")
                else:
                    # No system Python matches QGIS; create_venv() can still
                    # use a uv-managed Python of the right version.
                    _log(
                        "Standalone Python download failed and no system "
                        "Python matches QGIS; will try a uv-managed Python: "
                        "{}".format(msg),
                        Qgis.Warning,
                    )
            else:
                return False, f"Failed to download Python: {msg}"

        if cancel_check and cancel_check():
            return False, "Installation cancelled"
    else:
        _log("Python standalone already installed", Qgis.Info)
        if progress_callback:
            progress_callback(10, "Python standalone ready")

    # Step 1b: Download uv package installer (10-13%)
    if not _uv_exists():
        _log("Downloading uv package installer...", Qgis.Info)
        if progress_callback:
            progress_callback(10, "Downloading uv package installer...")

        def uv_progress(percent, msg):
            if progress_callback:
                # Map 0-100 to 10-13
                progress_callback(10 + int(percent * 0.03), msg)

        uv_success, uv_msg = download_uv(
            progress_callback=uv_progress,
            cancel_check=cancel_check,
        )
        if not uv_success:
            # Non-fatal: fall back to pip for venv creation and installation
            _log(
                "uv download failed (will use pip instead): {}".format(uv_msg),
                Qgis.Warning,
            )
        else:
            _log("uv package installer ready", Qgis.Info)

        if cancel_check and cancel_check():
            return False, "Installation cancelled"
    else:
        _log("uv package installer already installed", Qgis.Info)
        if progress_callback:
            progress_callback(13, "uv package installer ready")

    # Step 2: Create venv (13-18%)
    reusable_venv = False
    if venv_exists():
        if progress_callback:
            progress_callback(15, "Checking virtual environment...")
        reusable_venv = venv_python_works()
        home = _read_pyvenv_cfg(VENV_DIR).get("home", "")
        if (
            reusable_venv
            and sys.platform == "win32"
            and home
            and os.path.normcase(os.path.abspath(home))
            == os.path.normcase(os.path.abspath(sys.prefix))
        ):
            # A venv left by an earlier QGIS-Python fallback may lack ssl
            # (issue #911); repair it before installing anything.
            ssl_ok, ssl_msg = _ensure_venv_ssl(
                VENV_DIR, _get_clean_env_for_venv(), _get_subprocess_kwargs()
            )
            if not ssl_ok:
                _log(ssl_msg, Qgis.Warning)
                reusable_venv = False
        if reusable_venv:
            _log("Virtual environment already exists", Qgis.Info)
            if progress_callback:
                progress_callback(18, "Virtual environment ready")
        else:
            _log(
                "Existing virtual environment is broken; recreating it",
                Qgis.Warning,
            )
            if progress_callback:
                progress_callback(15, "Repairing virtual environment...")
            _cleanup_partial_venv(VENV_DIR)

    if not reusable_venv:
        success, msg = create_venv(progress_callback=progress_callback)
        if not success:
            return False, msg

        if cancel_check and cancel_check():
            return False, "Installation cancelled"

    # Step 3: Install dependencies (18-95%)
    def deps_progress(percent, msg):
        if progress_callback:
            mapped = 18 + int((percent - 20) * 77 / 80)
            progress_callback(min(mapped, 95), msg)

    success, msg = install_dependencies(
        progress_callback=deps_progress,
        cancel_check=cancel_check,
        cuda_enabled=cuda_enabled,
    )

    if not success:
        return False, msg

    _driver_too_old = "[DRIVER_TOO_OLD]" in msg
    _cuda_fell_back = "[CUDA_FALLBACK]" in msg

    # Step 4: Verify (95-100%)
    def verify_progress(percent: int, msg: str):
        if progress_callback:
            mapped = 95 + int(percent * 0.04)
            progress_callback(min(mapped, 99), msg)

    is_valid, verify_msg = verify_venv(progress_callback=verify_progress)

    if not is_valid and cuda_enabled:
        if _is_torch_related_verify_failure(verify_msg):
            _log(
                "Verification failed with CUDA torch, "
                "falling back to CPU: {}".format(verify_msg),
                Qgis.Warning,
            )
            _reinstall_cpu_torch(VENV_DIR, progress_callback=progress_callback)
            is_valid, verify_msg = verify_venv(progress_callback=verify_progress)
            _cuda_fell_back = True
        else:
            _log(
                "Verification failed, but it does not appear to be a torch/CUDA "
                "issue. Skipping CPU torch fallback: {}".format(verify_msg),
                Qgis.Warning,
            )

    # CUDA smoke test
    _cuda_smoke_failed = False
    if is_valid and cuda_enabled:
        if progress_callback:
            progress_callback(99, "Verifying CUDA functionality...")
        cuda_works = _verify_cuda_in_venv(VENV_DIR)
        if cuda_works and _cuda_fell_back:
            _cuda_fell_back = False
        elif not cuda_works and not _cuda_fell_back:
            _log(
                "CUDA smoke test failed after install. Keeping CUDA torch installed "
                "for debugging/manual verification instead of auto-reinstalling CPU torch.",
                Qgis.Warning,
            )
            _cuda_smoke_failed = True

    if not is_valid:
        return False, f"Verification failed: {verify_msg}"

    _write_deps_hash()

    if cuda_enabled and not _cuda_fell_back and not _driver_too_old:
        _write_cuda_flag("cuda")
    elif cuda_enabled and _cuda_fell_back:
        _write_cuda_flag("cuda_fallback")
    else:
        _write_cuda_flag("cpu")

    if progress_callback:
        progress_callback(100, "All dependencies installed and verified")

    if _driver_too_old:
        return True, "Virtual environment ready [DRIVER_TOO_OLD]"
    if _cuda_fell_back:
        return True, "Virtual environment ready [CUDA_FALLBACK]"
    if _cuda_smoke_failed:
        return True, "Virtual environment ready [CUDA_VERIFY_FAILED]"
    return True, "Virtual environment ready"
