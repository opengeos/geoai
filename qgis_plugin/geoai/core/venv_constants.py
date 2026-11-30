"""Package specifications, constants, and version/diagnostic helpers for QGIS venv management."""

import os
import re
import sys
from typing import List, Optional, Tuple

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
_INSTALL_LOGIC_VERSION = "16"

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

# Multi-index strategy for uv installs pointing at PyTorch wheel indexes.
# See https://github.com/opengeos/geoai/issues/829.
_UV_MULTI_INDEX_STRATEGY = ("--index-strategy", "unsafe-best-match")

_OPENMP_RUNTIME_NAMES = ("libomp.dylib", "libiomp5.dylib", "libgomp.1.dylib")

_ALLOW_INSECURE_TLS_ENV = "GEOAI_ALLOW_INSECURE_TLS"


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
        "venv_constants.py, or relax exact pins when upstream packages do not "
        "publish wheels for this Python/platform combination."
    )
    if output:
        lines.append("Resolver output: {}".format(output.strip()[:1200]))
    return "\n".join(lines)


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
    """Check whether a version satisfies a requirement specifier.

    Supports comma-separated comparison clauses using ``>=``, ``<=``, ``==``,
    ``!=``, ``>``, and ``<``. Unsupported operators fail closed (return False).

    Args:
        version: Installed version string.
        spec: Requirement specifier (e.g. ``>=2.1.0``, ``<2.0``,
            ``>=1.0.0,<2.0.0``).

    Returns:
        True if the version satisfies every clause in the specifier.
    """
    spec = (spec or "").strip()
    if not spec:
        return True
    for raw_clause in spec.split(","):
        clause = raw_clause.strip()
        if not clause:
            return False
        matched = False
        for op, predicate in (
            (">=", lambda c: c >= 0),
            ("<=", lambda c: c <= 0),
            ("==", lambda c: c == 0),
            ("!=", lambda c: c != 0),
            (">", lambda c: c > 0),
            ("<", lambda c: c < 0),
        ):
            if clause.startswith(op):
                target = clause[len(op) :].strip()
                if not target or target[0] in "=<>!~":
                    return False
                if not predicate(_compare_versions(version, target)):
                    return False
                matched = True
                break
        if not matched:
            return False
    return True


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
