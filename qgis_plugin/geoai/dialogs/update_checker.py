"""
Update Checker Dialog for GeoAI Plugin

This dialog provides functionality to check for updates from GitHub
and download/install the latest version of the plugin.
"""

import json
import os
import re
import shutil
import tempfile
import threading
import zipfile
from typing import Dict, List, Optional, Tuple
from urllib.error import HTTPError, URLError
from urllib.parse import urlparse
from urllib.request import Request, urlopen

from qgis.PyQt.QtCore import Qt, QThread, QUrl, pyqtSignal
from qgis.PyQt.QtNetwork import QNetworkRequest
from qgis.PyQt.QtWidgets import (
    QDialog,
    QVBoxLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QProgressBar,
    QMessageBox,
    QGroupBox,
    QFormLayout,
    QTextEdit,
)
from qgis.PyQt.QtGui import QFont

try:
    from qgis.core import QgsBlockingNetworkRequest, QgsFeedback
except ImportError:
    QgsBlockingNetworkRequest = None
    QgsFeedback = None

from ..core.python_manager import verify_sha256
from ..core.thread_utils import (
    _LIVE_THREADS,
    connect_native_finished,
    keep_thread_alive,
)

# GitHub URLs for the plugin
GITHUB_REPO = "opengeos/geoai"
GITHUB_BRANCH = "main"
PLUGIN_PATH = "qgis_plugin/geoai"
METADATA_URL = f"https://raw.githubusercontent.com/{GITHUB_REPO}/{GITHUB_BRANCH}/{PLUGIN_PATH}/metadata.txt"
LATEST_RELEASE_API_URL = f"https://api.github.com/repos/{GITHUB_REPO}/releases/latest"
RELEASE_BY_TAG_API_URL_TEMPLATE = (
    f"https://api.github.com/repos/{GITHUB_REPO}/releases/tags/{{tag}}"
)
RELEASE_METADATA_URL_TEMPLATE = f"https://raw.githubusercontent.com/{GITHUB_REPO}/{{tag}}/{PLUGIN_PATH}/metadata.txt"
ZIP_URL = f"https://github.com/{GITHUB_REPO}/archive/refs/heads/{GITHUB_BRANCH}.zip"
DOWNLOAD_TIMEOUT_SECONDS = 60

_keep_thread_alive = keep_thread_alive


def _validate_https_url(url: str) -> str:
    """Ensure update download URLs use HTTPS with a non-empty host."""
    parsed = urlparse(url)
    if parsed.scheme != "https" or not parsed.netloc:
        raise ValueError(f"Refusing non-HTTPS update URL: {url}")
    return url


def _is_valid_tag(tag: str) -> bool:
    """Return True when *tag* is a safe GitHub release tag identifier."""
    return bool(tag and re.fullmatch(r"[0-9A-Za-z._-]+", tag))


def _parse_plugin_version(metadata_text: str) -> Optional[str]:
    """Extract the plugin ``version=`` value from a metadata.txt string."""
    match = re.search(r"^version=(.+)$", metadata_text, re.MULTILINE)
    if match:
        return match.group(1).strip()
    return None


def _is_qgis_network_available() -> bool:
    """Return True when QgsBlockingNetworkRequest is usable (not a test stub)."""
    if QgsBlockingNetworkRequest is None:
        return False
    no_error = getattr(QgsBlockingNetworkRequest, "NoError", None)
    return isinstance(no_error, int)


def _fetch_bytes_via_qgis(
    url: str,
    headers: Optional[Dict[str, str]] = None,
    cancel_event: Optional[threading.Event] = None,
) -> bytes:
    """Fetch HTTPS bytes using QgsBlockingNetworkRequest (respects QGIS proxy)."""
    validated_url = _validate_https_url(url)
    if cancel_event is not None and cancel_event.is_set():
        raise InterruptedError("Download cancelled")

    req = QNetworkRequest(QUrl(validated_url))
    if headers and hasattr(req, "setRawHeader"):
        for key, value in headers.items():
            req.setRawHeader(key.encode("utf-8"), value.encode("utf-8"))
    blocking = QgsBlockingNetworkRequest()

    feedback = None
    watcher_stop = None
    watcher_thread = None
    if cancel_event is not None and QgsFeedback is not None:
        try:
            candidate = QgsFeedback()
            if hasattr(candidate, "cancel"):
                feedback = candidate
        except Exception:
            feedback = None

    if feedback is not None and cancel_event is not None:
        watcher_stop = threading.Event()

        def _watch_cancel():
            while not watcher_stop.is_set():
                if cancel_event.is_set():
                    try:
                        feedback.cancel()
                    except Exception:
                        pass
                    return
                watcher_stop.wait(0.05)

        watcher_thread = threading.Thread(
            target=_watch_cancel,
            name="geoai-update-cancel-watcher",
            daemon=True,
        )
        watcher_thread.start()

    try:
        if feedback is not None:
            try:
                err = blocking.get(req, feedback=feedback)
            except TypeError:
                try:
                    err = blocking.get(req, False, feedback)
                except TypeError:
                    err = blocking.get(req)
        else:
            err = blocking.get(req)
    finally:
        if watcher_stop is not None:
            watcher_stop.set()
        if watcher_thread is not None:
            watcher_thread.join(timeout=1.0)

    if cancel_event is not None and cancel_event.is_set():
        raise InterruptedError("Download cancelled")
    if err != QgsBlockingNetworkRequest.NoError:
        error_msg = (
            blocking.errorMessage() if hasattr(blocking, "errorMessage") else str(err)
        )
        if "404" in error_msg or "Not Found" in error_msg:
            raise HTTPError(validated_url, 404, error_msg, {}, None)
        raise URLError(error_msg)
    reply = blocking.reply()
    content = reply.content()
    if hasattr(content, "data"):
        return bytes(content.data())
    return bytes(content)


def _http_get_bytes(
    url: str,
    timeout: int = 15,
    headers: Optional[Dict[str, str]] = None,
    cancel_event: Optional[threading.Event] = None,
) -> bytes:
    """Fetch HTTPS bytes via QGIS network manager with safe urllib fallback."""
    validated_url = _validate_https_url(url)
    if cancel_event is not None and cancel_event.is_set():
        raise InterruptedError("Download cancelled")
    if _is_qgis_network_available():
        return _fetch_bytes_via_qgis(
            validated_url, headers=headers, cancel_event=cancel_event
        )
    target = Request(validated_url, headers=headers) if headers else validated_url
    # Scheme validated as https:// above.
    with urlopen(target, timeout=timeout) as response:  # nosec B310
        return response.read()


def _fetch_release_info_url(
    url: str,
    timeout: int = 15,
    cancel_event: Optional[threading.Event] = None,
) -> Optional[dict]:
    """Fetch a GitHub release JSON payload from *url*."""
    try:
        raw = _http_get_bytes(
            url,
            timeout=timeout,
            headers={
                "Accept": "application/vnd.github+json",
                "User-Agent": "geoai-qgis-plugin",
            },
            cancel_event=cancel_event,
        )
        data = json.loads(raw.decode("utf-8"))
        return data if isinstance(data, dict) else None
    except InterruptedError:
        raise
    except Exception:
        return None


def _fetch_latest_release_info(
    timeout: int = 15,
    cancel_event: Optional[threading.Event] = None,
) -> Optional[dict]:
    """Fetch the latest GitHub release JSON metadata for the repository."""
    return _fetch_release_info_url(
        LATEST_RELEASE_API_URL, timeout=timeout, cancel_event=cancel_event
    )


def _fetch_release_info_by_tag(
    tag: str,
    timeout: int = 15,
    cancel_event: Optional[threading.Event] = None,
) -> Optional[dict]:
    """Fetch GitHub release JSON metadata for a specific release tag."""
    if not _is_valid_tag(tag):
        return None
    url = RELEASE_BY_TAG_API_URL_TEMPLATE.format(tag=tag)
    return _fetch_release_info_url(url, timeout=timeout, cancel_event=cancel_event)


def _call_release_fetcher(fetcher, *args, timeout: int = 15, cancel_event=None):
    """Invoke a release fetcher while tolerating test doubles without cancel_event."""
    if cancel_event is None:
        return fetcher(*args, timeout=timeout)
    try:
        return fetcher(*args, timeout=timeout, cancel_event=cancel_event)
    except TypeError:
        return fetcher(*args, timeout=timeout)


def _parse_sha256_text(text: str, asset_name: str) -> Optional[str]:
    """Extract a 64-char hex SHA-256 digest from a checksum file."""
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        match = re.match(r"^([0-9a-fA-F]{64})(?:\s+\*?(.+))?$", stripped)
        if match:
            digest, name = match.group(1), match.group(2)
            if name is None or os.path.basename(name.strip()) == asset_name:
                return digest.lower()
    return None


def _resolve_release_assets(
    version: Optional[str] = None,
    release_info: Optional[dict] = None,
    timeout: int = 15,
    cancel_event: Optional[threading.Event] = None,
) -> Tuple[List[str], Dict[str, str]]:
    """Resolve candidate HTTPS release URLs and any published SHA-256 digests.

    Prefers the versioned release ``geoai.zip`` asset from the GitHub Releases
    API over source archives, and never silently falls back to mutable
    ``refs/heads/main.zip``. When ``release_info`` is provided it is used
    verbatim so version check and installation stay pinned to the same release.
    When only ``version`` is provided, matching release tags (``v{version}``
    and ``{version}``) are checked before falling back to the latest release.
    """
    info = release_info
    if info is None and version:
        clean_version = str(version).strip()
        candidate_tags = []
        if _is_valid_tag(clean_version):
            if not clean_version.startswith("v"):
                candidate_tags.append(f"v{clean_version}")
            candidate_tags.append(clean_version)
        for tag in candidate_tags:
            info = _call_release_fetcher(
                _fetch_release_info_by_tag,
                tag,
                timeout=timeout,
                cancel_event=cancel_event,
            )
            if isinstance(info, dict):
                break
    if info is None:
        info = _call_release_fetcher(
            _fetch_latest_release_info,
            timeout=timeout,
            cancel_event=cancel_event,
        )

    urls: List[str] = []
    sha256_by_url: Dict[str, str] = {}

    if isinstance(info, dict):
        assets = info.get("assets") or []
        exact_assets = []
        prefixed_assets = []
        sha_asset_urls: Dict[str, str] = {}

        for asset in assets:
            if not isinstance(asset, dict):
                continue
            name = str(asset.get("name") or "")
            download_url = str(asset.get("browser_download_url") or "")
            if not name or not download_url:
                continue
            try:
                validated = _validate_https_url(download_url)
            except ValueError:
                continue
            if name.endswith(".sha256") or name.endswith(".sha256sum"):
                base = re.sub(r"\.sha256(?:sum)?$", "", name)
                sha_asset_urls[base] = validated
            elif name == "geoai.zip":
                exact_assets.append((name, validated, asset.get("digest")))
            elif name.startswith("geoai-") and name.endswith(".zip"):
                prefixed_assets.append((name, validated, asset.get("digest")))

        for name, validated, digest in exact_assets + prefixed_assets:
            urls.append(validated)
            if isinstance(digest, str) and digest.lower().startswith("sha256:"):
                hex_part = digest.split(":", 1)[1].strip()
                if re.fullmatch(r"[0-9a-fA-F]{64}", hex_part):
                    sha256_by_url[validated] = hex_part.lower()
                    continue
            sha_url = sha_asset_urls.get(name)
            if sha_url:
                try:
                    sha_text = _http_get_bytes(
                        sha_url, timeout=timeout, cancel_event=cancel_event
                    ).decode("utf-8")
                    parsed = _parse_sha256_text(sha_text, name)
                    if parsed:
                        sha256_by_url[validated] = parsed
                except InterruptedError:
                    raise
                except Exception:
                    pass

        tag_name = str(info.get("tag_name") or "").strip()
        if _is_valid_tag(tag_name):
            tag_url = (
                f"https://github.com/{GITHUB_REPO}/archive/refs/tags/{tag_name}.zip"
            )
            if tag_url not in urls:
                urls.append(tag_url)

    return urls, sha256_by_url


def _get_archive_urls(
    version: Optional[str] = None,
    release_info: Optional[dict] = None,
) -> List[str]:
    """Build candidate HTTPS archive URLs from the resolved GitHub release."""
    urls, _ = _resolve_release_assets(version=version, release_info=release_info)
    if not urls:
        raise RuntimeError(
            "Could not locate a published release archive for GeoAI on GitHub."
        )
    return urls


def _download_archive_streaming(
    urls: List[str],
    dest_path: str,
    cancel_event: threading.Event,
    progress_callback=None,
    timeout: int = DOWNLOAD_TIMEOUT_SECONDS,
    expected_sha256: Optional[Dict[str, str]] = None,
) -> str:
    """Download an HTTPS archive to ``dest_path`` with timeout, cancel, and optional SHA-256."""
    last_http_error: Optional[HTTPError] = None
    for idx, candidate in enumerate(urls):
        if cancel_event.is_set():
            raise InterruptedError("Download cancelled")
        validated_url = _validate_https_url(candidate)
        try:
            if _is_qgis_network_available():
                data = _fetch_bytes_via_qgis(validated_url, cancel_event=cancel_event)
                if cancel_event.is_set():
                    raise InterruptedError("Download cancelled")
                with open(dest_path, "wb") as out_file:
                    out_file.write(data)
                if progress_callback is not None:
                    progress_callback(60, "Downloading...")
            else:
                # Scheme validated as https:// above.
                with urlopen(validated_url, timeout=timeout) as response:  # nosec B310
                    total_header = None
                    if hasattr(response, "headers") and response.headers is not None:
                        total_header = response.headers.get("Content-Length")
                    try:
                        total_size = int(total_header) if total_header else 0
                    except (TypeError, ValueError):
                        total_size = 0

                    downloaded = 0
                    with open(dest_path, "wb") as out_file:
                        while True:
                            if cancel_event.is_set():
                                raise InterruptedError("Download cancelled")
                            chunk = response.read(65536)
                            if not chunk:
                                break
                            out_file.write(chunk)
                            downloaded += len(chunk)
                            if progress_callback is not None and total_size > 0:
                                percent = min(int((downloaded / total_size) * 50), 50)
                                progress_callback(10 + percent, "Downloading...")

            if expected_sha256 and validated_url in expected_sha256:
                verify_sha256(dest_path, expected_sha256[validated_url])
            return validated_url
        except HTTPError as exc:
            # Fall back to the next candidate release URL on 404.
            if exc.code == 404 and idx + 1 < len(urls):
                last_http_error = exc
                continue
            raise
    if last_http_error is not None:
        raise last_http_error
    raise RuntimeError("No update archive URL available")


class VersionCheckWorker(QThread):
    """Worker thread for checking the latest released version from GitHub."""

    finished = pyqtSignal(dict)
    error = pyqtSignal(str)

    def __init__(self):
        super().__init__()
        self._cancel_event = threading.Event()

    def cancel(self):
        """Request cooperative cancellation of the version check."""
        self._cancel_event.set()

    def run(self):
        """Fetch plugin metadata from the latest published GitHub release."""
        try:
            if self._cancel_event.is_set():
                return

            release_info = _call_release_fetcher(
                _fetch_latest_release_info,
                timeout=15,
                cancel_event=self._cancel_event,
            )
            if self._cancel_event.is_set():
                return
            if not isinstance(release_info, dict):
                self.error.emit(
                    "Could not locate a published release for GeoAI on GitHub"
                )
                return

            tag_name = str(release_info.get("tag_name") or "").strip()
            if not _is_valid_tag(tag_name):
                self.error.emit("Latest GitHub release is missing a valid release tag")
                return

            metadata_url = RELEASE_METADATA_URL_TEMPLATE.format(tag=tag_name)
            content = _http_get_bytes(
                metadata_url, timeout=15, cancel_event=self._cancel_event
            ).decode("utf-8")

            if self._cancel_event.is_set():
                return

            # Parse version from the release's metadata.txt
            latest_version = _parse_plugin_version(content)
            if not latest_version:
                self.error.emit("Could not parse version from remote release metadata")
                return

            # Parse changelog from metadata.txt, falling back to release notes
            changelog_match = re.search(
                r"^changelog=(.+?)(?=^[a-zA-Z0-9_]+=|\Z)",
                content,
                re.MULTILINE | re.DOTALL,
            )
            changelog = ""
            if changelog_match:
                changelog = changelog_match.group(1).strip()
            elif release_info.get("body"):
                changelog = str(release_info.get("body") or "").strip()

            if not self._cancel_event.is_set():
                self.finished.emit(
                    {
                        "version": latest_version,
                        "changelog": changelog,
                        "metadata": content,
                        "tag_name": tag_name,
                        "release_info": release_info,
                    }
                )

        except InterruptedError:
            return
        except HTTPError as e:
            if not self._cancel_event.is_set():
                self.error.emit(f"HTTP Error: {e.code} - {e.reason}")
        except URLError as e:
            if not self._cancel_event.is_set():
                self.error.emit(f"URL Error: {e.reason}")
        except Exception as e:
            if not self._cancel_event.is_set():
                self.error.emit(f"Error checking for updates: {str(e)}")


class DownloadWorker(QThread):
    """Worker thread for downloading and installing the plugin update."""

    finished = pyqtSignal(str)
    error = pyqtSignal(str)
    progress = pyqtSignal(int, str)

    def __init__(
        self,
        plugin_dir,
        version: Optional[str] = None,
        release_info: Optional[dict] = None,
    ):
        super().__init__()
        self.plugin_dir = plugin_dir
        self.version = version
        self.release_info = release_info
        self._cancel_event = threading.Event()

    def cancel(self):
        """Request cooperative cancellation before filesystem replacement."""
        self._cancel_event.set()

    def run(self):
        """Download and install the resolved plugin release."""
        temp_dir = None
        try:
            # Create temporary directory
            temp_dir = tempfile.mkdtemp(prefix="geoai_update_")
            zip_path = os.path.join(temp_dir, "geoai.zip")

            # Download the zip file with timeout and cooperative cancellation
            self.progress.emit(10, "Downloading plugin from GitHub...")
            urls, sha256_by_url = _resolve_release_assets(
                self.version,
                release_info=self.release_info,
                cancel_event=self._cancel_event,
            )
            if not urls:
                raise RuntimeError(
                    "Could not locate a published release archive for GeoAI on GitHub."
                )
            _download_archive_streaming(
                urls=urls,
                dest_path=zip_path,
                cancel_event=self._cancel_event,
                progress_callback=self.progress.emit,
                timeout=DOWNLOAD_TIMEOUT_SECONDS,
                expected_sha256=sha256_by_url,
            )

            if self._cancel_event.is_set():
                return

            self.progress.emit(60, "Extracting files...")

            # Extract the zip file
            extract_dir = os.path.join(temp_dir, "extracted")
            with zipfile.ZipFile(zip_path, "r") as zip_ref:
                # Secure extraction to prevent zip slip
                for member in zip_ref.namelist():
                    if self._cancel_event.is_set():
                        return
                    member_path = os.path.realpath(os.path.join(extract_dir, member))
                    extract_dir_real = os.path.realpath(extract_dir)
                    if not member_path.startswith(extract_dir_real + os.sep):
                        raise Exception(
                            f"Attempted Path Traversal in Zip File: {member}"
                        )
                zip_ref.extractall(extract_dir)

            if self._cancel_event.is_set():
                return

            self.progress.emit(70, "Locating plugin files...")

            # Find the plugin directory in the extracted files
            # The structure will be: geoai-<ref>/qgis_plugin/geoai/
            extracted_plugin_dir = None
            for root, dirs, files in os.walk(extract_dir):
                if "metadata.txt" in files and "geoai_plugin.py" in files:
                    extracted_plugin_dir = root
                    break

            if not extracted_plugin_dir:
                self.error.emit("Could not find plugin files in downloaded archive")
                return

            # Verify extracted plugin version matches the requested version
            # before replacing files on disk.
            if self.version:
                extracted_meta_path = os.path.join(extracted_plugin_dir, "metadata.txt")
                with open(extracted_meta_path, "r", encoding="utf-8") as mf:
                    extracted_version = _parse_plugin_version(mf.read())
                expected_version = str(self.version).strip()
                if extracted_version != expected_version:
                    self.error.emit(
                        f"Downloaded archive contains plugin version "
                        f"{extracted_version!r}, expected {expected_version!r}. "
                        "Aborting installation."
                    )
                    return

            # Cooperative cancellation gate immediately before replacing files on disk.
            if self._cancel_event.is_set():
                return

            self.progress.emit(80, "Installing update...")

            # Get the parent directory of the current plugin (QGIS plugins folder)
            plugins_folder = os.path.dirname(self.plugin_dir)
            current_plugin_name = os.path.basename(self.plugin_dir)
            target_dir = os.path.join(plugins_folder, current_plugin_name)

            # Backup current plugin (optional - we'll just replace)
            backup_dir = os.path.join(temp_dir, "backup")

            # If target exists, move it to backup
            if os.path.exists(target_dir):
                shutil.move(target_dir, backup_dir)

            try:
                # Copy new plugin files
                shutil.copytree(extracted_plugin_dir, target_dir)
                self.progress.emit(100, "Update complete!")
                self.finished.emit(target_dir)

            except Exception as e:
                # Restore backup if copy fails
                def is_valid_plugin_dir(path):
                    return os.path.exists(
                        os.path.join(path, "metadata.txt")
                    ) and os.path.exists(os.path.join(path, "geoai_plugin.py"))

                if os.path.exists(backup_dir) and is_valid_plugin_dir(backup_dir):
                    if os.path.exists(target_dir):
                        shutil.rmtree(target_dir)
                    shutil.move(backup_dir, target_dir)
                else:
                    # Backup is missing or invalid, cannot restore
                    self.error.emit(
                        "Backup missing or invalid, cannot restore previous plugin version."
                    )
                raise e

        except InterruptedError:
            return
        except HTTPError as e:
            if not self._cancel_event.is_set():
                self.error.emit(f"HTTP Error downloading: {e.code} - {e.reason}")
        except URLError as e:
            if not self._cancel_event.is_set():
                self.error.emit(f"URL Error downloading: {e.reason}")
        except Exception as e:
            if not self._cancel_event.is_set():
                self.error.emit(f"Error installing update: {str(e)}")
        finally:
            # Cleanup temp directory
            if temp_dir and os.path.exists(temp_dir):
                try:
                    shutil.rmtree(temp_dir)
                except OSError:
                    pass


class UpdateCheckerDialog(QDialog):
    """Dialog for checking and installing plugin updates."""

    def __init__(self, plugin_dir, parent=None):
        super().__init__(parent)
        self.plugin_dir = plugin_dir
        self.current_version = self._get_current_version()
        self.latest_version = None
        self.latest_release_info = None
        self.changelog = ""
        self.check_worker = None
        self.download_worker = None

        self.setWindowTitle("GeoAI Plugin Update")
        self.setMinimumWidth(500)
        self.setMinimumHeight(400)

        self._setup_ui()

    def _get_current_version(self):
        """Read the current version from local metadata.txt."""
        metadata_path = os.path.join(self.plugin_dir, "metadata.txt")
        try:
            with open(metadata_path, "r", encoding="utf-8") as f:
                content = f.read()
            version_match = re.search(r"^version=(.+)$", content, re.MULTILINE)
            if version_match:
                return version_match.group(1).strip()
        except (FileNotFoundError, OSError, IOError):
            pass
        return "Unknown"

    def _setup_ui(self):
        """Set up the dialog UI."""
        layout = QVBoxLayout(self)
        layout.setSpacing(15)

        # Header
        header_label = QLabel("GeoAI Plugin Update Checker")
        header_font = QFont()
        header_font.setPointSize(14)
        header_font.setBold(True)
        header_label.setFont(header_font)
        header_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(header_label)

        # Version info group
        version_group = QGroupBox("Version Information")
        version_layout = QFormLayout(version_group)

        self.current_version_label = QLabel(self.current_version)
        self.current_version_label.setStyleSheet("font-weight: bold;")
        version_layout.addRow("Current Version:", self.current_version_label)

        self.latest_version_label = QLabel("Not checked")
        self.latest_version_label.setStyleSheet("color: gray;")
        version_layout.addRow("Latest Version:", self.latest_version_label)

        self.status_label = QLabel(
            "Click 'Check for Updates' to check for new versions"
        )
        self.status_label.setWordWrap(True)
        version_layout.addRow("Status:", self.status_label)

        layout.addWidget(version_group)

        # Changelog group
        changelog_group = QGroupBox("Changelog")
        changelog_layout = QVBoxLayout(changelog_group)

        self.changelog_text = QTextEdit()
        self.changelog_text.setReadOnly(True)
        self.changelog_text.setMaximumHeight(150)
        self.changelog_text.setPlaceholderText(
            "Changelog will appear here after checking for updates..."
        )
        changelog_layout.addWidget(self.changelog_text)

        layout.addWidget(changelog_group)

        # Progress bar
        self.progress_bar = QProgressBar()
        self.progress_bar.setVisible(False)
        layout.addWidget(self.progress_bar)

        # Progress label
        self.progress_label = QLabel("")
        self.progress_label.setVisible(False)
        self.progress_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(self.progress_label)

        # Buttons
        button_layout = QHBoxLayout()

        self.check_btn = QPushButton("Check for Updates")
        self.check_btn.clicked.connect(self.check_for_updates)
        button_layout.addWidget(self.check_btn)

        self.install_btn = QPushButton("Download and Install Update")
        self.install_btn.setEnabled(False)
        self.install_btn.clicked.connect(self.download_and_install)
        button_layout.addWidget(self.install_btn)

        self.close_btn = QPushButton("Close")
        self.close_btn.clicked.connect(self.close)
        button_layout.addWidget(self.close_btn)

        layout.addLayout(button_layout)

        # Info label
        info_label = QLabel(
            "<small>Updates are downloaded from "
            f'<a href="https://github.com/{GITHUB_REPO}">GitHub</a>. '
            "QGIS must be restarted after installing an update.</small>"
        )
        info_label.setWordWrap(True)
        info_label.setOpenExternalLinks(True)
        info_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(info_label)

    def check_for_updates(self):
        """Check for updates from GitHub."""
        self.check_btn.setEnabled(False)
        self.install_btn.setEnabled(False)
        self.status_label.setText("Checking for updates...")
        self.status_label.setStyleSheet("color: blue;")
        self.latest_version_label.setText("Checking...")
        self.latest_version_label.setStyleSheet("color: blue;")

        self.progress_bar.setVisible(True)
        self.progress_bar.setRange(0, 0)  # Indeterminate

        self.check_worker = VersionCheckWorker()
        self.check_worker.finished.connect(self._on_check_finished)
        self.check_worker.error.connect(self._on_check_error)
        self.check_worker.start()

    def _on_check_finished(self, result):
        """Handle successful version check."""
        self.progress_bar.setVisible(False)
        self.check_btn.setEnabled(True)

        self.latest_version = result["version"]
        self.latest_release_info = result.get("release_info")
        self.changelog = result.get("changelog", "")

        self.latest_version_label.setText(self.latest_version)

        # Show changelog
        if self.changelog:
            self.changelog_text.setPlainText(self.changelog)

        # Compare versions
        if self._is_newer_version(self.latest_version, self.current_version):
            self.latest_version_label.setStyleSheet("color: green; font-weight: bold;")
            self.status_label.setText(
                f"A new version ({self.latest_version}) is available! "
                "Click 'Download and Install Update' to update."
            )
            self.status_label.setStyleSheet("color: green;")
            self.install_btn.setEnabled(True)
        elif self.latest_version == self.current_version:
            self.latest_version_label.setStyleSheet("color: green;")
            self.status_label.setText("You are running the latest version!")
            self.status_label.setStyleSheet("color: green;")
        else:
            self.latest_version_label.setStyleSheet("color: orange;")
            self.status_label.setText(
                "Your version appears to be newer than the released version. "
                "You may be running a development build."
            )
            self.status_label.setStyleSheet("color: orange;")

    def _on_check_error(self, error_msg):
        """Handle version check error."""
        self.progress_bar.setVisible(False)
        self.check_btn.setEnabled(True)

        self.latest_version_label.setText("Error")
        self.latest_version_label.setStyleSheet("color: red;")
        self.status_label.setText(f"Error: {error_msg}")
        self.status_label.setStyleSheet("color: red;")

    def _is_newer_version(self, latest, current):
        """Compare version strings to determine if latest is newer than current."""
        try:
            # Parse versions like "0.2.0" into tuples of integers
            def parse_version(v):
                # Remove any non-numeric prefix/suffix and split by dots
                parts = re.findall(r"\d+", v)
                return tuple(int(p) for p in parts)

            latest_parts = parse_version(latest)
            current_parts = parse_version(current)

            return latest_parts > current_parts
        except Exception:
            # Fall back to string comparison
            return latest > current

    def download_and_install(self):
        """Download and install the latest version."""
        # Confirm with user
        reply = QMessageBox.question(
            self,
            "Confirm Update",
            f"This will download and install version {self.latest_version}.\n\n"
            "IMPORTANT: You will need to restart QGIS after the update completes.\n\n"
            "Do you want to continue?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )

        if reply != QMessageBox.StandardButton.Yes:
            return

        self.check_btn.setEnabled(False)
        self.install_btn.setEnabled(False)
        self.close_btn.setEnabled(False)

        self.progress_bar.setVisible(True)
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)

        self.progress_label.setVisible(True)
        self.progress_label.setText("Starting download...")

        self.status_label.setText("Downloading and installing update...")
        self.status_label.setStyleSheet("color: blue;")

        self.download_worker = DownloadWorker(
            self.plugin_dir,
            version=self.latest_version,
            release_info=self.latest_release_info,
        )
        self.download_worker.finished.connect(self._on_download_finished)
        self.download_worker.error.connect(self._on_download_error)
        self.download_worker.progress.connect(self._on_download_progress)
        self.download_worker.start()

    def _on_download_progress(self, percent, message):
        """Update progress bar during download."""
        self.progress_bar.setValue(percent)
        self.progress_label.setText(message)

    def _on_download_finished(self, install_path):
        """Handle successful download and installation."""
        self.progress_bar.setVisible(False)
        self.progress_label.setVisible(False)
        self.close_btn.setEnabled(True)

        self.status_label.setText(
            f"Update installed successfully to:\n{install_path}\n\n"
            "Please restart QGIS to apply the update."
        )
        self.status_label.setStyleSheet("color: green;")

        self.current_version_label.setText(
            f"{self.current_version} → {self.latest_version}"
        )

        QMessageBox.information(
            self,
            "Update Complete",
            f"GeoAI Plugin has been updated to version {self.latest_version}.\n\n"
            "Please restart QGIS to apply the changes.",
        )

    def _on_download_error(self, error_msg):
        """Handle download/installation error."""
        self.progress_bar.setVisible(False)
        self.progress_label.setVisible(False)
        self.check_btn.setEnabled(True)
        self.install_btn.setEnabled(True)
        self.close_btn.setEnabled(True)

        self.status_label.setText(f"Update failed: {error_msg}")
        self.status_label.setStyleSheet("color: red;")

        QMessageBox.critical(
            self,
            "Update Failed",
            f"Failed to update the plugin:\n\n{error_msg}\n\n"
            "You can try again or manually download from GitHub.",
        )

    def closeEvent(self, event):
        """Handle dialog close event with cooperative worker cancellation."""
        if self.download_worker and self.download_worker.isRunning():
            reply = QMessageBox.question(
                self,
                "Download in Progress",
                "A download is in progress. Are you sure you want to cancel?",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No,
            )
            if reply != QMessageBox.StandardButton.Yes:
                event.ignore()
                return
            self.download_worker.cancel()
            if not self.download_worker.wait(5000):
                _keep_thread_alive(self.download_worker)
            self.download_worker = None

        if self.check_worker and self.check_worker.isRunning():
            self.check_worker.cancel()
            if not self.check_worker.wait(5000):
                _keep_thread_alive(self.check_worker)
            self.check_worker = None

        event.accept()
