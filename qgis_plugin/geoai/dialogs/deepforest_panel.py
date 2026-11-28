"""
DeepForest Dock Widget for GeoAI Plugin

This dock widget provides an interface for tree crown detection and forest analysis
using the DeepForest library with pretrained models for various detection tasks.
"""

import os
import json
import tempfile
import threading

from qgis.PyQt.QtCore import Qt, QCoreApplication
from qgis.PyQt.QtWidgets import (
    QDockWidget,
    QWidget,
    QVBoxLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QLineEdit,
    QComboBox,
    QSpinBox,
    QDoubleSpinBox,
    QCheckBox,
    QGroupBox,
    QFileDialog,
    QMessageBox,
    QProgressBar,
    QTabWidget,
    QTextEdit,
    QScrollArea,
)
from qgis.core import (
    QgsFillSymbol,
    QgsProject,
    QgsRasterFileWriter,
    QgsRasterLayer,
    QgsRasterPipe,
    QgsVectorLayer,
    Qgis,
    QgsMessageLog,
)

from qgis.PyQt.QtCore import QThread, pyqtSignal

from ..core.lazy_torch import import_torch, loaded_torch
from ..core.processing_monitor import get_processing_monitor
from .processing_monitor import cancel_monitored_worker, monitor_qthread_worker

# ---------------------------------------------------------------------------
# Lightweight DataFrame-like wrappers for when pandas is unavailable
# ---------------------------------------------------------------------------


class _ColumnSeries:
    """Lightweight series for a single column of data."""

    def __init__(self, values):
        self._values = values

    def min(self):
        """Return the minimum value."""
        return min(self._values) if self._values else None

    def max(self):
        """Return the maximum value."""
        return max(self._values) if self._values else None

    def unique(self):
        """Return unique values preserving order."""
        return list(dict.fromkeys(self._values))

    def value_counts(self):
        """Return a Counter mapping values to their counts."""
        from collections import Counter

        return Counter(self._values)

    def __iter__(self):
        return iter(self._values)

    def __ge__(self, other):
        return [v >= other for v in self._values]


class _RecordRow:
    """Single row with attribute access and an ``index`` property."""

    def __init__(self, data):
        self._data = data

    def __getattr__(self, name):
        if name.startswith("_"):
            raise AttributeError(name)
        try:
            return self._data[name]
        except KeyError:
            raise AttributeError(name)

    @property
    def index(self):
        """Return column names for this row."""
        return list(self._data.keys())

    def __contains__(self, key):
        return key in self._data


class _RecordsFrame:
    """Minimal DataFrame-like wrapper over a list of dicts.

    Provides the subset of the pandas DataFrame API used by the DeepForest
    panel so that subprocess predictions can be displayed even when pandas is
    not installed in the host QGIS environment.
    """

    def __init__(self, records, columns=None):
        self._records = list(records)
        self.columns = (
            list(columns)
            if columns
            else (list(self._records[0].keys()) if self._records else [])
        )

    @property
    def empty(self):
        """Return True when the frame contains no rows."""
        return len(self._records) == 0

    def __len__(self):
        return len(self._records)

    def __getattr__(self, name):
        if name.startswith("_") or name in ("columns", "empty"):
            raise AttributeError(name)
        if name in self.columns:
            return _ColumnSeries([r.get(name) for r in self._records])
        raise AttributeError(name)

    def __getitem__(self, key):
        if isinstance(key, list):
            filtered = [r for r, keep in zip(self._records, key) if keep]
            return _RecordsFrame(filtered, self.columns)
        raise KeyError(key)

    def iterrows(self):
        """Yield ``(index, row)`` pairs."""
        for i, rec in enumerate(self._records):
            yield i, _RecordRow(rec)


# ---------------------------------------------------------------------------


def _get_gpu_memory_mb() -> int:
    """Return total GPU VRAM in MB, or 0 if no GPU is available.

    Uses PyTorch only if it is already loaded; otherwise asks nvidia-smi, so
    opening the panel never imports PyTorch into QGIS.
    """
    torch = loaded_torch()
    if torch is not None:
        try:
            if torch.cuda.is_available() and torch.cuda.device_count() > 0:
                props = torch.cuda.get_device_properties(0)
                return props.total_memory // (1024 * 1024)
        except Exception:
            pass
    # Fallback: try nvidia-smi via venv_manager (works even without torch,
    # e.g. on Windows where PyTorch DLLs conflict with the QGIS process).
    try:
        from ..core.venv_manager import detect_nvidia_gpu

        has_gpu, info = detect_nvidia_gpu()
        if has_gpu:
            return info.get("memory_mb", 0)
    except Exception:
        pass
    return 0


def _adaptive_tile_defaults(vram_mb: int) -> tuple:
    """Return (batch_size, dataloader_strategy) for the given VRAM.

    Returns:
        Tuple of (batch_size, dataloader_strategy_name).
    """
    if vram_mb <= 0:
        # No GPU detected — CPU path; use memory-safe defaults.
        return 1, "window"
    if vram_mb <= 8192:  # <=8 GB
        return 1, "window"
    if vram_mb <= 12288:  # 8-12 GB
        return 2, "single"
    return 4, "batch"  # >=12 GB


def _use_deepforest_subprocess() -> bool:
    """Decide whether to run DeepForest in the managed venv subprocess.

    Running DeepForest inside QGIS imports PyTorch into the QGIS process. On
    Windows that hits DLL conflicts; with conda-forge QGIS on macOS it loads a
    second libomp next to conda's and aborts QGIS ("OMP: Error #15"); and on
    every platform the venv's NumPy-2-era stack can clash with the NumPy QGIS
    already imported (as for SamGeo, issues #688 and #854).

    Windows always uses the subprocess. Elsewhere it is used whenever the
    managed venv exists. Without one, DeepForest can only come from the
    interpreter running QGIS, so the in-process path stays available for
    users who launch QGIS from an environment that already provides it.

    Returns:
        True if model loading and prediction should run in a subprocess.
    """
    if os.name == "nt":
        return True

    from ..core.venv_manager import venv_exists

    return venv_exists()


def _empty_detection_guidance(mode: str) -> str:
    """Return guidance for predictions that complete without detections."""
    if mode == "Single Image":
        return (
            "No detections found. For high-resolution or very large imagery, "
            "try Large Tile mode so DeepForest evaluates smaller patches. "
            "You can also lower the score threshold or choose a model that "
            "matches the object type and image scale."
        )

    return (
        "No detections found. Try lowering the score threshold, increasing "
        "patch overlap, or choosing a model that matches the object type and "
        "image scale."
    )


_LARGE_IMAGE_SIDE_PIXELS = 4096
_LARGE_IMAGE_TOTAL_PIXELS = 16_000_000


def _read_dimension(obj, attr: str):
    value = getattr(obj, attr, None)
    if callable(value):
        value = value()
    if value is None:
        return None
    return int(value)


def _raster_layer_dimensions(layer):
    """Return raster layer dimensions as (width, height), when available."""
    provider = None
    try:
        provider = layer.dataProvider()
    except Exception:
        provider = None

    for source, width_attr, height_attr in (
        (provider, "xSize", "ySize"),
        (layer, "width", "height"),
    ):
        if source is None:
            continue
        try:
            width = _read_dimension(source, width_attr)
            height = _read_dimension(source, height_attr)
        except (TypeError, ValueError):
            continue
        if width and height:
            return width, height

    return None


def _is_large_image(width: int, height: int) -> bool:
    """Return True when an image is large enough to prefer tiled prediction."""
    if width <= 0 or height <= 0:
        return False
    return (
        max(width, height) >= _LARGE_IMAGE_SIDE_PIXELS
        or width * height >= _LARGE_IMAGE_TOTAL_PIXELS
    )


def _large_image_recommendation(dimensions, mode: str):
    """Return a tiled-prediction recommendation for large imagery."""
    if not dimensions:
        return None

    width, height = dimensions
    if not _is_large_image(width, height):
        return None

    size = f"{width} x {height} px"
    if mode == "Large Tile":
        return f"Large image detected ({size}). Large Tile mode is active."

    return (
        f"Large image detected ({size}). Large Tile mode is recommended for "
        "high-resolution imagery."
    )


_LIVE_THREADS = set()


def _keep_thread_alive(thread: QThread) -> None:
    """Detach a still-running QThread and hold a reference until it exits."""
    for sig_name in ("finished", "error", "progress"):
        sig = getattr(thread, sig_name, None)
        if sig is not None:
            try:
                sig.disconnect()
            except (TypeError, RuntimeError):
                pass

    def _drop(*_args):
        _LIVE_THREADS.discard(thread)

    _LIVE_THREADS.add(thread)
    if isinstance(thread, QThread):
        QThread.finished.__get__(thread, QThread).connect(_drop)
    else:
        for sig_name in ("finished", "error"):
            sig = getattr(thread, sig_name, None)
            if sig is not None:
                sig.connect(_drop)
    if not thread.isRunning():
        _LIVE_THREADS.discard(thread)


def _retire_client_in_background(client, wait_worker=None) -> None:
    """Close a superseded or busy client off the Qt GUI thread."""

    def _close():
        if wait_worker is not None:
            try:
                wait_worker.wait()
            except Exception:
                pass
        try:
            client.close()
        except Exception:
            pass

    threading.Thread(target=_close, daemon=True).start()


def _active_project_layer_paths() -> set:
    """Return normalized real file paths backing layers in the active project."""
    paths = set()
    try:
        layers = QgsProject.instance().mapLayers().values()
    except Exception:
        return paths
    for layer in layers:
        try:
            source = layer.source()
        except Exception:
            continue
        if not isinstance(source, str) or not source:
            continue
        file_path = source.split("|", 1)[0]
        if file_path:
            paths.add(os.path.normcase(os.path.realpath(file_path)))
    return paths


def _get_image_dimensions(image_path: str):
    """Read (width, height, bands) via rasterio with a PIL fallback."""
    try:
        import rasterio

        with rasterio.open(image_path) as src:
            return int(src.width), int(src.height), int(src.count)
    except Exception:
        pass

    from PIL import Image

    with Image.open(image_path) as img:
        width, height = img.size
        depth = len(img.getbands())
        return int(width), int(height), int(depth)


class DeepForestModelLoadWorker(QThread):
    """Worker thread for loading DeepForest model."""

    finished = pyqtSignal(object, str)  # Emits (model, model_name)
    error = pyqtSignal(str)
    progress = pyqtSignal(str)

    def __init__(
        self,
        model_name: str,
        revision: str,
        device: str,
        use_subprocess: bool = None,
    ):
        """Create the loader.

        Args:
            model_name: DeepForest model name on Hugging Face.
            revision: Model revision.
            device: ``"auto"``, ``"cuda"`` or ``"cpu"``.
            use_subprocess: Whether to load the model in the venv subprocess.
                Pass the decision the panel already made so the two cannot
                disagree; None decides here.
        """
        super().__init__()
        self.model_name = model_name
        self.revision = revision
        self.device = device
        if use_subprocess is None:
            use_subprocess = _use_deepforest_subprocess()
        self.use_subprocess = use_subprocess
        self._client = None
        self._abort_lock = threading.Lock()
        self._aborted = False

    def abort(self):
        """Record cancellation and abort any active subprocess load without locking."""
        with self._abort_lock:
            self._aborted = True
            client = self._client
        if client is not None and hasattr(client, "abort"):
            try:
                client.abort()
            except Exception:
                pass

    def _is_aborted(self) -> bool:
        with self._abort_lock:
            return self._aborted

    def run(self):
        """Load the DeepForest model in background."""
        try:
            if self._is_aborted():
                return
            if self.use_subprocess:
                self.progress.emit("Starting DeepForest subprocess worker...")
                from ..core.deepforest_subprocess import DeepForestSubprocessClient

                model = DeepForestSubprocessClient(
                    model_name=self.model_name,
                    revision=self.revision,
                    device=self.device,
                )
                with self._abort_lock:
                    if self._aborted:
                        return
                    self._client = model
                model.initialize()
                if self._is_aborted():
                    try:
                        model.close()
                    except Exception:
                        pass
                    return
                self.finished.emit(model, getattr(model, "model_name", self.model_name))
                return

            # Prevent PyTorch Lightning distributed process spawning inside QGIS
            os.environ["WORLD_SIZE"] = "1"
            os.environ["RANK"] = "0"
            os.environ["LOCAL_RANK"] = "0"
            os.environ["MASTER_ADDR"] = "127.0.0.1"
            os.environ["MASTER_PORT"] = "12355"
            # In-process path: DeepForest imports PyTorch next anyway.
            torch, _torch_error = import_torch()
            if torch is not None:
                torch.set_float32_matmul_precision("medium")
                if (
                    torch.cuda.is_available()
                    and "CUDA_VISIBLE_DEVICES" not in os.environ
                ):
                    os.environ["CUDA_VISIBLE_DEVICES"] = "0"

            self.progress.emit("Importing DeepForest...")
            from deepforest import main

            self.progress.emit("Initializing DeepForest model...")
            model = main.deepforest()

            self.progress.emit(f"Loading pretrained model: {self.model_name}...")
            model.load_model(model_name=self.model_name, revision=self.revision)

            # Move to appropriate device if CUDA is available and requested
            if self.device and self.device != "auto":
                if (
                    self.device == "cuda"
                    and torch is not None
                    and torch.cuda.is_available()
                ):
                    try:
                        model.model.to("cuda")
                    except Exception as e:
                        self.progress.emit(
                            f"Warning: Could not move model to CUDA: {e}"
                        )
                elif self.device == "cpu":
                    try:
                        model.model.to("cpu")
                    except Exception:
                        pass  # CPU is default

            if self._is_aborted():
                if hasattr(model, "close") and callable(getattr(model, "close")):
                    try:
                        model.close()
                    except Exception:
                        pass
                return
            self.finished.emit(model, self.model_name)

        except Exception as e:
            if self._is_aborted():
                client = self._client
                if client is not None and hasattr(client, "close"):
                    try:
                        client.close()
                    except Exception:
                        pass
                return
            self.error.emit(str(e))


class DeepForestPredictWorker(QThread):
    """Worker thread for running DeepForest predictions."""

    finished = pyqtSignal(object, str)  # Emits (result_df, mode)
    error = pyqtSignal(str)
    progress = pyqtSignal(str)

    def __init__(
        self,
        model,
        image_path: str,
        mode: str,
        patch_size: int = 400,
        patch_overlap: float = 0.25,
        iou_threshold: float = 0.15,
        dataloader_strategy: str = "batch",
        score_threshold: float = 0.3,
        batch_size: int = 4,
    ):
        super().__init__()
        self.model = model
        self.image_path = image_path
        self.mode = mode
        self.patch_size = patch_size
        self.patch_overlap = patch_overlap
        self.iou_threshold = iou_threshold
        self.dataloader_strategy = dataloader_strategy
        self.score_threshold = score_threshold
        self.batch_size = batch_size
        self._cancel_event = threading.Event()

    def cancel(self):
        """Request cooperative cancellation and abort a subprocess model if active."""
        self._cancel_event.set()
        if self.model is not None and hasattr(self.model, "abort"):
            try:
                self.model.abort()
            except Exception:
                pass

    def run(self):
        """Run prediction in background."""
        try:
            if self._cancel_event.is_set():
                return
            if hasattr(self.model, "predict_subprocess") and callable(
                getattr(self.model, "predict_subprocess")
            ):
                self.progress.emit("Running prediction in DeepForest subprocess...")
                payload = self.model.predict_subprocess(
                    image_path=self.image_path,
                    mode=self.mode,
                    patch_size=self.patch_size,
                    patch_overlap=self.patch_overlap,
                    iou_threshold=self.iou_threshold,
                    dataloader_strategy=self.dataloader_strategy,
                    score_threshold=self.score_threshold,
                    batch_size=self.batch_size,
                )
                if self._cancel_event.is_set():
                    return
                pred_mode = payload.get("pred_mode", "single")
                preds_payload = payload.get("predictions") or {}
                records = preds_payload.get("records") or []
                columns = preds_payload.get("columns") or []
                try:
                    import pandas as pd

                    if records:
                        result = pd.DataFrame.from_records(records)
                        # Preserve stable column order from worker when possible.
                        if columns:
                            ordered = [c for c in columns if c in result.columns]
                            extra = [c for c in result.columns if c not in ordered]
                            result = result[ordered + extra]
                    else:
                        result = pd.DataFrame(columns=columns)
                except Exception:
                    # Fallback: use lightweight wrapper when pandas is
                    # unavailable so predictions can still be displayed.
                    result = _RecordsFrame(records, columns)

                if not self._cancel_event.is_set():
                    self.finished.emit(result, pred_mode)
                return

            from PIL import Image

            Image.MAX_IMAGE_PIXELS = None

            # Prevent PyTorch Lightning distributed process spawning
            os.environ["WORLD_SIZE"] = "1"
            os.environ["RANK"] = "0"
            os.environ["LOCAL_RANK"] = "0"
            os.environ["MASTER_ADDR"] = "127.0.0.1"
            os.environ["MASTER_PORT"] = "12355"
            os.environ["PL_TORCH_DISTRIBUTED_BACKEND"] = "gloo"
            os.environ["PL_TRAINER_STRATEGY"] = "auto"
            os.environ["PL_ACCELERATOR"] = "gpu"
            torch = loaded_torch()  # Loaded with the in-process model
            if torch is not None:
                torch.set_float32_matmul_precision("medium")
                if (
                    torch.cuda.is_available()
                    and "CUDA_VISIBLE_DEVICES" not in os.environ
                ):
                    os.environ["CUDA_VISIBLE_DEVICES"] = "0"

            # Configure model for optimal performance inside QGIS.
            # Force single-device to prevent Lightning DDP hangs.
            self.model.config["workers"] = 0
            self.model.config["batch_size"] = self.batch_size
            self.model.config["devices"] = 1
            self.model.config["accelerator"] = (
                "gpu" if (torch is not None and torch.cuda.is_available()) else "cpu"
            )

            # Pre-create the trainer with explicit safe settings so that
            # predict_tile does not re-initialize Lightning with DDP.
            self.progress.emit("Initializing prediction engine...")
            try:
                self.model.create_trainer(
                    accelerator=self.model.config["accelerator"],
                    devices=1,
                )
            except Exception:
                pass  # Fall back to predict_tile's internal trainer creation

            # Check if image has an alpha channel and strip it if needed.
            # DeepForest expects 3-channel RGB input.
            image_path = self.image_path
            temp_rgb_path = None
            try:
                try:
                    import rasterio

                    with rasterio.open(image_path) as src:
                        if src.count >= 4:
                            self.progress.emit(
                                "Stripping alpha channel (converting to 3-band RGB)..."
                            )
                            profile = src.profile.copy()
                            profile.update(count=3)
                            with tempfile.NamedTemporaryFile(
                                suffix=".tif", prefix="deepforest_rgb_", delete=False
                            ) as tmp:
                                temp_rgb_path = tmp.name
                            with rasterio.open(temp_rgb_path, "w", **profile) as dst:
                                for band in range(1, 4):
                                    dst.write(src.read(band), band)
                            image_path = temp_rgb_path
                except Exception:
                    if temp_rgb_path and os.path.exists(temp_rgb_path):
                        try:
                            os.remove(temp_rgb_path)
                        except OSError:
                            pass
                        temp_rgb_path = None
                    # If rasterio check fails, try with original image

                if self.mode == "Single Image":
                    self.progress.emit("Running prediction on single image...")
                    result = self._predict_image_on_cpu(image_path)
                    pred_mode = "single"
                else:
                    # Estimate number of patches for progress info
                    try:
                        w, h, _ = _get_image_dimensions(image_path)
                        stride = int(self.patch_size * (1 - self.patch_overlap))
                        n_cols = max(1, (w - self.patch_size) // stride + 1)
                        n_rows = max(1, (h - self.patch_size) // stride + 1)
                        n_patches = n_cols * n_rows
                        self.progress.emit(
                            f"Processing ~{n_patches} patches "
                            f"({w}x{h} image, patch={self.patch_size}, "
                            f"batch={self.batch_size})..."
                        )
                    except Exception:
                        self.progress.emit(
                            f"Running prediction on large tile "
                            f"(patch_size={self.patch_size})..."
                        )

                    result = self._predict_tile_with_oom_retry(image_path)
                    pred_mode = "tile"
            finally:
                # Always clean up temporary RGB file even on error
                if temp_rgb_path and os.path.exists(temp_rgb_path):
                    try:
                        os.remove(temp_rgb_path)
                    except Exception:
                        pass  # Best-effort cleanup

            # Apply score threshold filter
            if (
                self.score_threshold > 0
                and result is not None
                and not result.empty
                and "score" in result.columns
            ):
                result = result[result.score >= self.score_threshold]

            if not self._cancel_event.is_set():
                self.finished.emit(result, pred_mode)

        except Exception as e:
            if not self._cancel_event.is_set():
                self.error.emit(str(e))

    def _predict_image_on_cpu(self, image_path: str):
        """Run ``predict_image`` with the model temporarily on CPU.

        Workaround for an upstream DeepForest bug: ``_predict_image_`` builds
        the input tensor on CPU and never moves it to the model's device, so a
        model on CUDA crashes with "Input type (torch.FloatTensor) and weight
        type (torch.cuda.FloatTensor)". Single image inference is cheap, so we
        move the model to CPU for the call and restore the original device
        afterward. See https://github.com/opengeos/geoai/issues/742.
        """
        original_device = None
        try:
            original_device = next(self.model.model.parameters()).device
        except Exception:
            pass

        moved = False
        if original_device is not None and original_device.type != "cpu":
            try:
                self.model.model.to("cpu")
                moved = True
            except Exception as exc:
                # Surface the underlying reason; predict_image would otherwise
                # crash next with the original device-mismatch error.
                QgsMessageLog.logMessage(
                    f"DeepForest: could not move model to CPU for "
                    f"predict_image ({exc}); leaving model on "
                    f"{original_device}.",
                    "GeoAI - Tree Segmentation",
                    Qgis.Warning,
                )

        try:
            return self.model.predict_image(path=image_path)
        finally:
            if moved:
                try:
                    self.model.model.to(original_device)
                except Exception as exc:
                    # Restore failed: the model is now stuck on CPU, which
                    # silently downgrades subsequent CUDA predictions.
                    QgsMessageLog.logMessage(
                        f"DeepForest: could not restore model to "
                        f"{original_device} after predict_image ({exc}); "
                        f"model remains on CPU.",
                        "GeoAI - Tree Segmentation",
                        Qgis.Warning,
                    )

    @staticmethod
    def _is_cuda_oom(exc: Exception) -> bool:
        """Check whether *exc* is a CUDA out-of-memory error."""
        torch = loaded_torch()
        if torch is not None:
            oom_cls = getattr(torch.cuda, "OutOfMemoryError", None)
            if oom_cls is not None and isinstance(exc, oom_cls):
                return True
            # String fallback: only match when CUDA is actually in use to
            # avoid misclassifying CPU OOM or raster I/O errors.
            if torch.cuda.is_available():
                msg = str(exc).lower()
                if "out of memory" in msg and ("cuda" in msg or "cublas" in msg):
                    return True
        return False

    def _predict_tile_with_oom_retry(self, image_path: str):
        """Run predict_tile with automatic OOM recovery.

        On CUDA OOM the method clears the GPU cache, reduces batch_size,
        switches to the 'window' dataloader strategy, and retries.  If the
        retry still OOMs it falls back to CPU inference.  Model config is
        always restored after retries so future predictions are not affected.
        """
        tile_kwargs = dict(
            path=image_path,
            patch_size=self.patch_size,
            patch_overlap=self.patch_overlap,
            iou_threshold=self.iou_threshold,
        )

        # Snapshot config so we can restore it after retries.
        orig_batch = self.model.config.get("batch_size")
        orig_accel = self.model.config.get("accelerator")

        try:
            return self.model.predict_tile(
                **tile_kwargs,
                dataloader_strategy=self.dataloader_strategy,
            )
        except RuntimeError as exc:
            if not self._is_cuda_oom(exc):
                raise

        # --- Retry 1: reduce batch, switch to window strategy ---------------
        torch = loaded_torch()
        if torch is not None:
            try:
                torch.cuda.empty_cache()
            except Exception:
                pass
        reduced_batch = max(1, self.batch_size // 2)
        self.progress.emit(
            f"GPU out of memory \u2014 retrying with batch_size={reduced_batch}, "
            f"strategy=window..."
        )
        self.model.config["batch_size"] = reduced_batch
        try:
            self.model.create_trainer(
                accelerator=self.model.config.get("accelerator", "gpu"),
                devices=1,
            )
        except Exception:
            pass
        try:
            return self.model.predict_tile(**tile_kwargs, dataloader_strategy="window")
        except RuntimeError as exc2:
            if not self._is_cuda_oom(exc2):
                raise
        finally:
            self.model.config["batch_size"] = orig_batch

        # --- Retry 2: fall back to CPU --------------------------------------
        torch = loaded_torch()
        if torch is not None:
            try:
                torch.cuda.empty_cache()
            except Exception:
                pass
        self.progress.emit("GPU retry failed \u2014 falling back to CPU inference...")
        self.model.config["accelerator"] = "cpu"
        self.model.config["batch_size"] = 1
        try:
            self.model.model.to("cpu")
        except Exception:
            pass
        try:
            self.model.create_trainer(accelerator="cpu", devices=1)
        except Exception:
            pass
        try:
            return self.model.predict_tile(**tile_kwargs, dataloader_strategy="window")
        except Exception as cpu_exc:
            raise RuntimeError(
                f"DeepForest prediction failed on GPU and CPU fallback: {cpu_exc}"
            ) from cpu_exc
        finally:
            # Restore original config so future predictions are unaffected.
            self.model.config["batch_size"] = orig_batch
            self.model.config["accelerator"] = orig_accel
            if orig_accel != "cpu":
                try:
                    self.model.model.to(orig_accel.replace("gpu", "cuda"))
                except Exception:
                    pass
                try:
                    self.model.create_trainer(accelerator=orig_accel, devices=1)
                except Exception:
                    pass


class DeepForestDockWidget(QDockWidget):
    """Dock widget for DeepForest tree detection operations."""

    def __init__(self, iface, parent=None):
        """Initialize the DeepForest dock widget.

        Args:
            iface: The QGIS interface instance.
            parent: Parent widget.
        """
        super().__init__("Tree Segmentation", parent)
        self.iface = iface
        self.canvas = iface.mapCanvas()
        self.setAllowedAreas(
            Qt.DockWidgetArea.LeftDockWidgetArea | Qt.DockWidgetArea.RightDockWidgetArea
        )

        # DeepForest model instance
        self.deepforest = None
        self.current_layer = None
        self.current_image_path = None
        self.current_image_dimensions = None

        # Store predictions and mode
        self.predictions = None
        self.prediction_mode = None  # "single" or "tile"

        # Track temporary files for cleanup
        self._temp_files = []

        # Workers
        self.model_load_worker = None
        self.predict_worker = None
        self._processing_monitor = get_processing_monitor()

        # GPU VRAM and adaptive defaults
        self._gpu_vram_mb = _get_gpu_memory_mb()
        self._user_modified_tile_settings = False

        self._setup_ui()

    def _setup_ui(self):
        """Set up the user interface."""
        # Main widget with scroll area
        scroll_area = QScrollArea()
        scroll_area.setWidgetResizable(True)
        scroll_area.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)

        main_widget = QWidget()
        main_layout = QVBoxLayout()
        main_widget.setLayout(main_layout)

        # Header with link to DeepForest repo
        header_label = QLabel(
            "<b>Tree Segmentation</b> — "
            '<a href="https://github.com/weecology/DeepForest">DeepForest</a>'
        )
        header_label.setOpenExternalLinks(True)
        main_layout.addWidget(header_label)

        # Tab widget for different modes
        self.tab_widget = QTabWidget()

        # === Model Settings Tab ===
        model_tab = self._create_model_tab()
        self.tab_widget.addTab(model_tab, "Model")

        # === Predict Tab ===
        predict_tab = self._create_predict_tab()
        self.tab_widget.addTab(predict_tab, "Predict")

        # === Output Tab ===
        output_tab = self._create_output_tab()
        self.tab_widget.addTab(output_tab, "Output")

        # Add tab widget to main layout
        main_layout.addWidget(self.tab_widget)

        # Progress bar
        self.progress_bar = QProgressBar()
        self.progress_bar.setVisible(False)
        main_layout.addWidget(self.progress_bar)

        scroll_area.setWidget(main_widget)
        self.setWidget(scroll_area)

    def _create_model_tab(self):
        """Create the model settings tab."""
        model_tab = QWidget()
        model_layout = QVBoxLayout()
        model_tab.setLayout(model_layout)

        # Model selection
        model_group = QGroupBox("Model Settings")
        model_layout_inner = QVBoxLayout()

        # Model selection dropdown
        model_row = QHBoxLayout()
        model_row.addWidget(QLabel("Model:"))
        self.model_combo = QComboBox()
        self.model_combo.addItems(
            [
                "weecology/deepforest-tree",
                "weecology/deepforest-bird",
                "weecology/deepforest-livestock",
                "weecology/everglades-nest-detection",
                "weecology/cropmodel-deadtrees",
            ]
        )
        model_row.addWidget(self.model_combo)
        model_layout_inner.addLayout(model_row)

        # Model revision
        revision_row = QHBoxLayout()
        revision_row.addWidget(QLabel("Revision:"))
        self.revision_edit = QLineEdit()
        self.revision_edit.setText("main")
        revision_row.addWidget(self.revision_edit)
        model_layout_inner.addLayout(revision_row)

        # Device selection
        device_row = QHBoxLayout()
        device_row.addWidget(QLabel("Device:"))
        self.device_combo = QComboBox()
        self.device_combo.addItems(["auto", "cuda", "cpu"])
        device_row.addWidget(self.device_combo)
        model_layout_inner.addLayout(device_row)

        # Load model button
        self.load_model_btn = QPushButton("Load Model")
        self.load_model_btn.clicked.connect(self.load_model)
        model_layout_inner.addWidget(self.load_model_btn)

        # Model status
        self.model_status = QLabel("Model: Not loaded")
        self.model_status.setStyleSheet("color: gray;")
        model_layout_inner.addWidget(self.model_status)

        model_group.setLayout(model_layout_inner)
        model_layout.addWidget(model_group)

        # Input Layer section
        layer_group = QGroupBox("Input Layer")
        layer_layout = QVBoxLayout()

        # Layer selection
        layer_row = QHBoxLayout()
        self.layer_combo = QComboBox()
        self.refresh_layers()
        layer_row.addWidget(self.layer_combo)

        refresh_btn = QPushButton("↻")
        refresh_btn.setMaximumWidth(30)
        refresh_btn.clicked.connect(self.refresh_layers)
        layer_row.addWidget(refresh_btn)
        layer_layout.addLayout(layer_row)

        self.set_layer_btn = QPushButton("Set Image from Layer")
        self.set_layer_btn.clicked.connect(self.set_image_from_layer)
        layer_layout.addWidget(self.set_layer_btn)

        # Or load from file
        file_row = QHBoxLayout()
        self.image_path_edit = QLineEdit()
        self.image_path_edit.setPlaceholderText("Or select image file...")
        file_row.addWidget(self.image_path_edit)

        browse_btn = QPushButton("...")
        browse_btn.setMaximumWidth(30)
        browse_btn.clicked.connect(self.browse_image)
        file_row.addWidget(browse_btn)
        layer_layout.addLayout(file_row)

        self.set_file_btn = QPushButton("Set Image from File")
        self.set_file_btn.clicked.connect(self.set_image_from_file)
        layer_layout.addWidget(self.set_file_btn)

        self.image_status = QLabel("Image: Not set")
        self.image_status.setStyleSheet("color: gray;")
        layer_layout.addWidget(self.image_status)

        self.image_recommendation_label = QLabel("")
        self.image_recommendation_label.setWordWrap(True)
        self.image_recommendation_label.setVisible(False)
        layer_layout.addWidget(self.image_recommendation_label)

        layer_group.setLayout(layer_layout)
        model_layout.addWidget(layer_group)

        model_layout.addStretch()
        return model_tab

    def _create_predict_tab(self):
        """Create the prediction tab."""
        predict_tab = QWidget()
        predict_layout = QVBoxLayout()
        predict_tab.setLayout(predict_layout)

        # Prediction mode
        mode_group = QGroupBox("Prediction Mode")
        mode_layout = QVBoxLayout()

        mode_row = QHBoxLayout()
        mode_row.addWidget(QLabel("Mode:"))
        self.mode_combo = QComboBox()
        self.mode_combo.addItems(["Single Image", "Large Tile"])
        self.mode_combo.setToolTip(
            "Use Large Tile for high-resolution or very large imagery; "
            "it processes smaller patches and exposes tile settings below."
        )
        self.mode_combo.currentTextChanged.connect(self._on_mode_changed)
        mode_row.addWidget(self.mode_combo)
        mode_layout.addLayout(mode_row)

        mode_group.setLayout(mode_layout)
        predict_layout.addWidget(mode_group)

        # Large Tile settings (initially hidden)
        self.tile_settings_group = QGroupBox("Large Tile Settings")
        tile_settings_layout = QVBoxLayout()

        # Patch size
        patch_size_row = QHBoxLayout()
        patch_size_row.addWidget(QLabel("Patch Size:"))
        self.patch_size_spin = QSpinBox()
        self.patch_size_spin.setRange(64, 2048)
        self.patch_size_spin.setValue(400)
        self.patch_size_spin.setSingleStep(64)
        patch_size_row.addWidget(self.patch_size_spin)
        tile_settings_layout.addLayout(patch_size_row)

        # Patch overlap
        patch_overlap_row = QHBoxLayout()
        patch_overlap_row.addWidget(QLabel("Patch Overlap:"))
        self.patch_overlap_spin = QDoubleSpinBox()
        self.patch_overlap_spin.setRange(0.0, 0.9)
        self.patch_overlap_spin.setValue(0.25)
        self.patch_overlap_spin.setSingleStep(0.05)
        patch_overlap_row.addWidget(self.patch_overlap_spin)
        tile_settings_layout.addLayout(patch_overlap_row)

        # IoU threshold
        iou_threshold_row = QHBoxLayout()
        iou_threshold_row.addWidget(QLabel("IoU Threshold:"))
        self.iou_threshold_spin = QDoubleSpinBox()
        self.iou_threshold_spin.setRange(0.0, 1.0)
        self.iou_threshold_spin.setValue(0.15)
        self.iou_threshold_spin.setSingleStep(0.05)
        iou_threshold_row.addWidget(self.iou_threshold_spin)
        tile_settings_layout.addLayout(iou_threshold_row)

        # Batch size
        batch_size_row = QHBoxLayout()
        batch_size_row.addWidget(QLabel("Batch Size:"))
        self.batch_size_spin = QSpinBox()
        self.batch_size_spin.setRange(1, 128)
        self.batch_size_spin.setValue(4)
        self.batch_size_spin.setToolTip(
            "Number of patches to process simultaneously.\n"
            "Higher values speed up prediction but use more GPU memory.\n"
            "Recommended: 1 for <=8 GB GPU, 2 for 8-12 GB, 4 for >=12 GB.\n"
            "Reduce if you get out-of-memory errors."
        )
        batch_size_row.addWidget(self.batch_size_spin)
        tile_settings_layout.addLayout(batch_size_row)

        # Dataloader strategy
        dataloader_row = QHBoxLayout()
        dataloader_row.addWidget(QLabel("Dataloader Strategy:"))
        self.dataloader_combo = QComboBox()
        self.dataloader_combo.addItems(["batch", "single", "window"])
        self.dataloader_combo.setToolTip(
            "batch: fastest, loads entire image into GPU memory (>=12 GB GPU)\n"
            "single: loads full image to RAM, processes patches one at a time (8-12 GB GPU)\n"
            "window: most memory-efficient, reads only needed windows from disk (<=8 GB GPU)\n"
            "Use 'window' if you experience out-of-memory errors."
        )
        dataloader_row.addWidget(self.dataloader_combo)
        tile_settings_layout.addLayout(dataloader_row)

        # Track user manual changes to prevent overriding with adaptive defaults
        self.batch_size_spin.valueChanged.connect(self._mark_tile_settings_modified)
        self.dataloader_combo.currentIndexChanged.connect(
            self._mark_tile_settings_modified
        )

        self.tile_settings_group.setLayout(tile_settings_layout)
        self.tile_settings_group.setVisible(False)
        predict_layout.addWidget(self.tile_settings_group)

        # Score threshold filter
        filter_group = QGroupBox("Filtering")
        filter_layout = QVBoxLayout()

        score_threshold_row = QHBoxLayout()
        score_threshold_row.addWidget(QLabel("Score Threshold:"))
        self.score_threshold_spin = QDoubleSpinBox()
        self.score_threshold_spin.setRange(0.0, 1.0)
        self.score_threshold_spin.setValue(0.3)
        self.score_threshold_spin.setSingleStep(0.05)
        score_threshold_row.addWidget(self.score_threshold_spin)
        filter_layout.addLayout(score_threshold_row)

        filter_group.setLayout(filter_layout)
        predict_layout.addWidget(filter_group)

        # Run prediction button
        self.predict_btn = QPushButton("Run Prediction")
        self.predict_btn.clicked.connect(self.run_prediction)
        predict_layout.addWidget(self.predict_btn)

        # Results status
        self.predict_status_label = QLabel("")
        predict_layout.addWidget(self.predict_status_label)

        predict_layout.addStretch()
        return predict_tab

    def _create_output_tab(self):
        """Create the output settings tab."""
        output_tab = QWidget()
        output_layout = QVBoxLayout()
        output_tab.setLayout(output_layout)

        # Output format
        format_group = QGroupBox("Output Format")
        format_layout = QVBoxLayout()

        format_row = QHBoxLayout()
        format_row.addWidget(QLabel("Format:"))
        self.output_format_combo = QComboBox()
        self.output_format_combo.addItems(
            [
                "Vector (GeoPackage)",
                "Vector (Shapefile)",
                "Vector (GeoJSON)",
                "Raster (GeoTIFF)",
            ]
        )
        format_row.addWidget(self.output_format_combo)
        format_layout.addLayout(format_row)

        # Add to map checkbox
        self.add_to_map_check = QCheckBox("Add to map")
        self.add_to_map_check.setChecked(True)
        format_layout.addWidget(self.add_to_map_check)

        # Auto-show results after prediction
        self.auto_show_check = QCheckBox("Auto-show results after prediction")
        self.auto_show_check.setChecked(True)
        self.auto_show_check.setToolTip(
            "Automatically save and display results on the map after running prediction"
        )
        format_layout.addWidget(self.auto_show_check)

        # Output path
        output_path_row = QHBoxLayout()
        self.output_path_edit = QLineEdit()
        self.output_path_edit.setPlaceholderText("Output file path (optional)...")
        output_path_row.addWidget(self.output_path_edit)

        output_browse_btn = QPushButton("...")
        output_browse_btn.setMaximumWidth(30)
        output_browse_btn.clicked.connect(self.browse_output)
        output_path_row.addWidget(output_browse_btn)
        format_layout.addLayout(output_path_row)

        format_group.setLayout(format_layout)
        output_layout.addWidget(format_group)

        # Save button
        self.save_btn = QPushButton("Save Results")
        self.save_btn.clicked.connect(self.save_results)
        output_layout.addWidget(self.save_btn)

        # Export Training Data
        export_group = QGroupBox("Export Training Data")
        export_layout = QVBoxLayout()

        # Export format
        export_format_row = QHBoxLayout()
        export_format_row.addWidget(QLabel("Format:"))
        self.export_format_combo = QComboBox()
        self.export_format_combo.addItems(["PASCAL_VOC", "COCO", "YOLO"])
        export_format_row.addWidget(self.export_format_combo)
        export_layout.addLayout(export_format_row)

        # Output directory
        export_dir_row = QHBoxLayout()
        self.export_dir_edit = QLineEdit()
        self.export_dir_edit.setPlaceholderText("Output directory...")
        export_dir_row.addWidget(self.export_dir_edit)

        export_browse_btn = QPushButton("...")
        export_browse_btn.setMaximumWidth(30)
        export_browse_btn.clicked.connect(self.browse_export_dir)
        export_dir_row.addWidget(export_browse_btn)
        export_layout.addLayout(export_dir_row)

        # Export button
        self.export_btn = QPushButton("Export")
        self.export_btn.clicked.connect(self.export_training_data)
        export_layout.addWidget(self.export_btn)

        export_group.setLayout(export_layout)
        output_layout.addWidget(export_group)

        # Results text area
        results_group = QGroupBox("Detection Results")
        results_layout = QVBoxLayout()

        self.results_text = QTextEdit()
        self.results_text.setReadOnly(True)
        self.results_text.setMaximumHeight(200)
        results_layout.addWidget(self.results_text)

        results_group.setLayout(results_layout)
        output_layout.addWidget(results_group)

        output_layout.addStretch()
        return output_tab

    def _on_mode_changed(self, mode):
        """Handle prediction mode change."""
        is_tile_mode = mode == "Large Tile"
        self.tile_settings_group.setVisible(is_tile_mode)
        if is_tile_mode and not self._user_modified_tile_settings:
            self._apply_adaptive_defaults()
        self._refresh_image_recommendation()

    def _apply_adaptive_defaults(self):
        """Set batch_size and dataloader_strategy based on detected GPU VRAM."""
        batch_size, strategy = _adaptive_tile_defaults(self._gpu_vram_mb)
        # Block signals so programmatic updates don't trip the user-modified flag.
        self.batch_size_spin.blockSignals(True)
        self.dataloader_combo.blockSignals(True)
        try:
            self.batch_size_spin.setValue(batch_size)
            idx = self.dataloader_combo.findText(strategy)
            if idx >= 0:
                self.dataloader_combo.setCurrentIndex(idx)
        finally:
            self.batch_size_spin.blockSignals(False)
            self.dataloader_combo.blockSignals(False)
        vram_gb = self._gpu_vram_mb / 1024 if self._gpu_vram_mb > 0 else 0
        if vram_gb > 0:
            self.tile_settings_group.setTitle(
                f"Large Tile Settings (GPU: {vram_gb:.0f} GB)"
            )
            self.log_message(
                f"Auto-configured tile settings for {vram_gb:.0f} GB GPU: "
                f"batch_size={batch_size}, strategy={strategy}"
            )
        else:
            self.tile_settings_group.setTitle("Large Tile Settings (CPU)")
            self.log_message(
                f"No GPU detected — using safe defaults: "
                f"batch_size={batch_size}, strategy={strategy}"
            )

    def _mark_tile_settings_modified(self):
        """Mark that the user has manually changed tile settings."""
        self._user_modified_tile_settings = True

    def refresh_layers(self):
        """Refresh the list of raster layers."""
        self.layer_combo.clear()
        layers = QgsProject.instance().mapLayers().values()
        for layer in layers:
            if isinstance(layer, QgsRasterLayer):
                self.layer_combo.addItem(layer.name(), layer.id())

    def browse_image(self):
        """Browse for an image file."""
        file_path, _ = QFileDialog.getOpenFileName(
            self,
            "Select Image",
            "",
            "Images (*.tif *.tiff *.jpg *.jpeg *.png);;All files (*.*)",
        )
        if file_path:
            self.image_path_edit.setText(file_path)

    def browse_output(self):
        """Browse for output file location."""
        format_text = self.output_format_combo.currentText()
        if "GeoJSON" in format_text:
            filter_str = "GeoJSON (*.geojson)"
        elif "GeoPackage" in format_text:
            filter_str = "GeoPackage (*.gpkg)"
        elif "Shapefile" in format_text:
            filter_str = "Shapefile (*.shp)"
        else:
            filter_str = "GeoTIFF (*.tif)"

        file_path, _ = QFileDialog.getSaveFileName(self, "Save Output", "", filter_str)
        if file_path:
            self.output_path_edit.setText(file_path)

    def browse_export_dir(self):
        """Browse for export directory."""
        dir_path = QFileDialog.getExistingDirectory(self, "Select Export Directory", "")
        if dir_path:
            self.export_dir_edit.setText(dir_path)

    def _refresh_image_recommendation(self):
        """Refresh the large-image recommendation for the current prediction mode."""
        message = _large_image_recommendation(
            self.current_image_dimensions,
            self.mode_combo.currentText(),
        )
        if not message:
            self.image_recommendation_label.clear()
            self.image_recommendation_label.setVisible(False)
            return

        self.image_recommendation_label.setText(message)
        color = "green" if self.mode_combo.currentText() == "Large Tile" else "orange"
        self.image_recommendation_label.setStyleSheet(f"color: {color};")
        self.image_recommendation_label.setVisible(True)

    def check_cuda_devices(self):
        """Check CUDA device availability and fix CUDA_VISIBLE_DEVICES if needed.

        Returns:
            tuple: (is_cuda_available: bool, warning_message: str or None)
        """
        # Only used when DeepForest runs inside QGIS.
        torch, torch_error = import_torch()
        if torch is None:
            detail = ""
            if torch_error is not None:
                detail = f"\n\nPyTorch import error in QGIS process:\n{torch_error}"
            return (
                False,
                "PyTorch is not available in this QGIS session. "
                "DeepForest cannot use CUDA in-process."
                f"{detail}",
            )

        # Check if CUDA is available
        try:
            cuda_available = torch.cuda.is_available()

            if not cuda_available:
                # Check if CUDA_VISIBLE_DEVICES is the issue
                cuda_visible = os.environ.get("CUDA_VISIBLE_DEVICES", None)

                if cuda_visible is not None:
                    # Log the issue
                    self.log_message(
                        f"CUDA not available. CUDA_VISIBLE_DEVICES is set to: {cuda_visible}"
                    )

                    # Try to fix by resetting to device 0
                    try:
                        os.environ["CUDA_VISIBLE_DEVICES"] = "0"
                        self.log_message(
                            "Reset CUDA_VISIBLE_DEVICES to '0', checking again..."
                        )

                        # Force PyTorch to reinitialize CUDA
                        if hasattr(torch.cuda, "_lazy_init"):
                            torch.cuda._lazy_init()

                        cuda_available = torch.cuda.is_available()

                        if cuda_available:
                            device_count = torch.cuda.device_count()
                            device_name = (
                                torch.cuda.get_device_name(0)
                                if device_count > 0
                                else "Unknown"
                            )
                            warning_msg = (
                                f"Fixed CUDA issue: Reset CUDA_VISIBLE_DEVICES from '{cuda_visible}' to '0'. "
                                f"Detected {device_count} GPU(s): {device_name}"
                            )
                            self.log_message(warning_msg)
                            return True, warning_msg
                        else:
                            warning_msg = (
                                f"CUDA_VISIBLE_DEVICES was set to '{cuda_visible}' but you may only have GPU 0. "
                                f"Attempted to reset to '0' but CUDA still not available. "
                                f"Try restarting QGIS or set CUDA_VISIBLE_DEVICES=0 before launching QGIS."
                            )
                            return False, warning_msg
                    except Exception as e:
                        warning_msg = f"Failed to reset CUDA_VISIBLE_DEVICES: {str(e)}"
                        self.log_message(warning_msg)
                        return False, warning_msg
                else:
                    warning_msg = (
                        "CUDA is not available. Possible reasons:\n"
                        "1. No NVIDIA GPU detected\n"
                        "2. CUDA drivers not installed\n"
                        "3. PyTorch not compiled with CUDA support\n"
                        "Please check your CUDA installation or use CPU mode."
                    )
                    return False, warning_msg
            else:
                # CUDA is available
                device_count = torch.cuda.device_count()
                device_name = (
                    torch.cuda.get_device_name(0) if device_count > 0 else "Unknown"
                )
                self.log_message(
                    f"CUDA available: {device_count} GPU(s) detected - {device_name}"
                )
                return True, None

        except Exception as e:
            error_msg = f"Error checking CUDA availability: {str(e)}"
            self.log_message(error_msg)
            return False, error_msg

    def load_model(self):
        """Load the DeepForest model asynchronously."""
        self.progress_bar.setVisible(True)
        self.progress_bar.setRange(0, 0)  # Indeterminate
        self.model_status.setText("Loading model...")
        self.model_status.setStyleSheet("color: orange;")
        self.load_model_btn.setEnabled(False)

        model_name = self.model_combo.currentText()
        revision = self.revision_edit.text().strip() or "main"
        device = self.device_combo.currentText()
        use_subprocess = _use_deepforest_subprocess()

        # PyTorch is imported into QGIS only when the model runs in-process.
        if not use_subprocess:
            torch, torch_error = import_torch()
            if torch is None:
                self.progress_bar.setVisible(False)
                self.load_model_btn.setEnabled(True)
                err = "PyTorch is not available in the QGIS process."
                if torch_error is not None:
                    err += (
                        "\n\nImport error:\n"
                        f"{torch_error}\n\n"
                        "This is typically a Windows QGIS/PyTorch DLL incompatibility. "
                        "The DeepForest panel can open, but model loading requires a "
                        "subprocess-backed DeepForest path."
                    )
                self.show_error(err)
                self.model_status.setText("Model: Failed to load")
                self.model_status.setStyleSheet("color: red;")
                return

        if device == "auto":
            device = None

        # Check CUDA availability if using CUDA or auto device selection
        if not use_subprocess and (device == "cuda" or device is None):
            cuda_available, warning_message = self.check_cuda_devices()

            if not cuda_available:
                if device == "cuda":
                    # User explicitly requested CUDA but it's not available
                    self.progress_bar.setVisible(False)
                    self.load_model_btn.setEnabled(True)
                    error_msg = (
                        f"CUDA device requested but not available.\n\n{warning_message}\n\n"  # nosec B608
                        "Please select 'cpu' from the Device dropdown or fix your CUDA installation."
                    )
                    self.show_error(error_msg)
                    self.model_status.setText("Model: Failed to load")
                    self.model_status.setStyleSheet("color: red;")
                    return
                else:
                    # Auto mode - fall back to CPU
                    device = "cpu"
                    self.log_message(
                        f"Auto mode: CUDA not available, using CPU. Reason: {warning_message}"
                    )
                    QMessageBox.information(
                        self,
                        "Using CPU Mode",
                        f"CUDA is not available. Automatically using CPU mode.\n\n{warning_message}",
                    )
            elif warning_message:
                # CUDA is now available but there was a warning
                QMessageBox.information(self, "CUDA Issue Fixed", warning_message)

        # Abort any previous in-flight model load before starting a new one
        prev_loader = getattr(self, "model_load_worker", None)
        if prev_loader is not None:
            self.model_load_worker = None
            if hasattr(prev_loader, "abort"):
                try:
                    prev_loader.abort()
                except Exception:
                    pass
            try:
                if prev_loader.isRunning():
                    _keep_thread_alive(prev_loader)
            except RuntimeError:
                pass

        # Create and start the model loading worker thread
        worker = DeepForestModelLoadWorker(
            model_name, revision, device, use_subprocess=use_subprocess
        )
        self.model_load_worker = worker

        def _on_loaded(model, loaded_name, w=worker):
            if getattr(self, "model_load_worker", None) is not w:
                if hasattr(model, "close") and callable(getattr(model, "close")):
                    _retire_client_in_background(model)
                return
            self.model_load_worker = None
            self.on_model_loaded(model, loaded_name)

        def _on_error(err, w=worker):
            if getattr(self, "model_load_worker", None) is not w:
                return
            self.model_load_worker = None
            self.on_model_load_error(err)

        def _on_progress(msg, w=worker):
            if getattr(self, "model_load_worker", None) is not w:
                return
            self.on_model_load_progress(msg)

        worker.finished.connect(_on_loaded)
        worker.error.connect(_on_error)
        worker.progress.connect(_on_progress)
        monitor_qthread_worker(
            self,
            worker,
            f"DeepForest load model ({model_name})",
            prefix="deepforest",
            monitor=self._processing_monitor,
            cancel_callback=getattr(worker, "abort", None),
            on_cancelled=lambda w=worker: self._on_model_load_cancelled(w),
        )
        worker.start()

    def _on_model_load_cancelled(self, worker):
        """Restore model loading UI after monitor cancellation stops."""
        if getattr(self, "model_load_worker", None) is not worker:
            return
        self.model_load_worker = None
        self.model_status.setText("Model: Load cancelled")
        self.model_status.setStyleSheet("color: gray;")
        self.progress_bar.setVisible(False)
        self.load_model_btn.setEnabled(True)

    def on_model_load_progress(self, message: str):
        """Handle model loading progress updates."""
        self.model_status.setText(message)

    def on_model_loaded(self, model, model_name: str):
        """Handle successful model loading."""
        old_model = self.deepforest
        if (
            old_model is not None
            and old_model is not model
            and hasattr(old_model, "close")
            and callable(getattr(old_model, "close"))
        ):
            predict_worker = getattr(self, "predict_worker", None)
            if predict_worker is not None and predict_worker.isRunning():
                _retire_client_in_background(old_model, wait_worker=predict_worker)
            else:
                try:
                    old_model.close()
                except Exception:
                    pass
        self.deepforest = model
        self.model_status.setText(f"Model: {model_name} loaded")
        self.model_status.setStyleSheet("color: green;")
        self.progress_bar.setVisible(False)
        self.load_model_btn.setEnabled(True)
        self.log_message(f"{model_name} model loaded successfully")

    def on_model_load_error(self, error_message: str):
        """Handle model loading error."""
        self.model_status.setText("Model: Failed to load")
        self.model_status.setStyleSheet("color: red;")
        self.progress_bar.setVisible(False)
        self.load_model_btn.setEnabled(True)
        self.show_error(f"Failed to load model: {error_message}")

    def _is_geopackage_raster(self, source):
        """Check if the layer source is a raster inside a GeoPackage."""
        if source.upper().startswith("GPKG:"):
            return True
        if ".gpkg" in source.lower() and "|" in source:
            after_pipe = source.split("|", 1)[1]
            if after_pipe.startswith("layername=") or "layername=" in after_pipe:
                return True
        if ".gpkg" in source.lower():
            gpkg_path = source.split("|", 1)[0]
            if gpkg_path.lower().endswith(".gpkg") and os.path.exists(gpkg_path):
                return True
        return False

    def _export_geopackage_raster(self, layer):
        """Export a GeoPackage raster layer to a temporary GeoTIFF file."""
        try:
            # Create a temporary file
            temp_file = tempfile.NamedTemporaryFile(
                suffix=".tif", delete=False, prefix="deepforest_gpkg_"
            )
            temp_path = temp_file.name
            temp_file.close()

            # Set up the raster pipe
            pipe = QgsRasterPipe()
            provider = layer.dataProvider()

            if not pipe.set(provider.clone()):
                self.log_message(
                    "Failed to set up raster pipe for GeoPackage export",
                    level=Qgis.Warning,
                )
                if os.path.exists(temp_path):
                    os.remove(temp_path)
                return None

            # Create the file writer
            file_writer = QgsRasterFileWriter(temp_path)
            file_writer.setOutputFormat("GTiff")

            # Write the raster
            error = file_writer.writeRaster(
                pipe,
                provider.xSize(),
                provider.ySize(),
                provider.extent(),
                provider.crs(),
            )

            if error == QgsRasterFileWriter.NoError:
                self.log_message(f"Exported GeoPackage raster to: {temp_path}")
                # Track temp file for cleanup
                self._temp_files.append(temp_path)
                return temp_path
            else:
                self.log_message(
                    f"Failed to export GeoPackage raster: error code {error}",
                    level=Qgis.Warning,
                )
                if os.path.exists(temp_path):
                    os.remove(temp_path)
                return None

        except Exception as e:
            self.log_message(
                f"Exception exporting GeoPackage raster: {str(e)}", level=Qgis.Warning
            )
            return None

    def set_image_from_layer(self):
        """Set the image from the selected QGIS layer."""
        if self.deepforest is None:
            self.show_error("Please load the model first.")
            return

        layer_id = self.layer_combo.currentData()
        if not layer_id:
            self.show_error("Please select a raster layer.")
            return

        layer = QgsProject.instance().mapLayer(layer_id)
        if not layer:
            self.show_error("Layer not found.")
            return

        # Get the layer's file path
        source = layer.source()

        # Check if this is a GeoPackage raster
        is_gpkg = self._is_geopackage_raster(source)
        temp_export_path = None

        if is_gpkg:
            # Export GeoPackage raster to a temporary file
            self.progress_bar.setVisible(True)
            self.progress_bar.setRange(0, 0)
            self.image_status.setText("Exporting GeoPackage raster...")
            QCoreApplication.processEvents()

            temp_export_path = self._export_geopackage_raster(layer)
            if temp_export_path is None:
                self.progress_bar.setVisible(False)
                self.image_status.setText("Image: Failed to export")
                self.image_status.setStyleSheet("color: red;")
                self.show_error(
                    "Failed to export GeoPackage raster. "
                    "Try exporting the layer to a GeoTIFF file manually."
                )
                return
            image_path = temp_export_path
        else:
            # Regular file path
            if not os.path.exists(source):
                self.show_error(f"Layer source file not found: {source}")
                return
            image_path = source

        try:
            self.progress_bar.setVisible(True)
            self.progress_bar.setRange(0, 0)
            self.image_status.setText("Setting image...")
            QCoreApplication.processEvents()

            self.current_layer = layer
            self.current_image_path = image_path
            self.current_image_dimensions = _raster_layer_dimensions(layer)

            # Build status message
            status_msg = f"Image: {layer.name()}"
            if is_gpkg:
                status_msg += " (from GeoPackage)"
            if self.current_image_dimensions:
                width, height = self.current_image_dimensions
                status_msg += f" ({width} x {height} px)"
            self.image_status.setText(status_msg)
            self.image_status.setStyleSheet("color: green;")
            self._refresh_image_recommendation()

            log_msg = f"Image set from layer: {layer.name()}"
            if is_gpkg:
                log_msg += f" (exported from GeoPackage to {image_path})"
            self.log_message(log_msg)

        except Exception as e:
            self.image_status.setText("Image: Failed to set")
            self.image_status.setStyleSheet("color: red;")
            self.current_image_dimensions = None
            self._refresh_image_recommendation()
            # Clean up temp file if export succeeded but set_image failed
            if temp_export_path and os.path.exists(temp_export_path):
                try:
                    os.remove(temp_export_path)
                    if hasattr(self, "_temp_files"):
                        try:
                            self._temp_files.remove(temp_export_path)
                        except ValueError:
                            pass  # File was not tracked; safe to ignore
                except Exception as cleanup_error:
                    self.log_message(
                        f"Failed to clean up temporary export file '{temp_export_path}': {cleanup_error}",
                        level=Qgis.Warning,
                    )
            self.show_error(f"Failed to set image: {str(e)}")

        finally:
            self.progress_bar.setVisible(False)

    def set_image_from_file(self):
        """Set the image from the file path."""
        if self.deepforest is None:
            self.show_error("Please load the model first.")
            return

        file_path = self.image_path_edit.text()
        if not file_path or not os.path.exists(file_path):
            self.show_error("Please select a valid image file.")
            return

        try:
            self.progress_bar.setVisible(True)
            self.progress_bar.setRange(0, 0)
            self.image_status.setText("Setting image...")
            QCoreApplication.processEvents()

            # Optionally add the layer to the map
            layer = QgsRasterLayer(file_path, os.path.basename(file_path))
            if layer.isValid():
                QgsProject.instance().addMapLayer(layer)
                self.current_layer = layer
                self.current_image_path = file_path
                self.current_image_dimensions = _raster_layer_dimensions(layer)

                status_msg = f"Image: {os.path.basename(file_path)}"
                if self.current_image_dimensions:
                    width, height = self.current_image_dimensions
                    status_msg += f" ({width} x {height} px)"
                self.image_status.setText(status_msg)
                self.image_status.setStyleSheet("color: green;")
                self._refresh_image_recommendation()

                self.log_message(f"Image set from file: {file_path}")
                self.refresh_layers()
            else:
                self.current_layer = None
                self.current_image_path = None
                self.current_image_dimensions = None
                self.image_status.setText("Image: Failed to set (invalid layer)")
                self.image_status.setStyleSheet("color: red;")
                self._refresh_image_recommendation()
                self.show_error(
                    "Failed to add image layer: The raster layer is invalid."
                )

        except Exception as e:
            self.image_status.setText("Image: Failed to set")
            self.image_status.setStyleSheet("color: red;")
            self.current_image_dimensions = None
            self._refresh_image_recommendation()
            self.show_error(f"Failed to set image: {str(e)}")

        finally:
            self.progress_bar.setVisible(False)

    def run_prediction(self):
        """Run DeepForest prediction on the current image (async via QThread)."""
        if self.deepforest is None:
            self.show_error("Please load the model first.")
            return

        if self.current_image_path is None:
            self.show_error("Please set an image first.")
            return

        self.progress_bar.setVisible(True)
        self.progress_bar.setRange(0, 0)
        self.predict_status_label.setText("Running prediction...")
        self.predict_status_label.setStyleSheet("color: orange;")
        self.predict_btn.setEnabled(False)

        mode = self.mode_combo.currentText()

        self.predict_worker = DeepForestPredictWorker(
            model=self.deepforest,
            image_path=self.current_image_path,
            mode=mode,
            patch_size=self.patch_size_spin.value(),
            patch_overlap=self.patch_overlap_spin.value(),
            iou_threshold=self.iou_threshold_spin.value(),
            dataloader_strategy=self.dataloader_combo.currentText(),
            score_threshold=self.score_threshold_spin.value(),
            batch_size=self.batch_size_spin.value(),
        )
        self.predict_worker.finished.connect(self._on_prediction_finished)
        self.predict_worker.error.connect(self._on_prediction_error)
        self.predict_worker.progress.connect(self._on_prediction_progress)
        predict_worker = self.predict_worker
        aborted_model = self.deepforest
        monitor_qthread_worker(
            self,
            predict_worker,
            f"DeepForest prediction ({mode})",
            prefix="deepforest",
            monitor=self._processing_monitor,
            cancel_callback=(
                predict_worker.cancel
                if aborted_model is not None and hasattr(aborted_model, "abort")
                else None
            ),
            on_cancelled=lambda w=predict_worker, m=aborted_model: (
                self._on_prediction_cancelled(w, m)
            ),
        )
        predict_worker.start()

    def _on_prediction_cancelled(self, worker, aborted_model=None):
        """Restore prediction controls and invalidate an aborted client."""
        if getattr(self, "predict_worker", None) is not worker:
            return
        self.predict_worker = None
        self.progress_bar.setVisible(False)
        if (
            aborted_model is not None
            and self.deepforest is aborted_model
            and hasattr(aborted_model, "abort")
        ):
            self.deepforest = None
            if hasattr(aborted_model, "close") and callable(
                getattr(aborted_model, "close")
            ):
                _retire_client_in_background(aborted_model)
            if hasattr(self, "model_status"):
                self.model_status.setText("Model: Not loaded (reload required)")
                self.model_status.setStyleSheet("color: gray;")
        self.predict_btn.setEnabled(True)
        self.predict_status_label.setText("Prediction cancelled")
        self.predict_status_label.setStyleSheet("color: gray;")

    def _on_prediction_progress(self, message: str):
        """Handle prediction progress updates."""
        self.predict_status_label.setText(message)

    def _on_prediction_finished(self, result, pred_mode: str):
        """Handle successful prediction."""
        self.predictions = result
        self.prediction_mode = pred_mode
        self.progress_bar.setVisible(False)
        self.predict_btn.setEnabled(True)

        if result is not None and not result.empty:
            num_detections = len(result)
            self.predict_status_label.setText(f"Found {num_detections} detection(s).")
            self.predict_status_label.setStyleSheet("color: green;")

            mode = self.mode_combo.currentText()
            summary = f"Tree Segmentation Prediction Results:\n"
            summary += f"Mode: {mode}\n"
            summary += f"Image: {os.path.basename(self.current_image_path)}\n"
            summary += f"Detections: {num_detections}\n"

            if "score" in result.columns:
                summary += (
                    f"Score range: {result.score.min():.3f} - "
                    f"{result.score.max():.3f}\n"
                )

            if "label" in result.columns:
                labels = result.label.value_counts()
                summary += f"Labels: {dict(labels)}\n"

            self.results_text.setText(summary)
            self.log_message(f"Prediction complete. Found {num_detections} detections.")

            # Auto-show results on map
            self._auto_show_results()
        else:
            self.predict_status_label.setText("No detections found.")
            self.predict_status_label.setStyleSheet("color: orange;")
            self.results_text.setText(
                _empty_detection_guidance(self.mode_combo.currentText())
            )

    def _on_prediction_error(self, error_message: str):
        """Handle prediction error."""
        self.progress_bar.setVisible(False)
        self.predict_btn.setEnabled(True)
        self.predict_status_label.setText("Prediction failed!")
        self.predict_status_label.setStyleSheet("color: red;")
        self.show_error(f"Prediction failed: {error_message}")

    def _auto_show_results(self):
        """Automatically save and show results on the map after prediction."""
        if not self.auto_show_check.isChecked():
            return

        if self.predictions is None or self.predictions.empty:
            return

        try:
            # Always auto-show as vector (GeoPackage) for best map display
            temp_file = tempfile.NamedTemporaryFile(
                suffix=".gpkg", delete=False, prefix="deepforest_"
            )
            temp_path = temp_file.name
            temp_file.close()
            self._temp_files.append(temp_path)

            self._save_as_vector(temp_path, "GeoPackage")

            layer = QgsVectorLayer(temp_path, "deepforest_detections", "ogr")
            if layer.isValid():
                self._apply_semi_transparent_style(layer)
                QgsProject.instance().addMapLayer(layer)
                self.results_text.append(f"\nAuto-saved to: {temp_path}")
                self.log_message(f"Auto-saved detections to: {temp_path}")

        except Exception as e:
            self.log_message(f"Auto-show failed: {str(e)}", level=Qgis.Warning)

    def save_results(self):
        """Save the prediction results."""
        if self.predictions is None or self.predictions.empty:
            self.show_error("No predictions to save. Please run prediction first.")
            return

        output_path = self.output_path_edit.text().strip()
        format_text = self.output_format_combo.currentText()

        # Generate temp file path if not specified
        use_temp_file = False
        if not output_path:
            use_temp_file = True
            if "GeoJSON" in format_text:
                temp_file = tempfile.NamedTemporaryFile(suffix=".geojson", delete=False)
                output_path = temp_file.name
                temp_file.close()
            elif "GeoPackage" in format_text:
                temp_file = tempfile.NamedTemporaryFile(suffix=".gpkg", delete=False)
                output_path = temp_file.name
                temp_file.close()
            elif "Shapefile" in format_text:
                temp_dir = tempfile.mkdtemp()
                output_path = os.path.join(temp_dir, "deepforest_detections.shp")
            else:  # Raster
                temp_file = tempfile.NamedTemporaryFile(suffix=".tif", delete=False)
                output_path = temp_file.name
                temp_file.close()

        try:
            self.progress_bar.setVisible(True)
            self.progress_bar.setRange(0, 0)
            QCoreApplication.processEvents()

            if "Raster" in format_text:
                # Save as raster - rasterize the bounding boxes
                self._save_as_raster(output_path)
            else:
                # Save as vector
                self._save_as_vector(output_path, format_text)

            if self.add_to_map_check.isChecked():
                layer_name = (
                    "deepforest_detections"
                    if use_temp_file
                    else os.path.basename(output_path)
                )

                if "Raster" in format_text:
                    layer = QgsRasterLayer(output_path, layer_name)
                else:
                    layer = QgsVectorLayer(output_path, layer_name, "ogr")

                if layer.isValid():
                    if isinstance(layer, QgsVectorLayer):
                        self._apply_semi_transparent_style(layer)
                    elif isinstance(layer, QgsRasterLayer):
                        self._apply_raster_transparency(layer)
                    QgsProject.instance().addMapLayer(layer)

            self.results_text.append(f"\nSaved to: {output_path}")
            self.log_message(f"Results saved to: {output_path}")

        except Exception as e:
            self.show_error(f"Failed to save results: {str(e)}")

        finally:
            self.progress_bar.setVisible(False)

    def _pixel_to_geo_box(self, xmin, ymin, xmax, ymax, transform):
        """Convert pixel bounding box coordinates to geographic coordinates.

        DeepForest predict_image returns pixel-space boxes where:
          xmin/xmax = column indices, ymin/ymax = row indices.
        Rasterio's affine transform maps (col, row) → (x, y).

        Args:
            xmin, ymin, xmax, ymax: Pixel-space bounding box
                (xmin=col_min, ymin=row_min, xmax=col_max, ymax=row_max).
            transform: Affine transform from rasterio.

        Returns:
            shapely.geometry.box in geographic coordinates.
        """
        from shapely.geometry import box

        # (col, row) → (x, y) via affine transform
        # top-left pixel corner
        geo_x1, geo_y1 = transform * (xmin, ymin)
        # bottom-right pixel corner
        geo_x2, geo_y2 = transform * (xmax, ymax)
        # box() expects (minx, miny, maxx, maxy)
        return box(
            min(geo_x1, geo_x2),
            min(geo_y1, geo_y2),
            max(geo_x1, geo_x2),
            max(geo_y1, geo_y2),
        )

    def _save_as_vector(self, output_path, format_text):
        """Save predictions as vector format.

        predict_tile returns a GeoDataFrame with geometry already in map coords.
        predict_image returns a plain DataFrame with pixel-space xmin/ymin/xmax/ymax
        that must be converted to geographic coordinates via the source raster's
        affine transform.
        """
        import geopandas as gpd
        from shapely.geometry import box
        import pandas as pd

        preds = self.predictions

        # DeepForest always returns pixel-space coordinates in
        # xmin/ymin/xmax/ymax (and geometry if present) for both
        # predict_image and predict_tile. Convert to geographic
        # coordinates using the source raster's affine transform.
        transform = None
        if self.current_image_path:
            try:
                import rasterio

                with rasterio.open(self.current_image_path) as src:
                    transform = src.transform
            except Exception:
                pass  # Fall back to raw pixel coords

        geometries = []
        for _, row in preds.iterrows():
            if transform is not None:
                geom = self._pixel_to_geo_box(
                    row.xmin, row.ymin, row.xmax, row.ymax, transform
                )
            else:
                geom = box(row.xmin, row.ymin, row.xmax, row.ymax)
            geometries.append(geom)

        df = pd.DataFrame(preds)
        if "geometry" in df.columns:
            df = df.drop(columns=["geometry"])
        gdf = gpd.GeoDataFrame(df, geometry=geometries)

        # Set CRS from the source raster file (most reliable) or QGIS layer
        crs_wkt = None
        if self.current_image_path:
            try:
                import rasterio

                with rasterio.open(self.current_image_path) as src:
                    if src.crs is not None:
                        crs_wkt = src.crs.to_wkt()
            except Exception:
                pass
        if (
            crs_wkt is None
            and self.current_layer
            and self.current_layer.crs().isValid()
        ):
            crs_wkt = self.current_layer.crs().toWkt()
        if crs_wkt:
            try:
                gdf.set_crs(crs_wkt, inplace=True, allow_override=True)
            except Exception:
                gdf.crs = crs_wkt

        # Determine driver
        if "GeoJSON" in format_text:
            driver = "GeoJSON"
        elif "GeoPackage" in format_text:
            driver = "GPKG"
        else:  # Shapefile
            driver = "ESRI Shapefile"

        from ..core.proj_utils import safe_to_file

        safe_to_file(gdf, output_path, driver=driver)

    def _save_as_raster(self, output_path):
        """Save predictions as raster by rasterizing bounding boxes.

        For predict_tile results, geometries are already in map coordinates and
        can be rasterized directly with the source raster's transform.
        For predict_image results, pixel-space bounding boxes are converted to
        geographic coordinates first so rasterize() works correctly with the
        source raster's affine transform.
        """
        try:
            import rasterio
            from rasterio.features import rasterize
            from shapely.geometry import box
            import numpy as np
            import geopandas as gpd
        except ImportError:
            raise ImportError(
                "Rasterio, shapely, and geopandas are required for raster output"
            )

        # Get source raster properties
        with rasterio.open(self.current_image_path) as src:
            profile = src.profile.copy()
            transform = src.transform
            width = src.width
            height = src.height

        preds = self.predictions

        # DeepForest always returns pixel-space bounding boxes.
        # Convert to geographic coordinates for rasterization.
        shapes = []
        for i, (idx, row) in enumerate(preds.iterrows()):
            geom = self._pixel_to_geo_box(
                row.xmin, row.ymin, row.xmax, row.ymax, transform
            )
            # Use sequential value (1-based, 0 is background)
            shapes.append((geom, i + 1))

        # Rasterize using uint32 when detection count exceeds uint16 capacity
        out_dtype = rasterio.uint32 if len(preds) >= 65535 else rasterio.uint16
        raster = rasterize(
            shapes,
            out_shape=(height, width),
            transform=transform,
            fill=0,
            dtype=out_dtype,
        )

        # Update profile for single band output
        profile.update({"count": 1, "dtype": out_dtype, "compress": "lzw"})

        # Write raster
        with rasterio.open(output_path, "w", **profile) as dst:
            dst.write(raster, 1)

    def export_training_data(self):
        """Export predictions to training data format."""
        if self.predictions is None or self.predictions.empty:
            self.show_error("No predictions to export. Please run prediction first.")
            return

        if not self.current_image_path:
            self.show_error("No image set.")
            return

        export_dir = self.export_dir_edit.text().strip()
        if not export_dir:
            self.show_error("Please specify an export directory.")
            return

        if not os.path.exists(export_dir):
            os.makedirs(export_dir)

        format_type = self.export_format_combo.currentText()

        try:
            self.progress_bar.setVisible(True)
            self.progress_bar.setRange(0, 0)
            QCoreApplication.processEvents()

            if format_type == "PASCAL_VOC":
                self._export_pascal_voc(export_dir)
            elif format_type == "COCO":
                self._export_coco(export_dir)
            elif format_type == "YOLO":
                self._export_yolo(export_dir)

            self.results_text.append(f"\nTraining data exported to: {export_dir}")
            self.log_message(f"Training data exported to: {export_dir}")

        except Exception as e:
            self.show_error(f"Failed to export training data: {str(e)}")

        finally:
            self.progress_bar.setVisible(False)

    def _export_pascal_voc(self, export_dir):
        """Export to PASCAL VOC XML format."""
        import shutil
        import xml.etree.ElementTree as ET

        # Copy image to export directory
        image_name = os.path.basename(self.current_image_path)
        images_dir = os.path.join(export_dir, "JPEGImages")
        annotations_dir = os.path.join(export_dir, "Annotations")
        os.makedirs(images_dir, exist_ok=True)
        os.makedirs(annotations_dir, exist_ok=True)

        dest_image = os.path.join(images_dir, image_name)
        shutil.copy2(self.current_image_path, dest_image)

        # Get image dimensions via rasterio with PIL fallback
        img_width, img_height, img_depth = _get_image_dimensions(
            self.current_image_path
        )

        # Build XML annotation
        annotation = ET.Element("annotation")
        ET.SubElement(annotation, "folder").text = "JPEGImages"
        ET.SubElement(annotation, "filename").text = image_name

        source = ET.SubElement(annotation, "source")
        ET.SubElement(source, "database").text = "DeepForest"

        size = ET.SubElement(annotation, "size")
        ET.SubElement(size, "width").text = str(img_width)
        ET.SubElement(size, "height").text = str(img_height)
        ET.SubElement(size, "depth").text = str(img_depth)

        ET.SubElement(annotation, "segmented").text = "0"

        for _, row in self.predictions.iterrows():
            obj = ET.SubElement(annotation, "object")
            label = str(row.label) if "label" in row.index else "object"
            ET.SubElement(obj, "name").text = label
            ET.SubElement(obj, "pose").text = "Unspecified"
            ET.SubElement(obj, "truncated").text = "0"
            ET.SubElement(obj, "difficult").text = "0"

            bndbox = ET.SubElement(obj, "bndbox")
            ET.SubElement(bndbox, "xmin").text = str(int(round(row.xmin)))
            ET.SubElement(bndbox, "ymin").text = str(int(round(row.ymin)))
            ET.SubElement(bndbox, "xmax").text = str(int(round(row.xmax)))
            ET.SubElement(bndbox, "ymax").text = str(int(round(row.ymax)))

        # Write XML file
        xml_name = os.path.splitext(image_name)[0] + ".xml"
        xml_path = os.path.join(annotations_dir, xml_name)
        tree = ET.ElementTree(annotation)
        ET.indent(tree, space="  ")
        tree.write(xml_path, encoding="utf-8", xml_declaration=True)

        self.results_text.append(
            f"PASCAL VOC export: {len(self.predictions)} annotations"
        )

    def _export_coco(self, export_dir):
        """Export to COCO format."""
        import shutil

        # Copy image to export directory
        image_name = os.path.basename(self.current_image_path)
        image_dest = os.path.join(export_dir, image_name)
        shutil.copy2(self.current_image_path, image_dest)

        # Get image dimensions via rasterio with PIL fallback
        img_width, img_height, _ = _get_image_dimensions(self.current_image_path)

        # Create COCO annotation structure
        coco_data = {
            "info": {
                "description": "DeepForest Detection Export",
                "version": "1.0",
                "year": 2024,
            },
            "licenses": [],
            "images": [
                {
                    "id": 1,
                    "width": img_width,
                    "height": img_height,
                    "file_name": image_name,
                }
            ],
            "annotations": [],
            "categories": [],
        }

        # Get unique labels
        if "label" in self.predictions.columns:
            unique_labels = self.predictions.label.unique()
        else:
            unique_labels = ["detection"]

        # Create categories
        for idx, label in enumerate(unique_labels):
            coco_data["categories"].append(
                {"id": idx + 1, "name": label, "supercategory": "object"}
            )

        # Create annotations
        for ann_id, (_, row) in enumerate(self.predictions.iterrows()):
            bbox_width = row.xmax - row.xmin
            bbox_height = row.ymax - row.ymin
            area = bbox_width * bbox_height

            category_id = 1  # Default
            if "label" in self.predictions.columns:
                category_id = list(unique_labels).index(row.label) + 1

            annotation = {
                "id": ann_id + 1,
                "image_id": 1,
                "category_id": category_id,
                "bbox": [row.xmin, row.ymin, bbox_width, bbox_height],
                "area": area,
                "iscrowd": 0,
            }

            if "score" in row:
                annotation["score"] = float(row.score)

            coco_data["annotations"].append(annotation)

        # Save COCO JSON
        coco_path = os.path.join(export_dir, "annotations.json")
        with open(coco_path, "w") as f:
            json.dump(coco_data, f, indent=2)

    def _export_yolo(self, export_dir):
        """Export to YOLO format."""
        import shutil

        # Copy image to export directory
        image_name = os.path.basename(self.current_image_path)
        image_dest = os.path.join(export_dir, image_name)
        shutil.copy2(self.current_image_path, image_dest)

        # Get image dimensions via rasterio with PIL fallback
        img_width, img_height, _ = _get_image_dimensions(self.current_image_path)

        # Get unique labels
        if "label" in self.predictions.columns:
            unique_labels = list(self.predictions.label.unique())
        else:
            unique_labels = ["detection"]

        # Create classes.txt
        classes_path = os.path.join(export_dir, "classes.txt")
        with open(classes_path, "w") as f:
            for label in unique_labels:
                f.write(f"{label}\n")

        # Create YOLO annotation file
        label_name = os.path.splitext(image_name)[0] + ".txt"
        label_path = os.path.join(export_dir, label_name)

        with open(label_path, "w") as f:
            for _, row in self.predictions.iterrows():
                # Get class index
                class_idx = 0  # Default
                if "label" in self.predictions.columns:
                    class_idx = unique_labels.index(row.label)

                # Convert to YOLO format (normalized xywh)
                center_x = ((row.xmin + row.xmax) / 2) / img_width
                center_y = ((row.ymin + row.ymax) / 2) / img_height
                width = (row.xmax - row.xmin) / img_width
                height = (row.ymax - row.ymin) / img_height

                f.write(
                    f"{class_idx} {center_x:.6f} {center_y:.6f} {width:.6f} {height:.6f}\n"
                )

    def _apply_raster_transparency(self, layer):
        """Make value 0 fully transparent and other values semi-transparent."""
        try:
            from qgis.core import (
                QgsRasterTransparency,
                QgsRasterRenderer,
            )

            renderer = layer.renderer()
            if renderer is None:
                return

            # Make value 0 fully transparent via no-data
            # Set the transparent pixel list for band 1
            transparency = QgsRasterTransparency()
            tr_pixel = QgsRasterTransparency.TransparentSingleValuePixel()
            tr_pixel.min = 0.0
            tr_pixel.max = 0.0
            tr_pixel.percentTransparent = 100.0
            transparency.setTransparentSingleValuePixelList([tr_pixel])
            renderer.setRasterTransparency(transparency)

            # Make all other values semi-transparent (50% opacity)
            renderer.setOpacity(0.8)

            layer.triggerRepaint()
        except Exception:
            pass  # Non-critical; default rendering is acceptable

    def _apply_semi_transparent_style(self, layer):
        """Apply a semi-transparent fill style to a vector layer."""
        try:
            symbol = QgsFillSymbol.createSimple(
                {
                    "color": "0,255,0,50",  # green fill, 50% transparent
                    "outline_color": "255,0,0,255",  # solid green outline
                    "outline_width": "0.4",
                }
            )
            layer.renderer().setSymbol(symbol)
            layer.triggerRepaint()
        except Exception:
            pass  # Non-critical; default style is acceptable

    def show_error(self, message):
        """Show an error message."""
        QMessageBox.critical(self, "Tree Segmentation Error", message)
        self.log_message(message, level=Qgis.Critical)

    def log_message(self, message, level=Qgis.Info):
        """Log a message to QGIS."""
        QgsMessageLog.logMessage(message, "GeoAI - Tree Segmentation", level)

    def cleanup(self):
        """Clean up resources when the dock is closed."""
        # Detach active worker references before aborting so queued callbacks
        # from an intentional cancel are ignored and never surface as errors.
        load_worker = getattr(self, "model_load_worker", None)
        predict_worker = getattr(self, "predict_worker", None)
        self.model_load_worker = None
        self.predict_worker = None

        # Abort subprocesses first (lock-free) so blocked worker threads unblock
        # and release _lock before wait() / close().
        aborted_worker_ids = set()
        if self.deepforest is not None and hasattr(self.deepforest, "abort"):
            try:
                self.deepforest.abort()
                if predict_worker is not None:
                    aborted_worker_ids.add(id(predict_worker))
            except Exception:
                pass
        if load_worker is not None and hasattr(load_worker, "abort"):
            try:
                load_worker.abort()
                aborted_worker_ids.add(id(load_worker))
            except Exception:
                pass

        retained_predict_worker = None
        for attr_name, worker in (
            ("model_load_worker", load_worker),
            ("predict_worker", predict_worker),
        ):
            if worker is None:
                continue
            for sig_name in ("finished", "error", "progress"):
                sig = getattr(worker, sig_name, None)
                if sig is not None:
                    try:
                        sig.disconnect()
                    except (TypeError, RuntimeError):
                        pass
            try:
                was_running = worker.isRunning()
                if was_running and not worker.wait(5000):
                    _keep_thread_alive(worker)
                    if attr_name == "predict_worker":
                        retained_predict_worker = worker
                cancel_monitored_worker(
                    worker,
                    was_running=was_running,
                    monitor=getattr(self, "_processing_monitor", None),
                    force=id(worker) in aborted_worker_ids,
                )
            except RuntimeError:
                cancel_monitored_worker(
                    worker,
                    monitor=getattr(self, "_processing_monitor", None),
                    force=id(worker) in aborted_worker_ids,
                )

        if hasattr(self, "progress_bar"):
            self.progress_bar.setVisible(False)
        if hasattr(self, "load_model_btn"):
            self.load_model_btn.setEnabled(True)

        # Clean up temporary files not actively referenced by open project layers
        active_paths = _active_project_layer_paths()
        remaining_temp_files = []
        for temp_file in self._temp_files:
            try:
                norm_temp = os.path.normcase(os.path.realpath(temp_file))
                if norm_temp in active_paths:
                    remaining_temp_files.append(temp_file)
                    continue
                if os.path.exists(temp_file):
                    os.remove(temp_file)
                    self.log_message(f"Cleaned up temporary file: {temp_file}")
            except Exception as e:
                self.log_message(
                    f"Failed to clean up temp file {temp_file}: {e}", level=Qgis.Warning
                )
        self._temp_files = remaining_temp_files

        # Clean up model (defer off GUI thread if a retained worker still holds it)
        model = self.deepforest
        self.deepforest = None
        if model is not None:
            if hasattr(model, "close") and callable(getattr(model, "close")):
                if retained_predict_worker is not None:
                    _retire_client_in_background(
                        model, wait_worker=retained_predict_worker
                    )
                else:
                    try:
                        model.close()
                    except Exception:
                        pass

    def closeEvent(self, event):
        """Handle close event."""
        self.cleanup()
        super().closeEvent(event)
