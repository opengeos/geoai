"""UniverSat integration module for GeoAI."""

import importlib.util
import os
import shutil
import subprocess
import sys
import threading
import warnings
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import rasterio
import torch
import torch.nn as nn
from sklearn.decomposition import PCA
from .utils import get_device

__all__ = [
    "load_universat_model",
    "UniverSatProcessor",
    "universat_inference",
    "get_tile_embedding",
    "get_pca_rgb",
    "universat_train",
]

# UniverSat repo cache and setup
UNIVERSAT_CACHE_DIR = os.path.expanduser("~/.cache/geoai/UniverSat")
UNIVERSAT_PINNED_COMMIT = "f6df2eec54955b0f7524cc95fe21a5e80c0239d9"
_src = os.path.join(UNIVERSAT_CACHE_DIR, "src")
_repo_ready = False
_setup_lock = threading.Lock()


_UNIVERSAT_HUBCONF_MODULE = "geoai._universat_hubconf"
_UNIVERSAT_MODALITY_MODULE = "geoai._universat_modality_registry"


def _load_module_from_path(module_name: str, file_path: str):
    """Load a Python module explicitly from a pinned checkout file path."""
    if not os.path.isfile(file_path):
        raise FileNotFoundError(f"Expected UniverSat module not found: {file_path}")
    spec = importlib.util.spec_from_file_location(module_name, file_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not create module spec for {file_path}")
    module = importlib.util.module_from_spec(spec)
    prev_mod = sys.modules.get(module_name)
    sys.modules[module_name] = module
    try:
        spec.loader.exec_module(module)
    except BaseException:
        if prev_mod is None:
            sys.modules.pop(module_name, None)
        else:
            sys.modules[module_name] = prev_mod
        raise
    return module


def _setup():
    global _repo_ready
    if _repo_ready:
        return
    with _setup_lock:
        if _repo_ready:
            return

        git = shutil.which("git")
        if not git:
            raise FileNotFoundError("git not found on PATH")

        if not os.path.exists(UNIVERSAT_CACHE_DIR):
            # Clone into a temporary sibling dir and atomically rename into
            # place, so an interrupted or failed clone never wedges the cache.
            tmp_dir = UNIVERSAT_CACHE_DIR + ".tmp"
            shutil.rmtree(tmp_dir, ignore_errors=True)
            os.makedirs(os.path.dirname(UNIVERSAT_CACHE_DIR), exist_ok=True)
            try:
                subprocess.run(
                    [
                        git,
                        "clone",
                        "--single-branch",
                        "https://github.com/gastruc/UniverSat.git",
                        tmp_dir,
                    ],
                    check=True,
                    timeout=300,
                )
                # pin to known working commit
                subprocess.run(
                    [
                        git,
                        "-C",
                        tmp_dir,
                        "checkout",
                        UNIVERSAT_PINNED_COMMIT,
                    ],
                    check=True,
                    timeout=60,
                )
                os.rename(tmp_dir, UNIVERSAT_CACHE_DIR)
            except BaseException:
                shutil.rmtree(tmp_dir, ignore_errors=True)
                raise
        else:
            head_proc = subprocess.run(
                [git, "-C", UNIVERSAT_CACHE_DIR, "rev-parse", "HEAD"],
                capture_output=True,
                text=True,
                timeout=30,
                check=False,
            )
            actual_commit = head_proc.stdout.strip()
            if head_proc.returncode != 0 or actual_commit != UNIVERSAT_PINNED_COMMIT:
                raise RuntimeError(
                    f"Cached UniverSat repository at '{UNIVERSAT_CACHE_DIR}' is at "
                    f"commit {actual_commit!r}, expected pinned commit "
                    f"{UNIVERSAT_PINNED_COMMIT!r}. Remove the cache directory and retry."
                )

        cache_src = os.path.join(UNIVERSAT_CACHE_DIR, "src")
        prev_path = list(sys.path)
        cache_paths = [UNIVERSAT_CACHE_DIR, cache_src]
        prev_modality = sys.modules.get(_UNIVERSAT_MODALITY_MODULE)
        prev_hubconf = sys.modules.get(_UNIVERSAT_HUBCONF_MODULE)

        # Temporarily place checkout directories first so internal UniverSat
        # imports resolve from the pinned repo, while loading hubconf and
        # modality_registry from explicit paths so earlier sys.path entries
        # cannot hijack them.
        sys.path[:] = cache_paths + [p for p in prev_path if p not in cache_paths]
        try:
            modality_mod = _load_module_from_path(
                _UNIVERSAT_MODALITY_MODULE,
                os.path.join(cache_src, "modality_registry.py"),
            )
            hubconf_mod = _load_module_from_path(
                _UNIVERSAT_HUBCONF_MODULE,
                os.path.join(UNIVERSAT_CACHE_DIR, "hubconf.py"),
            )
            universat_cls = getattr(hubconf_mod, "UniverSat", None)
            if universat_cls is None:
                raise ImportError(
                    "UniverSat class not found in "
                    f"{os.path.join(UNIVERSAT_CACHE_DIR, 'hubconf.py')}"
                )
            if not hasattr(modality_mod, "WAVELENGTHS"):
                raise ImportError(
                    "WAVELENGTHS not found in "
                    f"{os.path.join(cache_src, 'modality_registry.py')}"
                )
            wavelengths = modality_mod.WAVELENGTHS
        except BaseException:
            if prev_modality is None:
                sys.modules.pop(_UNIVERSAT_MODALITY_MODULE, None)
            else:
                sys.modules[_UNIVERSAT_MODALITY_MODULE] = prev_modality
            if prev_hubconf is None:
                sys.modules.pop(_UNIVERSAT_HUBCONF_MODULE, None)
            else:
                sys.modules[_UNIVERSAT_HUBCONF_MODULE] = prev_hubconf
            sys.path[:] = prev_path
            raise

        # Restore original sys.path ordering with checkout directories appended
        # so runtime lazy imports inside UniverSat still work without shadowing
        # earlier entries.
        restored = list(prev_path)
        for path in cache_paths:
            if path not in restored:
                restored.append(path)
        sys.path[:] = restored

        global UniverSat, hubconf, WAVELENGTHS
        UniverSat = universat_cls
        hubconf = hubconf_mod
        WAVELENGTHS = wavelengths

        _repo_ready = True


UniverSat = None
hubconf = None
WAVELENGTHS = None

TIME_SERIES_MODALITIES = {
    "s1",
    "s1-asc",
    "s1flair",
    "s2",
    "s2_4band",
    "s2l1c",
    "s2flair",
    "s2withaerosol",
    "s3",
    "l8",
    "l8forestnet",
    "l7",
    "alos",  # codespell:ignore alos
    "modis",
    "hls",
}


def load_universat_model(
    pretrained=True,
    size="base",
    device=None,
    eval_mode=True,
    model_name_or_path="g-astruc/UniverSat",
    **kwargs,
) -> nn.Module:
    """Load UniverSat model backbone."""
    _setup()
    model = (
        UniverSat.from_pretrained(model_name_or_path, **kwargs)
        if pretrained
        else hubconf.universat(pretrained=False, size=size, **kwargs)
    )
    model = model.to(device or get_device())
    return model.eval() if eval_mode else model


class UniverSatProcessor:
    """Processor class for UniverSat, handling GeoTIFFs, normalization, and inference."""

    def __init__(
        self,
        model: Optional[nn.Module] = None,
        model_name_or_path: str = "g-astruc/UniverSat",
        device=None,
        eval_mode=True,
        pretrained: bool = True,
        size: str = "base",
    ):
        _setup()
        self.device = device or get_device()
        self.model = (
            (model.to(self.device).eval() if eval_mode else model.to(self.device))
            if model
            else load_universat_model(
                device=self.device,
                eval_mode=eval_mode,
                model_name_or_path=model_name_or_path,
                pretrained=pretrained,
                size=size,
            )
        )
        self.registry_wavelengths = WAVELENGTHS

    def read_geotiff(self, file_path: str) -> Tuple[np.ndarray, Dict[str, Any]]:
        with rasterio.open(file_path) as src:
            return src.read(), src.meta

    def preprocess_image(
        self, img: np.ndarray, mod: str, scale: Optional[float] = None
    ) -> torch.Tensor:
        scale = scale if scale is not None else 1.0
        img_norm = img.astype(np.float32) / scale
        if mod in TIME_SERIES_MODALITIES and img_norm.ndim == 3:
            img_norm = np.expand_dims(img_norm, axis=0)
        return torch.tensor(img_norm, dtype=torch.float32)

    def _process_sample(
        self, sample: Dict[str, Any], mod: str, scale: Optional[float]
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        if (val := sample.get(mod)) is None:
            raise ValueError(f"Missing modality '{mod}'")
        if isinstance(val, str):
            img, _ = self.read_geotiff(val)
            t_val = self.preprocess_image(img, mod, scale)
        elif isinstance(val, torch.Tensor):
            t_val = val.float() / (scale if scale is not None else 1.0)
            if mod in TIME_SERIES_MODALITIES and t_val.ndim == 3:
                t_val = t_val.unsqueeze(0)
        else:
            t_val = self.preprocess_image(val, mod, scale)
        d_val = (
            torch.tensor(
                (
                    sample.get(f"{mod}_dates")
                    if sample.get(f"{mod}_dates") is not None
                    else [0] * t_val.shape[0]
                ),
                dtype=torch.long,
            )
            if mod in TIME_SERIES_MODALITIES or sample.get(f"{mod}_dates") is not None
            else None
        )
        return t_val, d_val

    def format_batch(
        self, samples: List[Dict[str, Any]], scales: Optional[Dict[str, float]] = None
    ) -> Dict[str, Any]:
        mods = list(set(k for s in samples for k in s if not str(k).endswith("_dates")))
        if not mods:
            raise ValueError(f"No recognized modalities in {samples}")

        batch = {}
        for mod in mods:
            processed = [
                self._process_sample(s, mod, (scales or {}).get(mod)) for s in samples
            ]
            batch[mod] = torch.stack([p[0] for p in processed]).to(self.device)
            if any(p[1] is not None for p in processed):
                batch[f"{mod}_dates"] = torch.stack([p[1] for p in processed]).to(
                    self.device
                )
        return batch

    def encode_raster(
        self,
        samples,
        patch_size=40.0,
        output_grid=None,
        normalize_scales=None,
        **kwargs,
    ):
        batch = self.format_batch(
            [samples] if isinstance(samples, dict) else samples, normalize_scales
        )
        return self.model.encode(
            batch, patch_size=patch_size, output_grid=output_grid, **kwargs
        )


def universat_inference(
    samples, patch_size=40.0, output_grid=None, device=None, **kwargs
):
    model_kwargs = {k: v for k, v in kwargs.items() if k in ["pretrained", "size"]}
    with torch.no_grad():
        return UniverSatProcessor(
            device=device, eval_mode=True, **model_kwargs
        ).encode_raster(
            samples,
            patch_size=patch_size,
            output_grid=output_grid,
            **{k: v for k, v in kwargs.items() if k not in model_kwargs},
        )


def get_tile_embedding(tokens: torch.Tensor) -> torch.Tensor:
    if tokens.ndim not in (2, 3):
        raise ValueError(f"Expected 2D or 3D tensor, got {tokens.shape}")
    return tokens.mean(dim=1 if tokens.ndim == 3 else 0)


def get_pca_rgb(tokens: torch.Tensor, is_batch: Optional[bool] = None) -> np.ndarray:
    """Project token embeddings onto their first three principal components as RGB.

    Args:
        tokens: Token embeddings. Accepted layouts are a single tile as
            ``(N, D)`` or ``(G, G, D)``, or a batch of tiles as ``(B, N, D)``
            or ``(B, G, G, D)``.
        is_batch: Disambiguates a 3D input, which is otherwise interpreted by
            comparing the first two dimensions. Pass ``False`` to force a
            single ``(G, G, D)`` tile or ``True`` to force a ``(B, N, D)``
            batch. When ``None`` (the default) a 3D tensor whose first two
            dimensions are equal is treated as a single tile, and a warning is
            emitted because ``(B, N, D)`` with ``B == N`` is equally plausible.

    Returns:
        Array of RGB values normalized to ``[0, 1]``, shaped ``(G, G, 3)`` for a
        single tile or ``(B, G, G, 3)`` for a batch. A batch is fitted with a
        single shared PCA so colors are comparable across tiles.
    """
    t = (
        tokens.detach().cpu().numpy()
        if isinstance(tokens, torch.Tensor)
        else np.asarray(tokens)
    )

    def _norm(p, g):
        p = p.reshape(g, g, 3)
        return (
            (p - p.min()) / (p.max() - p.min())
            if p.max() > p.min()
            else np.zeros_like(p)
        )

    if t.ndim == 2:
        g = int(t.shape[0] ** 0.5)
        return _norm(PCA(3).fit_transform(t.reshape(-1, t.shape[-1])), g)
    if t.ndim == 3 and (
        is_batch is False or (is_batch is None and t.shape[0] == t.shape[1])
    ):
        if is_batch is None:
            warnings.warn(
                f"Ambiguous 3D input {t.shape}: treating it as a single "
                f"({t.shape[0]}, {t.shape[0]}, {t.shape[-1]}) tile, but it could "
                f"equally be a batch of {t.shape[0]} tiles. Pass is_batch=False "
                "or is_batch=True to select explicitly.",
                UserWarning,
                stacklevel=2,
            )
        return _norm(PCA(3).fit_transform(t.reshape(-1, t.shape[-1])), t.shape[0])

    # batch: fit one PCA across all tiles for consistent colors
    grids = [int(s.shape[0] ** 0.5) if s.ndim == 2 else s.shape[0] for s in t]
    flat = np.concatenate([s.reshape(-1, s.shape[-1]) for s in t])
    pca = PCA(3).fit(flat)
    splits = np.cumsum([g * g for g in grids])[:-1]
    projected = np.split(pca.transform(flat), splits)
    return np.stack([_norm(p, g) for p, g in zip(projected, grids)])


def universat_train(
    experiment: str,
    overrides: Optional[List[str]] = None,
    project_root: Optional[str] = None,
):
    _setup()
    if not os.path.exists(p := UNIVERSAT_CACHE_DIR):
        raise FileNotFoundError("UniverSat repo not found.")
    subprocess.run(
        [sys.executable, os.path.join("src", "train.py"), f"exp={experiment}"]
        + (overrides or []),
        cwd=p,
        env={**os.environ, "PROJECT_ROOT": os.path.abspath(project_root or ".")},
        check=True,
    )
