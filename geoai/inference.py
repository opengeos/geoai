"""Memory-efficient tiled inference with blending and test-time augmentation.

Provides a generic sliding-window inference pipeline that works with any
PyTorch segmentation or regression model on GeoTIFF rasters.  Key features:

*   **Windowed I/O** -- reads tiles directly via rasterio windows,
    avoiding full-image input memory allocation.
*   **Multiple blending strategies** -- linear ramp, raised cosine, and spline
    windows for seamless tile stitching.
*   **D4 test-time augmentation** -- optional 8-fold augmentation using the
    dihedral group (identity, 3 rotations, horizontal flip, vertical flip,
    2 diagonal flips).

References:
    - Spline blending: https://github.com/Vooban/Smoothly-Blend-Image-Patches
    - GitHub issue: https://github.com/opengeos/geoai/issues/87
"""

from __future__ import annotations

import logging
import os
from enum import Enum
from typing import TYPE_CHECKING, Any, Callable, Dict, List, Optional, Tuple, Union

import numpy as np

if TYPE_CHECKING:
    import torch

logger = logging.getLogger(__name__)

__all__ = [
    "BlendMode",
    "create_weight_mask",
    "predict_geotiff",
    "predict_geotiff_superres",
    "d4_forward",
    "d4_inverse",
    "d4_tta_forward",
    "TiledRasterPredictor",
    "stream_predict_geotiff",
    "rank_uncertain_tiles",
]


class BlendMode(str, Enum):
    """Blending strategy for overlapping tile predictions.

    Attributes:
        NONE: Uniform averaging -- all pixels are weighted equally (1.0),
            so overlapping tiles are simply averaged without tapering.
        LINEAR: Linear ramp from 0 at edges to 1 at center.
        COSINE: Raised-cosine (Hann) taper in the overlap region.
        SPLINE: Powered raised-cosine taper for smooth transitions in
            the overlap zones. Requires ``overlap <= tile_size // 2``.
    """

    NONE = "none"
    LINEAR = "linear"
    COSINE = "cosine"
    SPLINE = "spline"


def _spline_window_1d(
    window_size: int,
    overlap: int,
    power: int = 2,
    taper_start: bool = True,
    taper_end: bool = True,
) -> np.ndarray:
    """Create a 1D spline window that tapers only in the overlap zones.

    The window is 1.0 in the non-overlapping centre and smoothly tapers
    to 0 at the edges using a raised half-cosine shaped by *power*.

    Args:
        window_size: Length of the window in pixels.
        overlap: Number of pixels in the overlap zone at each edge.
        power: Exponent applied to the taper. Higher values produce
            steeper roll-off near the edges.
        taper_start: Whether to taper the start of the window.
        taper_end: Whether to taper the end of the window.

    Returns:
        numpy.ndarray: 1D float64 array of shape ``(window_size,)``.
    """
    if overlap <= 0:
        return np.ones(window_size, dtype=np.float64)

    window = np.ones(window_size, dtype=np.float64)
    # Left taper: 0 .. overlap  ->  ramp from 0 to 1
    # Use endpoint=True so the taper reaches exactly 1.0, avoiding a
    # discontinuity at the boundary with the flat centre region.
    ramp = np.linspace(0.0, 1.0, overlap + 1, endpoint=True)[1:]
    # Apply half-cosine shaping then power for smoothness
    ramp = (0.5 * (1.0 - np.cos(np.pi * ramp))) ** power
    if taper_start:
        window[:overlap] = ramp
    # Right taper: mirror of left
    if taper_end:
        window[-overlap:] = ramp[::-1]
    return window


def _blend_weight_1d(
    size: int,
    overlap: int,
    mode: BlendMode,
    power: int,
    taper_start: bool = True,
    taper_end: bool = True,
) -> np.ndarray:
    """Create the 1D blending weights along one axis of a tile.

    Args:
        size: Length of the tile along this axis in pixels.
        overlap: Number of pixels of overlap between adjacent tiles.
        mode: Blending strategy.
        power: Exponent for spline mode.
        taper_start: Whether to taper the start of the axis.
        taper_end: Whether to taper the end of the axis.

    Returns:
        numpy.ndarray: 1D float32 array of shape ``(size,)``.
    """
    if overlap <= 1 or mode == BlendMode.NONE:
        return np.ones(size, dtype=np.float32)

    if mode in (BlendMode.LINEAR, BlendMode.COSINE):
        # Compute per-pixel distance from nearest tapered edge, capped at
        # overlap. np.minimum avoids write-order corruption when
        # overlap > size // 2.
        no_taper = np.full(size, overlap, dtype=np.float32)
        left = np.arange(size, dtype=np.float32) if taper_start else no_taper
        right = np.arange(size - 1, -1, -1, dtype=np.float32) if taper_end else no_taper
        dist = np.minimum(np.minimum(left, right), overlap) / overlap
        if mode == BlendMode.LINEAR:
            return dist
        # Raised-cosine taper of the same distance.
        return (0.5 * (1.0 - np.cos(np.pi * dist))).astype(np.float32)

    if mode == BlendMode.SPLINE:
        return _spline_window_1d(
            size, overlap, power=power, taper_start=taper_start, taper_end=taper_end
        ).astype(np.float32)

    raise ValueError(f"Unknown blend mode: {mode!r}")


def _tile_weight_mask(
    tile_size: int,
    overlap: int,
    mode: Union[str, BlendMode],
    power: int,
    top: bool,
    bottom: bool,
    left: bool,
    right: bool,
) -> np.ndarray:
    """Create the weight mask of one tile, tapered only towards its neighbours.

    A side on the border of the raster has no neighbouring tile to blend
    with, so it keeps full weight up to the edge. Tapering it would give the
    raster's edge pixels a weight of (almost) zero.

    Args:
        tile_size: Size of each square tile in pixels.
        overlap: Number of pixels of overlap between adjacent tiles.
        mode: Blending strategy.
        power: Exponent for spline mode.
        top: Whether another tile lies above this one.
        bottom: Whether another tile lies below this one.
        left: Whether another tile lies to the left of this one.
        right: Whether another tile lies to the right of this one.

    Returns:
        numpy.ndarray: Float32 array of shape ``(tile_size, tile_size)``.
    """
    mode = BlendMode(mode)
    rows = _blend_weight_1d(tile_size, overlap, mode, power, top, bottom)
    cols = _blend_weight_1d(tile_size, overlap, mode, power, left, right)
    return np.outer(rows, cols)


def create_weight_mask(
    tile_size: int,
    overlap: int,
    mode: Union[str, BlendMode] = BlendMode.SPLINE,
    power: int = 2,
) -> np.ndarray:
    """Create a 2D weight mask for blending overlapping tiles.

    Args:
        tile_size: Size of each square tile in pixels.
        overlap: Number of pixels of overlap between adjacent tiles.
        mode: Blending strategy. One of ``"none"``, ``"linear"``,
            ``"cosine"``, or ``"spline"``.
        power: Exponent for spline mode. Higher values concentrate
            weight toward the center. Ignored for other modes.

    Returns:
        numpy.ndarray: Float32 array of shape ``(tile_size, tile_size)``
            with values in ``[0, 1]``.

    Raises:
        ValueError: If *mode* is not a recognized blending strategy, or
            if *overlap* is negative or >= *tile_size*.

    Example:
        >>> from geoai.inference import create_weight_mask
        >>> mask = create_weight_mask(256, 64, mode="spline")
        >>> mask.shape
        (256, 256)
    """
    if overlap < 0 or overlap >= tile_size:
        raise ValueError(
            f"overlap must be >= 0 and < tile_size ({tile_size}), got {overlap}"
        )

    mode = BlendMode(mode)

    if mode == BlendMode.SPLINE and overlap > tile_size // 2:
        raise ValueError(
            f"For spline blending, overlap must be <= tile_size // 2 "
            f"({tile_size // 2}), got {overlap}. Use 'linear' or "
            f"'cosine' blending for larger overlaps."
        )

    w1d = _blend_weight_1d(tile_size, overlap, mode, power)
    return np.outer(w1d, w1d)


# ---------------------------------------------------------------------------
# D4 dihedral group test-time augmentation
# ---------------------------------------------------------------------------


def d4_forward(tensor: "torch.Tensor") -> List["torch.Tensor"]:
    """Apply all 8 D4 dihedral group transforms to a batch of images.

    The D4 group consists of the identity, three 90-degree rotations,
    horizontal flip, vertical flip, and two diagonal flips.

    Args:
        tensor: Input tensor of shape ``(B, C, H, W)``.

    Returns:
        list: List of 8 tensors, each of shape ``(B, C, H, W)``.
    """
    import torch  # noqa: F811

    return [
        tensor,  # identity
        torch.rot90(tensor, k=1, dims=[-2, -1]),
        torch.rot90(tensor, k=2, dims=[-2, -1]),
        torch.rot90(tensor, k=3, dims=[-2, -1]),
        torch.flip(tensor, dims=[-1]),  # horizontal flip
        torch.flip(tensor, dims=[-2]),  # vertical flip
        torch.flip(torch.rot90(tensor, k=1, dims=[-2, -1]), dims=[-1]),
        torch.flip(torch.rot90(tensor, k=1, dims=[-2, -1]), dims=[-2]),
    ]


def d4_inverse(tensors: List["torch.Tensor"]) -> List["torch.Tensor"]:
    """Apply the inverse D4 transforms to undo :func:`d4_forward`.

    Args:
        tensors: List of 8 tensors from :func:`d4_forward`, each of
            shape ``(B, C, H, W)``.

    Returns:
        list: List of 8 tensors, each transformed back to the original
            orientation.
    """
    import torch  # noqa: F811

    return [
        tensors[0],  # identity
        torch.rot90(tensors[1], k=3, dims=[-2, -1]),
        torch.rot90(tensors[2], k=2, dims=[-2, -1]),
        torch.rot90(tensors[3], k=1, dims=[-2, -1]),
        torch.flip(tensors[4], dims=[-1]),
        torch.flip(tensors[5], dims=[-2]),
        torch.rot90(torch.flip(tensors[6], dims=[-1]), k=3, dims=[-2, -1]),
        torch.rot90(torch.flip(tensors[7], dims=[-2]), k=3, dims=[-2, -1]),
    ]


def d4_tta_forward(
    model: "torch.nn.Module",
    batch: "torch.Tensor",
) -> "torch.Tensor":
    """Run inference with D4 test-time augmentation and average results.

    Applies all 8 D4 transforms, runs the model on each, inverts the
    transforms, and averages the predictions.  This can improve
    prediction quality at the cost of 8x compute.

    Args:
        model: PyTorch model that accepts ``(B, C, H, W)`` input and
            returns ``(B, num_classes, H, W)`` output.
        batch: Input tensor of shape ``(B, C, H, W)``.

    Returns:
        torch.Tensor: Averaged prediction tensor of shape
            ``(B, num_classes, H, W)``.
    """
    import torch  # noqa: F811

    augmented = d4_forward(batch)
    outputs = [model(aug) for aug in augmented]
    restored = d4_inverse(outputs)
    return torch.stack(restored).mean(dim=0)


# ---------------------------------------------------------------------------
# Default preprocessing
# ---------------------------------------------------------------------------


def _default_preprocess(tile: np.ndarray) -> np.ndarray:
    """Default preprocessing: cast to float32, scale uint8 to [0, 1].

    Args:
        tile: Array of shape ``(C, H, W)``.

    Returns:
        numpy.ndarray: Float32 array of shape ``(C, H, W)``.
    """
    tile = np.nan_to_num(tile.astype(np.float32), nan=0.0)
    if tile.size > 0 and tile.max() > 1.5:
        tile = tile / 255.0
    return tile


# ---------------------------------------------------------------------------
# Main inference function
# ---------------------------------------------------------------------------


def predict_geotiff(
    model: "torch.nn.Module",
    input_raster: str,
    output_raster: str,
    tile_size: int = 256,
    overlap: int = 64,
    batch_size: int = 4,
    input_bands: Optional[List[int]] = None,
    num_classes: int = 1,
    output_dtype: str = "float32",
    output_nodata: float = -9999.0,
    blend_mode: Union[str, BlendMode] = "spline",
    blend_power: int = 2,
    tta: bool = False,
    preprocess_fn: Optional[Callable[..., np.ndarray]] = None,
    postprocess_fn: Optional[Callable[..., np.ndarray]] = None,
    device: Optional[str] = None,
    compress: str = "lzw",
    verbose: bool = True,
) -> str:
    """Run tiled inference on a GeoTIFF with blending and optional TTA.

    Reads tiles from *input_raster* using rasterio windowed I/O, runs
    each batch through *model*, blends overlapping predictions with the
    chosen weight mask, and writes results to *output_raster*.  Memory
    usage is proportional to ``batch_size * tile_size**2`` for input
    reads rather than the full image.

    Args:
        model: PyTorch model accepting ``(B, C, H, W)`` float tensors
            and returning ``(B, num_classes, H, W)`` predictions.
        input_raster: Path to the input GeoTIFF file.
        output_raster: Path to save the output GeoTIFF.
        tile_size: Size of square tiles in pixels.
        overlap: Overlap between adjacent tiles in pixels. Using overlap
            with blending weights eliminates tile-boundary artefacts.
            Higher values give smoother results at the cost of more
            computation.
        batch_size: Number of tiles per forward pass.
        input_bands: 1-based band indices to read. If None, reads all
            bands.
        num_classes: Number of output channels/classes from the model.
            Use 1 for regression or binary segmentation.
        output_dtype: NumPy dtype string for the output raster (e.g.,
            ``"float32"``, ``"uint8"``).
        output_nodata: NoData value for the output raster.
        blend_mode: Blending strategy: ``"none"``, ``"linear"``,
            ``"cosine"``, or ``"spline"``.
        blend_power: Exponent for spline blending (ignored for other
            modes).
        tta: If True, apply D4 test-time augmentation. Increases
            compute by 8x but can improve prediction quality.
        preprocess_fn: Optional callable ``(np.ndarray) -> np.ndarray``
            applied to each tile after reading (e.g., normalization).
            Input shape is ``(C, H, W)``.  If None, tiles are cast to
            float32 and divided by 255 when values exceed 1.5.
        postprocess_fn: Optional callable ``(np.ndarray) -> np.ndarray``
            applied to the final blended output array of shape
            ``(num_classes, H, W)`` before writing (e.g., argmax for
            classification).  If None, no post-processing is applied.
        device: PyTorch device string (e.g., ``"cuda"``, ``"cpu"``).
            Auto-detected if None.
        compress: Compression for the output GeoTIFF.
        verbose: Print progress information.

    Returns:
        str: Path to the output raster.

    Raises:
        FileNotFoundError: If *input_raster* does not exist.
        ValueError: If *overlap* >= *tile_size* or *overlap* < 0.

    Example:
        >>> from geoai.inference import predict_geotiff
        >>> predict_geotiff(
        ...     model=my_model,
        ...     input_raster="input.tif",
        ...     output_raster="output.tif",
        ...     tile_size=256,
        ...     overlap=64,
        ...     blend_mode="spline",
        ...     tta=False,
        ... )
        'output.tif'
    """
    import torch
    import rasterio
    from rasterio.windows import Window
    from .progress import tqdm

    from geoai._raster_profile import _use_geotiff_driver
    from geoai.utils import get_device

    # ---- validation ----
    if not os.path.exists(input_raster):
        raise FileNotFoundError(f"Input raster not found: {input_raster}")

    if overlap < 0 or overlap >= tile_size:
        raise ValueError(
            f"overlap must be >= 0 and < tile_size ({tile_size}), got {overlap}"
        )

    # Validate output_nodata fits the chosen output_dtype
    out_dt = np.dtype(output_dtype)
    if np.issubdtype(out_dt, np.integer):
        info = np.iinfo(out_dt)
        if not (info.min <= output_nodata <= info.max):
            raise ValueError(
                f"output_nodata={output_nodata} is outside the valid range "
                f"[{info.min}, {info.max}] for output_dtype='{output_dtype}'. "
                f"Choose a nodata value that fits the dtype (e.g., 0 or 255 "
                f"for uint8)."
            )

    if device is None:
        device = get_device()
    else:
        device = torch.device(device)

    preprocess = preprocess_fn if preprocess_fn is not None else _default_preprocess
    stride = tile_size - overlap

    # ---- validate the blending settings ----
    create_weight_mask(tile_size, overlap, mode=blend_mode, power=blend_power)
    # Weight masks keyed by which sides of a tile face another tile.
    weight_masks: Dict[Tuple[bool, bool, bool, bool], np.ndarray] = {}

    model.to(device)
    model.eval()

    with rasterio.open(input_raster) as src:
        height = src.height
        width = src.width
        profile = src.profile.copy()

        if input_bands is None:
            input_bands = list(range(1, src.count + 1))

        if verbose:
            logger.info(
                "Input raster: %dx%d, %d bands", width, height, len(input_bands)
            )
            logger.info(
                "Tile size: %d, overlap: %d, stride: %d", tile_size, overlap, stride
            )

        # ---- allocate output accumulators ----
        output_sum = np.zeros((num_classes, height, width), dtype=np.float64)
        weight_sum = np.zeros((1, height, width), dtype=np.float64)

        # ---- build tile grid ----
        tiles: List[Tuple[int, int, int, int]] = []
        for row in range(0, height, stride):
            for col in range(0, width, stride):
                row_end = min(row + tile_size, height)
                col_end = min(col + tile_size, width)
                # Pull start back so the tile is tile_size when possible
                row_start = max(0, row_end - tile_size)
                col_start = max(0, col_end - tile_size)
                tiles.append((row_start, col_start, row_end, col_end))

        # Deduplicate tiles that map to the same position at boundaries
        tiles = list(dict.fromkeys(tiles))

        if verbose:
            logger.info("Total tiles: %d", len(tiles))

        # ---- process in batches ----
        iterator = range(0, len(tiles), batch_size)
        if verbose:
            iterator = tqdm(iterator, desc="Running inference")

        for batch_start in iterator:
            batch_end = min(batch_start + batch_size, len(tiles))
            batch_tiles = tiles[batch_start:batch_end]

            # Read tiles via windowed I/O
            batch_images = []
            batch_actual_sizes: List[Tuple[int, int]] = []

            for row_start, col_start, row_end, col_end in batch_tiles:
                actual_h = row_end - row_start
                actual_w = col_end - col_start
                batch_actual_sizes.append((actual_h, actual_w))

                window = Window(col_start, row_start, actual_w, actual_h)
                tile_data = src.read(input_bands, window=window).astype(np.float32)

                # Pad undersized edge tiles
                if actual_h != tile_size or actual_w != tile_size:
                    padded = np.zeros(
                        (len(input_bands), tile_size, tile_size),
                        dtype=np.float32,
                    )
                    padded[:, :actual_h, :actual_w] = tile_data
                    tile_data = padded

                tile_data = preprocess(tile_data)
                batch_images.append(tile_data)

            batch_tensor = torch.from_numpy(np.stack(batch_images)).to(device)

            # Inference
            with torch.no_grad():
                if tta:
                    preds = d4_tta_forward(model, batch_tensor)
                else:
                    preds = model(batch_tensor)

            preds = preds.cpu().numpy()

            # Validate model output shape on first batch
            if batch_start == 0:
                pred_channels = preds.shape[1] if preds.ndim == 4 else 1
                if pred_channels != num_classes:
                    raise ValueError(
                        f"Model output has {pred_channels} channels but "
                        f"num_classes={num_classes}. Set num_classes to "
                        f"match the model output."
                    )

            # Handle models that return (B, H, W) instead of (B, 1, H, W)
            if preds.ndim == 3:
                preds = preds[:, np.newaxis, :, :]

            # Accumulate with blending
            for i, (row_start, col_start, row_end, col_end) in enumerate(batch_tiles):
                actual_h, actual_w = batch_actual_sizes[i]
                pred = preds[i]  # (num_classes, tile_size, tile_size)

                # Taper only the sides that face another tile
                sides = (
                    row_start > 0,
                    row_end < height,
                    col_start > 0,
                    col_end < width,
                )
                if sides not in weight_masks:
                    weight_masks[sides] = _tile_weight_mask(
                        tile_size, overlap, blend_mode, blend_power, *sides
                    )

                # Crop to actual tile dimensions
                pred_crop = pred[:, :actual_h, :actual_w]
                weight_crop = weight_masks[sides][:actual_h, :actual_w]

                # Accumulate weighted prediction and weights
                output_sum[:, row_start:row_end, col_start:col_end] += (
                    pred_crop * weight_crop[np.newaxis, :, :]
                )
                weight_sum[:, row_start:row_end, col_start:col_end] += weight_crop[
                    np.newaxis, :, :
                ]

    # ---- normalize by weights ----
    # No epsilon: it would pull pixels whose weights sum to a small value
    # toward 0. Pixels without any weight get output_nodata.
    # valid mask is (1, H, W); NumPy broadcasts it against (num_classes, H, W)
    valid = weight_sum > 0  # (1, H, W)
    output_array = np.where(
        valid,
        output_sum / np.where(valid, weight_sum, 1.0),
        output_nodata,
    ).astype(np.float32)

    # ---- postprocess ----
    if postprocess_fn is not None:
        output_array = postprocess_fn(output_array)

    # ---- write output ----
    output_dir = os.path.dirname(os.path.abspath(output_raster))
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)

    out_count = output_array.shape[0] if output_array.ndim == 3 else 1
    profile.pop("photometric", None)
    _use_geotiff_driver(profile)
    profile.update(
        count=out_count,
        dtype=output_dtype,
        nodata=output_nodata,
        compress=compress,
    )

    with rasterio.open(output_raster, "w", **profile) as dst:
        if output_array.ndim == 3:
            for band_idx in range(out_count):
                dst.write(output_array[band_idx].astype(output_dtype), band_idx + 1)
        else:
            dst.write(output_array.astype(output_dtype), 1)

    if verbose:
        logger.info("Output saved to: %s", output_raster)
        logger.info("Output dimensions: %dx%d", width, height)

    return output_raster


def predict_geotiff_superres(
    model: "torch.nn.Module",
    input_raster: str,
    output_raster: str,
    scale: int,
    tile_size: int = 256,
    overlap: int = 64,
    batch_size: int = 4,
    input_bands: Optional[List[int]] = None,
    num_classes: int = 1,
    output_dtype: str = "float32",
    output_nodata: float = -9999.0,
    blend_mode: Union[str, BlendMode] = "spline",
    blend_power: int = 2,
    tta: bool = False,
    preprocess_fn: Optional[Callable[..., np.ndarray]] = None,
    postprocess_fn: Optional[Callable[..., np.ndarray]] = None,
    device: Optional[str] = None,
    compress: str = "lzw",
    verbose: bool = True,
) -> str:
    """Run tiled super-resolution inference and write a higher-resolution GeoTIFF.

    This is similar to :func:`predict_geotiff`, but it assumes *model* outputs
    predictions at a higher spatial resolution than the input (e.g., ESRGAN).

    The input tiles are read on the low-resolution grid. Model outputs are
    blended on a high-resolution grid of size ``(height*scale, width*scale)``
    with a correspondingly updated affine transform (pixel sizes divided by
    *scale*).

    Args:
        model: PyTorch model accepting ``(B, C, H, W)`` and returning
            ``(B, num_classes, H*scale, W*scale)``.
        input_raster: Path to the low-resolution input GeoTIFF.
        output_raster: Path to save the high-resolution output GeoTIFF.
        scale: Super-resolution scale factor.
        tile_size: Low-resolution tile size in pixels.
        overlap: Low-resolution overlap in pixels.
        batch_size: Number of tiles per forward pass.
        input_bands: 1-based band indices to read. If None, reads all bands.
        num_classes: Number of output channels/classes from the model.
        output_dtype: NumPy dtype string for the output raster.
        output_nodata: NoData value for the output raster.
        blend_mode: Blending strategy on the *high-resolution* grid.
        blend_power: Exponent for spline blending.
        tta: If True, apply D4 test-time augmentation.
        preprocess_fn: Callable applied to each LR tile of shape ``(C, H, W)``.
        postprocess_fn: Callable applied to the final HR output array.
        device: PyTorch device string (e.g. "cuda" or "cpu").
        compress: Compression for the output GeoTIFF.
        verbose: Print progress information.

    Returns:
        str: Path to the output raster.
    """
    import torch
    import rasterio
    from rasterio.windows import Window
    from .progress import tqdm

    from geoai._raster_profile import _use_geotiff_driver
    from geoai.utils import get_device

    if scale <= 0:
        raise ValueError(f"scale must be > 0, got {scale}")

    if not os.path.exists(input_raster):
        raise FileNotFoundError(f"Input raster not found: {input_raster}")

    if overlap < 0 or overlap >= tile_size:
        raise ValueError(
            f"overlap must be >= 0 and < tile_size ({tile_size}), got {overlap}"
        )

    out_dt = np.dtype(output_dtype)
    if np.issubdtype(out_dt, np.integer):
        info = np.iinfo(out_dt)
        if not (info.min <= output_nodata <= info.max):
            raise ValueError(
                f"output_nodata={output_nodata} is outside the valid range "
                f"[{info.min}, {info.max}] for output_dtype='{output_dtype}'."
            )

    if device is None:
        device = get_device()
    else:
        device = torch.device(device)

    preprocess = preprocess_fn if preprocess_fn is not None else _default_preprocess
    stride = tile_size - overlap

    hr_tile_size = tile_size * scale
    hr_overlap = overlap * scale
    hr_stride = stride * scale

    # Validate the blending settings on the HR grid.
    create_weight_mask(hr_tile_size, hr_overlap, mode=blend_mode, power=blend_power)
    # HR weight masks keyed by which sides of a tile face another tile.
    weight_masks_hr: Dict[Tuple[bool, bool, bool, bool], np.ndarray] = {}

    model.to(device)
    model.eval()

    with rasterio.open(input_raster) as src:
        height = src.height
        width = src.width
        profile = src.profile.copy()

        if input_bands is None:
            input_bands = list(range(1, src.count + 1))

        hr_height = height * scale
        hr_width = width * scale

        # Update transform: keep origin and scale the full affine so any
        # rotation/shear terms remain consistent for the higher-resolution grid.
        t = src.transform
        hr_transform = t * rasterio.Affine.scale(1 / scale, 1 / scale)

        if verbose:
            print(f"Input raster: {width}x{height}, {len(input_bands)} bands")
            print(
                f"Super-res scale: {scale} -> output {hr_width}x{hr_height} (px sizes / {scale})"
            )
            print(
                f"LR tile size: {tile_size}, LR overlap: {overlap}, LR stride: {stride}"
            )
            print(
                f"HR tile size: {hr_tile_size}, HR overlap: {hr_overlap}, HR stride: {hr_stride}"
            )

        output_sum = np.zeros((num_classes, hr_height, hr_width), dtype=np.float64)
        weight_sum = np.zeros((1, hr_height, hr_width), dtype=np.float64)

        tiles: List[Tuple[int, int, int, int]] = []
        for row in range(0, height, stride):
            for col in range(0, width, stride):
                row_end = min(row + tile_size, height)
                col_end = min(col + tile_size, width)
                row_start = max(0, row_end - tile_size)
                col_start = max(0, col_end - tile_size)
                tiles.append((row_start, col_start, row_end, col_end))
        tiles = list(dict.fromkeys(tiles))

        iterator = range(0, len(tiles), batch_size)
        if verbose:
            iterator = tqdm(iterator, desc="Running super-res inference")

        for batch_start in iterator:
            batch_end = min(batch_start + batch_size, len(tiles))
            batch_tiles = tiles[batch_start:batch_end]

            batch_images = []
            batch_actual_sizes: List[Tuple[int, int]] = []
            batch_positions: List[Tuple[int, int]] = []

            for row_start, col_start, row_end, col_end in batch_tiles:
                actual_h = row_end - row_start
                actual_w = col_end - col_start
                batch_actual_sizes.append((actual_h, actual_w))
                batch_positions.append((row_start, col_start))

                window = Window(col_start, row_start, actual_w, actual_h)
                tile_data = src.read(input_bands, window=window).astype(np.float32)

                if actual_h != tile_size or actual_w != tile_size:
                    padded = np.zeros(
                        (len(input_bands), tile_size, tile_size), dtype=np.float32
                    )
                    padded[:, :actual_h, :actual_w] = tile_data
                    tile_data = padded

                tile_data = preprocess(tile_data)
                batch_images.append(tile_data)

            batch_tensor = torch.from_numpy(np.stack(batch_images)).to(device)

            with torch.no_grad():
                if tta:
                    preds = d4_tta_forward(model, batch_tensor)
                else:
                    preds = model(batch_tensor)

            preds = preds.cpu().numpy()

            if batch_start == 0:
                if preds.ndim != 4:
                    raise ValueError(
                        f"Expected model output (B, C, H, W), got shape {preds.shape}"
                    )
                if preds.shape[1] != num_classes:
                    raise ValueError(
                        f"Model output has {preds.shape[1]} channels but num_classes={num_classes}"
                    )
                expected_hr_tile_size = tile_size * scale
                if (
                    preds.shape[2] != expected_hr_tile_size
                    or preds.shape[3] != expected_hr_tile_size
                ):
                    raise ValueError(
                        "Model output spatial dimensions "
                        f"{preds.shape[2]}x{preds.shape[3]} do not match the expected "
                        f"{expected_hr_tile_size}x{expected_hr_tile_size} for "
                        f"tile_size={tile_size} and scale={scale}"
                    )

            for i, (actual_h, actual_w) in enumerate(batch_actual_sizes):
                row_start, col_start = batch_positions[i]
                hr_row_start = row_start * scale
                hr_col_start = col_start * scale
                hr_row_end = hr_row_start + (actual_h * scale)
                hr_col_end = hr_col_start + (actual_w * scale)

                pred_tile = preds[i]

                # Taper only the sides that face another tile
                sides = (
                    row_start > 0,
                    row_start + actual_h < height,
                    col_start > 0,
                    col_start + actual_w < width,
                )
                if sides not in weight_masks_hr:
                    weight_masks_hr[sides] = _tile_weight_mask(
                        hr_tile_size, hr_overlap, blend_mode, blend_power, *sides
                    ).astype(np.float64)

                # Crop to the actual edge-tile size on HR grid
                pred_crop = pred_tile[:, : actual_h * scale, : actual_w * scale]
                weight_crop = weight_masks_hr[sides][
                    : actual_h * scale, : actual_w * scale
                ]

                output_sum[:, hr_row_start:hr_row_end, hr_col_start:hr_col_end] += (
                    pred_crop * weight_crop[np.newaxis, :, :]
                )
                weight_sum[
                    :, hr_row_start:hr_row_end, hr_col_start:hr_col_end
                ] += weight_crop[np.newaxis, :, :]

    # No epsilon: it would pull pixels whose weights sum to a small value
    # toward 0. Pixels without any weight get output_nodata.
    valid = weight_sum > 0
    output_array = np.where(
        valid,
        output_sum / np.where(valid, weight_sum, 1.0),
        output_nodata,
    ).astype(np.float32)

    if postprocess_fn is not None:
        output_array = postprocess_fn(output_array)

    output_dir = os.path.dirname(output_raster)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)

    out_count = output_array.shape[0] if output_array.ndim == 3 else 1
    _use_geotiff_driver(profile)
    profile.update(
        height=hr_height,
        width=hr_width,
        transform=hr_transform,
        count=out_count,
        dtype=output_dtype,
        nodata=output_nodata,
        compress=compress,
    )

    output_array_to_write = np.asarray(output_array, dtype=output_dtype)

    with rasterio.open(output_raster, "w", **profile) as dst:
        if out_count == 1:
            dst.write(
                (
                    output_array_to_write[0]
                    if output_array_to_write.ndim == 3
                    else output_array_to_write
                ),
                1,
            )
        else:
            dst.write(output_array_to_write)

    if verbose:
        print(f"Output saved to: {output_raster}")
        print(f"Output dimensions: {hr_width}x{hr_height}")

    return output_raster


# ===========================================================================
# Row-strip streaming out-of-core tiled inference engine
# ===========================================================================


def _amp_autocast_context(device: "torch.device", use_amp: bool):
    """Return a safe torch.amp.autocast context for CUDA, MPS, or CPU bfloat16."""
    import contextlib
    import torch

    if not use_amp:
        return contextlib.nullcontext()

    dev_type = torch.device(device).type
    if dev_type == "cuda":
        return torch.amp.autocast(device_type="cuda", dtype=torch.float16)
    if dev_type == "cpu":
        return torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16)
    if dev_type == "mps":
        try:
            return torch.amp.autocast(device_type="mps", dtype=torch.float16)
        except (RuntimeError, ValueError, TypeError):
            return contextlib.nullcontext()
    return contextlib.nullcontext()


def _resolve_tta_views(tta: Union[bool, int]) -> int:
    """Resolve ``tta`` parameter to number of dihedral views (1, 4, or 8)."""
    if isinstance(tta, bool):
        return 8 if tta else 1
    if isinstance(tta, int) and tta in (0, 1, 4, 8):
        return 1 if tta == 0 else tta
    raise ValueError(f"tta must be False, True, 1, 4, or 8, got {tta!r}.")


def _tta_forward_views(batch: "torch.Tensor", n_views: int) -> List["torch.Tensor"]:
    """Generate 1, 4, or 8 dihedral TTA views of a (B, C, H, W) tensor."""
    import torch

    if n_views == 1:
        return [batch]
    if n_views == 4:
        return [
            batch,
            torch.rot90(batch, k=1, dims=[-2, -1]),
            torch.rot90(batch, k=2, dims=[-2, -1]),
            torch.rot90(batch, k=3, dims=[-2, -1]),
        ]
    return d4_forward(batch)


def _tta_inverse_views(
    outputs: List["torch.Tensor"], n_views: int
) -> List["torch.Tensor"]:
    """Invert 1, 4, or 8 dihedral TTA views back to the original orientation."""
    import torch

    if n_views == 1:
        return outputs
    if n_views == 4:
        return [
            outputs[0],
            torch.rot90(outputs[1], k=3, dims=[-2, -1]),
            torch.rot90(outputs[2], k=2, dims=[-2, -1]),
            torch.rot90(outputs[3], k=1, dims=[-2, -1]),
        ]
    return d4_inverse(outputs)


def _numpy_softmax(logits: np.ndarray, axis: int = 0) -> np.ndarray:
    """Numerically stable NumPy softmax along ``axis``."""
    shifted = logits - np.max(logits, axis=axis, keepdims=True)
    exp_vals = np.exp(shifted)
    return exp_vals / np.sum(exp_vals, axis=axis, keepdims=True)


def _numpy_sigmoid(logits: np.ndarray) -> np.ndarray:
    """Numerically stable NumPy sigmoid."""
    clipped = np.clip(logits, -88.0, 88.0)
    return 1.0 / (1.0 + np.exp(-clipped))


def _is_nan_scalar(val: Any) -> bool:
    """Return True if ``val`` is a NaN scalar (including NumPy float scalars)."""
    try:
        return bool(np.isnan(val))
    except (TypeError, ValueError):
        return False


def _resolve_bigtiff_option(
    bigtiff: Union[str, bool],
    width: int,
    height: int,
    count: int,
    dtype: str,
    block_size: int,
) -> str:
    """Resolve GDAL ``BIGTIFF`` creation option for a tiled GeoTIFF output.

    For ``"auto"``, estimates the padded uncompressed byte footprint and
    selects ``"YES"`` when it approaches or exceeds the 4 GiB classic TIFF
    limit, while retaining classic TIFF (``"NO"``) for small outputs.
    """
    if isinstance(bigtiff, bool):
        return "YES" if bigtiff else "NO"
    policy = str(bigtiff).strip().lower()
    if policy in ("yes", "no", "if_needed", "if_safer"):
        return policy.upper()
    if policy == "auto":
        itemsize = int(np.dtype(dtype).itemsize)
        padded_w = ((int(width) + block_size - 1) // block_size) * block_size
        padded_h = ((int(height) + block_size - 1) // block_size) * block_size
        est_bytes = padded_w * padded_h * int(count) * itemsize
        # Classic TIFF tops out at 4 GiB; leave headroom for IFDs and compression overhead.
        classic_limit_bytes = int(3.5 * (1024**3))
        return "YES" if est_bytes >= classic_limit_bytes else "NO"
    raise ValueError(
        f"Unsupported bigtiff policy: {bigtiff!r}. "
        "Use 'auto', 'yes', 'no', 'if_needed', 'if_safer', or a boolean."
    )


def _atomic_write_json(path: str, payload: Dict) -> None:
    """Atomically write a JSON file via unique temp file and os.replace."""
    import json
    import tempfile

    abs_path = os.path.abspath(path)
    parent = os.path.dirname(abs_path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    tmp_path: Optional[str] = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=parent or ".",
            prefix=f".{os.path.basename(abs_path)}.",
            suffix=".tmp",
            delete=False,
        ) as fh:
            tmp_path = fh.name
            json.dump(payload, fh, indent=2)
        os.replace(tmp_path, abs_path)
        tmp_path = None
    finally:
        if tmp_path is not None and os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass


def _atomic_write_npz(path: str, **arrays: np.ndarray) -> None:
    """Atomically write a NumPy ``.npz`` archive via unique temp file and os.replace."""
    import tempfile

    abs_path = os.path.abspath(path)
    parent = os.path.dirname(abs_path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(
        dir=parent or ".",
        prefix=f".{os.path.basename(abs_path)}.",
        suffix=".tmp.npz",
    )
    os.close(fd)
    try:
        np.savez(tmp_path, **arrays)
        os.replace(tmp_path, abs_path)
        tmp_path = ""
    finally:
        if tmp_path and os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass


def _stable_digest_update(hasher: Any, obj: Any, seen: set[int]) -> None:
    """Feed a deterministic, cross-process representation of ``obj`` into ``hasher``."""
    import functools

    if obj is None:
        hasher.update(b"None;")
        return
    if isinstance(obj, bool):
        hasher.update(b"bool:1;" if obj else b"bool:0;")
        return
    if isinstance(obj, int):
        hasher.update(f"int:{obj};".encode("utf-8"))
        return
    if isinstance(obj, float):
        hasher.update(f"float:{repr(obj)};".encode("utf-8"))
        return
    if isinstance(obj, str):
        data = obj.encode("utf-8")
        hasher.update(f"str:{len(data)}:".encode("utf-8"))
        hasher.update(data)
        hasher.update(b";")
        return
    if isinstance(obj, (bytes, bytearray)):
        hasher.update(f"bytes:{len(obj)}:".encode("utf-8"))
        hasher.update(bytes(obj))
        hasher.update(b";")
        return
    if isinstance(obj, np.ndarray):
        arr = np.ascontiguousarray(obj)
        hasher.update(f"ndarray:{arr.shape}:{arr.dtype.str}:".encode("utf-8"))
        hasher.update(arr.tobytes())
        hasher.update(b";")
        return

    obj_id = id(obj)
    if obj_id in seen:
        hasher.update(b"cycle;")
        return
    seen.add(obj_id)
    try:
        # Handle torch.Tensor without requiring an unconditional top-level torch import
        if hasattr(obj, "detach") and hasattr(obj, "cpu") and hasattr(obj, "numpy"):
            try:
                t_arr = np.ascontiguousarray(obj.detach().cpu().numpy())
                hasher.update(
                    f"tensor:{t_arr.shape}:{t_arr.dtype.str}:".encode("utf-8")
                )
                hasher.update(t_arr.tobytes())
                hasher.update(b";")
                return
            except Exception:
                pass

        if isinstance(obj, dict):
            hasher.update(b"dict:{")
            for k in sorted(
                obj.keys(), key=lambda item: (type(item).__name__, str(item))
            ):
                _stable_digest_update(hasher, k, seen)
                hasher.update(b":")
                _stable_digest_update(hasher, obj[k], seen)
                hasher.update(b",")
            hasher.update(b"};")
            return
        if isinstance(obj, (list, tuple)):
            tag = b"list:[" if isinstance(obj, list) else b"tuple:("
            hasher.update(tag)
            for item in obj:
                _stable_digest_update(hasher, item, seen)
                hasher.update(b",")
            hasher.update(b"];")
            return
        if isinstance(obj, (set, frozenset)):
            hasher.update(b"set:{")
            for item in sorted(obj, key=lambda x: (type(x).__name__, str(x))):
                _stable_digest_update(hasher, item, seen)
                hasher.update(b",")
            hasher.update(b"};")
            return
        if isinstance(obj, functools.partial):
            hasher.update(b"partial:")
            _stable_digest_update(hasher, obj.func, seen)
            _stable_digest_update(hasher, obj.args, seen)
            _stable_digest_update(hasher, obj.keywords, seen)
            return
        if callable(obj):
            mod = getattr(obj, "__module__", "") or ""
            qual = getattr(obj, "__qualname__", type(obj).__qualname__) or ""
            hasher.update(f"callable:{mod}.{qual}:".encode("utf-8"))
            code = getattr(obj, "__code__", None)
            if code is not None:
                hasher.update(code.co_code)
                for const in code.co_consts:
                    if hasattr(const, "co_code"):
                        hasher.update(const.co_code)
                    else:
                        _stable_digest_update(hasher, const, seen)
                defaults = getattr(obj, "__defaults__", None)
                if defaults is not None:
                    _stable_digest_update(hasher, defaults, seen)
                kwdefaults = getattr(obj, "__kwdefaults__", None)
                if kwdefaults is not None:
                    _stable_digest_update(hasher, kwdefaults, seen)
                closure = getattr(obj, "__closure__", None)
                if closure:
                    for name, cell in zip(code.co_freevars, closure):
                        hasher.update(f"free:{name}=".encode("utf-8"))
                        try:
                            _stable_digest_update(hasher, cell.cell_contents, seen)
                        except ValueError:
                            hasher.update(b"<empty>;")
            elif hasattr(obj, "__dict__"):
                _stable_digest_update(hasher, vars(obj), seen)
            return

        cls = type(obj)
        hasher.update(f"obj:{cls.__module__}.{cls.__qualname__}:".encode("utf-8"))
        if hasattr(obj, "__dict__") and vars(obj):
            _stable_digest_update(hasher, vars(obj), seen)
        else:
            r = repr(obj)
            if " at 0x" not in r:
                hasher.update(r.encode("utf-8", errors="replace"))
    finally:
        seen.discard(obj_id)


def _fingerprint_model(model: Any) -> str:
    """Compute a stable cross-process SHA-256 fingerprint of model class and weights."""
    import hashlib

    hasher = hashlib.sha256()
    cls = type(model)
    hasher.update(f"{cls.__module__}.{cls.__qualname__};".encode("utf-8"))
    if hasattr(model, "state_dict") and callable(model.state_dict):
        state = model.state_dict()
        for key in sorted(state.keys()):
            val = state[key]
            hasher.update(f"k:{key}:".encode("utf-8"))
            if hasattr(val, "detach") and hasattr(val, "cpu"):
                import torch
                from torch.nn.parameter import (
                    UninitializedBuffer,
                    UninitializedParameter,
                )

                if isinstance(val, (UninitializedParameter, UninitializedBuffer)):
                    raise ValueError(
                        f"Cannot compute checkpoint fingerprint for uninitialized "
                        f"lazy parameter/buffer '{key}'. Run a dummy forward pass "
                        "to initialize lazy modules before checkpointed inference."
                    )

                t_cpu = val.detach().cpu()
                if getattr(t_cpu, "is_sparse", False):
                    t_c = t_cpu.coalesce()
                    idx_t = t_c.indices().contiguous()
                    val_t = t_c.values().contiguous()
                    idx_b = (
                        idx_t.reshape(-1).view(torch.uint8).numpy().tobytes()
                        if idx_t.numel() > 0
                        else b""
                    )
                    val_b = (
                        val_t.reshape(-1).view(torch.uint8).numpy().tobytes()
                        if val_t.numel() > 0
                        else b""
                    )
                    hasher.update(
                        f"sparse:{t_c.layout}:{tuple(t_c.shape)}:{t_c.dtype}:"
                        f"{len(idx_b)}:{len(val_b)}:".encode("utf-8")
                    )
                    hasher.update(idx_b)
                    hasher.update(val_b)
                else:
                    t_cpu = t_cpu.contiguous()
                    raw_bytes = (
                        t_cpu.reshape(-1).view(torch.uint8).numpy().tobytes()
                        if t_cpu.numel() > 0
                        else b""
                    )
                    hasher.update(
                        f"{tuple(t_cpu.shape)}:{t_cpu.dtype}:{len(raw_bytes)}:".encode(
                            "utf-8"
                        )
                    )
                    hasher.update(raw_bytes)
            else:
                _stable_digest_update(hasher, val, set())
            hasher.update(b";")
    return hasher.hexdigest()


def _fingerprint_callable(fn: Optional[Callable[..., Any]]) -> Optional[str]:
    """Compute a stable cross-process SHA-256 fingerprint of a callback and its config."""
    if fn is None:
        return None
    import hashlib

    hasher = hashlib.sha256()
    _stable_digest_update(hasher, fn, set())
    return hasher.hexdigest()


def _compute_tile_ranges(
    length: int, tile_size: int, stride: int
) -> List[Tuple[int, int]]:
    """Compute deduplicated ``(start, end)`` tile spans covering ``[0, length)``."""
    ranges: List[Tuple[int, int]] = []
    for pos in range(0, length, stride):
        end = min(pos + tile_size, length)
        start = max(0, end - tile_size)
        pair = (start, end)
        if not ranges or ranges[-1] != pair:
            ranges.append(pair)
    return ranges


class TiledRasterPredictor:
    """Out-of-core row-strip streaming tiled inference engine for GeoTIFFs.

    Maintains a bounded rolling ring buffer of height ``tile_size`` rather than
    allocating full-raster accumulators in RAM. As each row strip finishes and
    rows are no longer overlapped by any subsequent strip, finalized rows are
    written incrementally to tiled GeoTIFF blocks.

    Supports smooth blending (linear, cosine/Hann, spline, or none), 4x/8x
    dihedral test-time augmentation (averaged in probability space for
    classification/segmentation), AMP autocast on CUDA/MPS/CPU, source nodata
    masking and propagation, atomic strip-level checkpointing/resume, and
    per-pixel uncertainty maps (Shannon entropy, binary entropy, or TTA
    variance).

    Args:
        model: PyTorch model accepting ``(B, C, H, W)`` float tensors and
            returning ``(B, num_classes, H, W)`` (or ``(B, H, W)``) tensors.
        tile_size: Square tile size in pixels. Defaults to 256.
        overlap: Overlap between adjacent tiles in pixels. Defaults to 64.
        batch_size: Number of tiles per forward pass. Defaults to 4.
        num_classes: Number of output channels/classes from ``model``.
            Defaults to 1.
        task: Task type controlling TTA probability averaging and uncertainty
            computation. One of ``"auto"``, ``"multiclass"``, ``"binary"``,
            ``"segmentation"``, or ``"regression"``. Defaults to ``"auto"``.
        blend_mode: Blending strategy (``"none"``, ``"linear"``, ``"cosine"``,
            or ``"spline"``). Defaults to ``"cosine"``.
        blend_power: Exponent for spline blending. Defaults to 2.
        tta: Test-time augmentation mode: ``False``/``1`` (disabled), ``4``
            (4x rotations), or ``True``/``8`` (8x D4 dihedral). Defaults to
            False.
        use_amp: Enable ``torch.amp.autocast`` safely gated by device type
            (float16 on CUDA/MPS, bfloat16 on CPU). Defaults to False.
        from_logits: Whether model outputs are raw logits (True) or already
            probabilities (False) when computing probabilities and entropy.
            Defaults to True.
        preprocess_fn: Optional callable ``(C, H, W) -> (C, H, W)`` applied to
            each tile before inference.
        postprocess_fn: Optional callable applied to each finalized row strip
            of shape ``(num_classes, strip_h, width)`` before writing.
        device: PyTorch device string or ``torch.device``. Auto-detected if
            None.
        compress: GeoTIFF compression codec. Defaults to ``"lzw"``.
        block_size: Internal GeoTIFF tile block size (multiple of 16).
            Defaults to 256.
        bigtiff: BigTIFF creation policy for prediction and uncertainty
            GeoTIFFs. One of ``"auto"`` (default; selects ``"YES"`` when the
            uncompressed output approaches 4 GiB and ``"NO"`` for smaller
            outputs), ``"yes"``, ``"no"``, ``"if_needed"``, ``"if_safer"``, or
            a boolean.
        verbose: Whether to display progress bars and log summary messages.
            Defaults to True.
    """

    def __init__(
        self,
        model: "torch.nn.Module",
        tile_size: int = 256,
        overlap: int = 64,
        batch_size: int = 4,
        num_classes: int = 1,
        task: str = "auto",
        blend_mode: Union[str, BlendMode] = "cosine",
        blend_power: int = 2,
        tta: Union[bool, int] = False,
        use_amp: bool = False,
        from_logits: bool = True,
        preprocess_fn: Optional[Callable[..., np.ndarray]] = None,
        postprocess_fn: Optional[Callable[..., np.ndarray]] = None,
        device: Optional[Union[str, "torch.device"]] = None,
        compress: str = "lzw",
        block_size: int = 256,
        bigtiff: Union[str, bool] = "auto",
        verbose: bool = True,
    ) -> None:
        if tile_size <= 0:
            raise ValueError(f"tile_size must be > 0, got {tile_size}")
        if overlap < 0 or overlap >= tile_size:
            raise ValueError(
                f"overlap must be >= 0 and < tile_size ({tile_size}), got {overlap}"
            )
        if batch_size <= 0:
            raise ValueError(f"batch_size must be > 0, got {batch_size}")
        if num_classes <= 0:
            raise ValueError(f"num_classes must be > 0, got {num_classes}")

        task_norm = str(task).lower()
        if task_norm not in (
            "auto",
            "multiclass",
            "binary",
            "segmentation",
            "regression",
        ):
            raise ValueError(
                f"Unsupported task: {task!r}. Use 'auto', 'multiclass', "
                "'binary', 'segmentation', or 'regression'."
            )

        # Validate blend and bigtiff settings upfront
        create_weight_mask(tile_size, overlap, mode=blend_mode, power=blend_power)
        tta_views = _resolve_tta_views(tta)
        _resolve_bigtiff_option(bigtiff, 16, 16, 1, "float32", 16)

        self.model = model
        self.tile_size = int(tile_size)
        self.overlap = int(overlap)
        self.stride = self.tile_size - self.overlap
        self.batch_size = int(batch_size)
        self.num_classes = int(num_classes)
        self.task = task_norm
        self.blend_mode = BlendMode(blend_mode)
        self.blend_power = int(blend_power)
        self.tta_views = tta_views
        self.use_amp = bool(use_amp)
        self.from_logits = bool(from_logits)
        self.preprocess_fn = preprocess_fn
        self.postprocess_fn = postprocess_fn
        self.device = device
        self.compress = compress
        self.block_size = max(16, (int(block_size) // 16) * 16)
        self.bigtiff = bigtiff
        self.verbose = bool(verbose)

    def _resolved_task(self) -> str:
        """Resolve ``'auto'`` and ``'segmentation'`` to concrete task modes."""
        if self.task == "auto":
            return "multiclass" if self.num_classes > 1 else "regression"
        if self.task == "segmentation":
            return "multiclass" if self.num_classes > 1 else "binary"
        return self.task

    def _forward_batch(
        self,
        batch_tensor: "torch.Tensor",
        device: "torch.device",
        resolved_task: str,
        need_tta_variance: bool,
    ) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        """Run a single batch with optional AMP and 4x/8x TTA.

        Returns:
            Tuple ``(preds_np, var_np)`` where ``preds_np`` has shape
            ``(B, C, H, W)`` and ``var_np`` has shape ``(B, H, W)`` (or None).
        """
        import torch

        use_prob_tta = (
            self.tta_views > 1
            and self.from_logits
            and resolved_task in ("multiclass", "binary")
        )

        with torch.no_grad():
            with _amp_autocast_context(device, self.use_amp):
                if self.tta_views == 1:
                    out = self.model(batch_tensor)
                    if out.ndim == 3:
                        out = out.unsqueeze(1)
                    preds_np = out.detach().float().cpu().numpy()
                    return preds_np, None

                aug_views = _tta_forward_views(batch_tensor, self.tta_views)
                raw_outputs = []
                for view in aug_views:
                    view_out = self.model(view)
                    if view_out.ndim == 3:
                        view_out = view_out.unsqueeze(1)
                    view_out = view_out.float()
                    if use_prob_tta:
                        finite_view = torch.isfinite(view_out)
                        if resolved_task == "multiclass":
                            finite_px = finite_view.all(dim=1, keepdim=True)
                            view_out = torch.softmax(view_out, dim=1)
                            view_out = torch.where(
                                finite_px,
                                view_out,
                                torch.full_like(view_out, float("nan")),
                            )
                        elif resolved_task == "binary":
                            view_out = torch.sigmoid(view_out)
                            view_out = torch.where(
                                finite_view,
                                view_out,
                                torch.full_like(view_out, float("nan")),
                            )
                    raw_outputs.append(view_out)

                restored = _tta_inverse_views(raw_outputs, self.tta_views)
                stacked = torch.stack(restored, dim=0)  # (K, B, C, H, W)
                # Avoid float32 intermediate-sum overflow on large finite predictions
                if stacked.device.type == "mps":
                    mean_pred = (stacked / float(self.tta_views)).sum(dim=0)
                else:
                    mean_pred = stacked.mean(dim=0, dtype=torch.float64).float()
                var_np: Optional[np.ndarray] = None
                if need_tta_variance:
                    var_tensor = stacked.var(dim=0, unbiased=False)  # (B, C, H, W)
                    var_np = var_tensor.mean(dim=1).detach().cpu().numpy()
                preds_np = mean_pred.detach().cpu().numpy()
                return preds_np, var_np

    def _compute_strip_uncertainty(
        self,
        strip_pred: np.ndarray,
        valid_mask_2d: np.ndarray,
        resolved_task: str,
        tta_prob_applied: bool,
        unc_var_slice: Optional[np.ndarray],
        weight_slice_2d: np.ndarray,
        uncertainty_nodata: float,
    ) -> np.ndarray:
        """Compute per-pixel uncertainty map for one finalized row strip."""
        if resolved_task == "multiclass":
            finite_pred = np.all(np.isfinite(strip_pred), axis=0)
            if tta_prob_applied or not self.from_logits:
                probs = np.clip(strip_pred.astype(np.float64), 0.0, 1.0)
                prob_sum = np.sum(probs, axis=0, keepdims=True)
                probs = np.where(
                    prob_sum > 0,
                    probs / np.where(prob_sum > 0, prob_sum, 1.0),
                    1.0 / strip_pred.shape[0],
                )
            else:
                probs = _numpy_softmax(strip_pred.astype(np.float64), axis=0)
            finite_probs = finite_pred & np.all(np.isfinite(probs), axis=0)
            safe_p = np.where(probs > 0.0, probs, 1.0)
            unc = -np.sum(np.where(probs > 0.0, probs * np.log(safe_p), 0.0), axis=0)
            unc = np.maximum(unc, 0.0)
            effective_valid = valid_mask_2d & finite_probs & np.isfinite(unc)
        elif resolved_task == "binary":
            finite_pred = np.isfinite(strip_pred[0])
            if tta_prob_applied or not self.from_logits:
                p = np.clip(strip_pred[0].astype(np.float64), 0.0, 1.0)
            else:
                p = np.clip(_numpy_sigmoid(strip_pred[0].astype(np.float64)), 0.0, 1.0)
            q = 1.0 - p
            term_p = np.where(p > 0.0, p * np.log(np.where(p > 0.0, p, 1.0)), 0.0)
            term_q = np.where(q > 0.0, q * np.log(np.where(q > 0.0, q, 1.0)), 0.0)
            unc = -(term_p + term_q)
            unc = np.maximum(unc, 0.0)
            effective_valid = (
                valid_mask_2d & finite_pred & np.isfinite(p) & np.isfinite(unc)
            )
        else:
            if unc_var_slice is not None:
                unc = np.where(
                    weight_slice_2d > 0,
                    unc_var_slice / np.where(weight_slice_2d > 0, weight_slice_2d, 1.0),
                    0.0,
                )
            else:
                unc = np.zeros(valid_mask_2d.shape, dtype=np.float32)
            finite_pred = np.all(np.isfinite(strip_pred), axis=0)
            effective_valid = valid_mask_2d & finite_pred & np.isfinite(unc)

        return np.where(effective_valid, unc, uncertainty_nodata).astype(np.float32)

    def predict(
        self,
        input_raster: str,
        output_raster: str,
        input_bands: Optional[List[int]] = None,
        output_dtype: str = "float32",
        output_nodata: float = -9999.0,
        uncertainty_path: Optional[str] = None,
        uncertainty_nodata: float = -9999.0,
        checkpoint_path: Optional[str] = None,
        resume: bool = False,
        nodata: Optional[float] = None,
    ) -> str:
        """Run memory-bounded row-strip streaming inference on ``input_raster``.

        Args:
            input_raster: Path to the input GeoTIFF file.
            output_raster: Path to write the tiled output GeoTIFF.
            input_bands: Optional 1-based band indices to read. Defaults to all
                bands.
            output_dtype: NumPy dtype string for ``output_raster``. Defaults to
                ``"float32"``.
            output_nodata: NoData value for ``output_raster``. Defaults to
                ``-9999.0``.
            uncertainty_path: Optional path to write a single-band float32
                per-pixel uncertainty GeoTIFF (Shannon entropy for multi-class,
                binary entropy for binary segmentation, or TTA variance for
                regression).
            uncertainty_nodata: NoData value for ``uncertainty_path``. Defaults
                to ``-9999.0``.
            checkpoint_path: Optional path to a JSON checkpoint file storing
                completed row-strip indices atomically so interrupted runs can
                resume cleanly.
            resume: If True and ``checkpoint_path`` exists, resume from the
                next uncompleted row strip. Defaults to False.
            nodata: Optional explicit input nodata value overriding
                ``src.nodata``. Any pixel where at least one selected input
                band is non-finite or equals the effective nodata value is
                masked as NoData in the output and uncertainty rasters.

        Returns:
            Path to the written ``output_raster``.
        """
        import json
        import rasterio
        import torch
        from rasterio.windows import Window

        from geoai.utils import get_device
        from .progress import tqdm

        if not os.path.exists(input_raster):
            raise FileNotFoundError(f"Input raster not found: {input_raster}")

        carry_path = f"{checkpoint_path}.carry.npz" if checkpoint_path else None
        path_roles: List[Tuple[str, str]] = [
            ("input_raster", input_raster),
            ("output_raster", output_raster),
        ]
        if uncertainty_path is not None:
            path_roles.append(("uncertainty_path", uncertainty_path))
        if checkpoint_path is not None:
            path_roles.append(("checkpoint_path", checkpoint_path))
            if carry_path is not None:
                path_roles.append(("carry_path", carry_path))

        seen_realpaths: Dict[str, Tuple[str, str]] = {}
        for role_name, raw_path in path_roles:
            real_p = os.path.realpath(os.path.abspath(raw_path))
            if real_p in seen_realpaths:
                prev_role, prev_path = seen_realpaths[real_p]
                raise ValueError(
                    f"{prev_role} and {role_name} must resolve to distinct "
                    f"file paths, got {prev_path!r} and {raw_path!r}."
                )
            seen_realpaths[real_p] = (role_name, raw_path)

        out_dt = np.dtype(output_dtype)
        if np.issubdtype(out_dt, np.integer):
            info = np.iinfo(out_dt)
            if _is_nan_scalar(output_nodata) or not (
                info.min <= output_nodata <= info.max
            ):
                raise ValueError(
                    f"output_nodata={output_nodata} is outside the valid range "
                    f"[{info.min}, {info.max}] for output_dtype='{output_dtype}'."
                )

        if self.device is None:
            device = get_device()
        else:
            device = torch.device(self.device)

        preprocess = (
            self.preprocess_fn
            if self.preprocess_fn is not None
            else _default_preprocess
        )
        resolved_task = self._resolved_task()
        tta_prob_applied = (
            self.tta_views > 1
            and self.from_logits
            and resolved_task in ("multiclass", "binary")
        )
        need_tta_variance = (
            uncertainty_path is not None
            and resolved_task == "regression"
            and self.tta_views > 1
        )
        if (
            uncertainty_path is not None
            and resolved_task == "regression"
            and self.tta_views == 1
        ):
            logger.warning(
                "Regression uncertainty requested with tta disabled; "
                "enable tta=4 or tta=8 for non-zero TTA variance maps."
            )

        self.model.to(device)
        self.model.eval()

        weight_masks: Dict[Tuple[bool, bool, bool, bool], np.ndarray] = {}
        carry_path = f"{checkpoint_path}.carry.npz" if checkpoint_path else None

        with rasterio.open(input_raster) as src:
            height = src.height
            width = src.width
            src_profile = src.profile.copy()
            src_nodata = nodata if nodata is not None else src.nodata

            if input_bands is None:
                input_bands = list(range(1, src.count + 1))

            row_ranges = _compute_tile_ranges(height, self.tile_size, self.stride)
            col_ranges = _compute_tile_ranges(width, self.tile_size, self.stride)
            num_strips = len(row_ranges)

            # Ring buffer height is bounded strictly by tile_size (<= height);
            # accumulate in float64 so overlapping large finite float32 predictions
            # cannot overflow to inf before dividing by weight_sum.
            buf_h = min(self.tile_size, height)
            output_sum = np.zeros((self.num_classes, buf_h, width), dtype=np.float64)
            weight_sum = np.zeros((1, buf_h, width), dtype=np.float64)
            nodata_buf = np.zeros((buf_h, width), dtype=bool)
            unc_var_sum = (
                np.zeros((buf_h, width), dtype=np.float64)
                if need_tta_variance
                else None
            )

            # Build canonical job metadata so resume validates identity and settings
            def _norm_nodata_meta(val: Any) -> Any:
                if val is None:
                    return None
                if _is_nan_scalar(val):
                    return "nan"
                return float(val)

            in_real = os.path.realpath(os.path.abspath(input_raster))
            out_real = os.path.realpath(os.path.abspath(output_raster))
            unc_real = (
                os.path.realpath(os.path.abspath(uncertainty_path))
                if uncertainty_path is not None
                else None
            )
            in_stat = os.stat(in_real)
            expected_job: Dict[str, Any] = {
                "input_raster": in_real,
                "input_size": int(in_stat.st_size),
                "input_mtime_ns": int(in_stat.st_mtime_ns),
                "output_raster": out_real,
                "uncertainty_path": unc_real,
                "height": height,
                "width": width,
                "input_bands": [int(b) for b in input_bands],
                "tile_size": self.tile_size,
                "overlap": self.overlap,
                "num_classes": self.num_classes,
                "num_strips": num_strips,
                "task": resolved_task,
                "blend_mode": self.blend_mode.value,
                "blend_power": self.blend_power,
                "tta_views": self.tta_views,
                "use_amp": self.use_amp,
                "from_logits": self.from_logits,
                "output_dtype": str(out_dt),
                "output_nodata": _norm_nodata_meta(output_nodata),
                "uncertainty_nodata": _norm_nodata_meta(uncertainty_nodata),
                "nodata": _norm_nodata_meta(src_nodata),
                "has_preprocess_fn": self.preprocess_fn is not None,
                "has_postprocess_fn": self.postprocess_fn is not None,
            }
            if checkpoint_path is not None:
                expected_job["model_fingerprint"] = _fingerprint_model(self.model)
                expected_job["preprocess_fingerprint"] = _fingerprint_callable(
                    self.preprocess_fn
                )
                expected_job["postprocess_fingerprint"] = _fingerprint_callable(
                    self.postprocess_fn
                )

            def _checkpoint_matches(ckpt_data: Dict[str, Any]) -> bool:
                ckpt_in = ckpt_data.get("input_raster")
                ckpt_out = ckpt_data.get("output_raster")
                if not isinstance(ckpt_in, str) or not isinstance(ckpt_out, str):
                    return False
                if os.path.realpath(os.path.abspath(ckpt_in)) != in_real:
                    return False
                if os.path.realpath(os.path.abspath(ckpt_out)) != out_real:
                    return False
                ckpt_unc = ckpt_data.get("uncertainty_path")
                if ckpt_unc is not None:
                    if (
                        not isinstance(ckpt_unc, str)
                        or os.path.realpath(os.path.abspath(ckpt_unc)) != unc_real
                    ):
                        return False
                elif unc_real is not None:
                    return False

                is_v2 = "next_strip" in ckpt_data
                required_keys = (
                    list(expected_job.keys())
                    if is_v2
                    else [
                        "height",
                        "width",
                        "tile_size",
                        "overlap",
                        "num_classes",
                        "num_strips",
                    ]
                )
                for key in required_keys:
                    if key in ("input_raster", "output_raster", "uncertainty_path"):
                        continue
                    if ckpt_data.get(key) != expected_job[key]:
                        return False
                if not is_v2:
                    for key, expected_val in expected_job.items():
                        if key in (
                            "input_raster",
                            "output_raster",
                            "uncertainty_path",
                        ):
                            continue
                        if key in ckpt_data and ckpt_data[key] != expected_val:
                            return False
                return True

            # Resolve checkpoint resume state
            start_strip = 0
            resuming_files = False

            if resume and checkpoint_path and os.path.isfile(checkpoint_path):
                try:
                    with open(checkpoint_path, "r", encoding="utf-8") as fh:
                        ckpt = json.load(fh)
                except (json.JSONDecodeError, OSError, ValueError):
                    ckpt = None
                if (
                    isinstance(ckpt, dict)
                    and _checkpoint_matches(ckpt)
                    and os.path.isfile(output_raster)
                    and (uncertainty_path is None or os.path.isfile(uncertainty_path))
                ):
                    next_idx: Optional[int] = None
                    if "next_strip" in ckpt:
                        raw_next = ckpt["next_strip"]
                        if (
                            isinstance(raw_next, int)
                            and not isinstance(raw_next, bool)
                            and 0 <= raw_next <= num_strips
                        ):
                            next_idx = raw_next
                    elif "completed_strips" in ckpt:
                        raw_completed = ckpt["completed_strips"]
                        if isinstance(raw_completed, list) and all(
                            isinstance(s, int) and not isinstance(s, bool)
                            for s in raw_completed
                        ):
                            # Legacy list-format checkpoint: find contiguous prefix in one O(N) pass
                            completed_set = set(raw_completed)
                            cand_idx = 0
                            while cand_idx in completed_set:
                                cand_idx += 1
                            if 0 <= cand_idx <= num_strips:
                                next_idx = cand_idx

                    if next_idx is None:
                        logger.warning(
                            "Checkpoint %s has invalid progress metadata; "
                            "starting a fresh run.",
                            checkpoint_path,
                        )
                    elif next_idx > 0:
                        start_strip = next_idx
                        if start_strip >= num_strips:
                            if self.verbose:
                                logger.info(
                                    "All %d strips already completed per checkpoint %s.",
                                    num_strips,
                                    checkpoint_path,
                                )
                            return output_raster
                        resuming_files = True
                else:
                    logger.warning(
                        "Checkpoint %s does not match the requested inference job; "
                        "starting a fresh run.",
                        checkpoint_path,
                    )

            out_dir = os.path.dirname(os.path.abspath(output_raster))
            if out_dir:
                os.makedirs(out_dir, exist_ok=True)
            if uncertainty_path:
                unc_dir = os.path.dirname(os.path.abspath(uncertainty_path))
                if unc_dir:
                    os.makedirs(unc_dir, exist_ok=True)

            dst = None
            unc_dst = None
            validated_shape = False

            def _invalidate_checkpoint_files() -> None:
                for ck_file in (checkpoint_path, carry_path):
                    if ck_file and os.path.isfile(ck_file):
                        try:
                            os.remove(ck_file)
                        except OSError:
                            pass

            def _open_outputs(out_count: int) -> None:
                nonlocal dst, unc_dst
                if dst is not None:
                    return
                if resuming_files:
                    dst = rasterio.open(output_raster, "r+")
                    if uncertainty_path:
                        unc_dst = rasterio.open(uncertainty_path, "r+")
                    return

                # Invalidate any previous checkpoint/carry artifacts before replacing
                # outputs so a crash during a fresh run cannot resurrect stale state.
                _invalidate_checkpoint_files()

                out_profile = src_profile.copy()
                for key in (
                    "photometric",
                    "blockxsize",
                    "blockysize",
                    "interleave",
                    "bigtiff",
                    "BIGTIFF",
                ):
                    out_profile.pop(key, None)
                out_bigtiff = _resolve_bigtiff_option(
                    self.bigtiff,
                    width,
                    height,
                    out_count,
                    output_dtype,
                    self.block_size,
                )
                out_profile.update(
                    driver="GTiff",
                    count=out_count,
                    dtype=output_dtype,
                    nodata=output_nodata,
                    compress=self.compress,
                    tiled=True,
                    blockxsize=self.block_size,
                    blockysize=self.block_size,
                    BIGTIFF=out_bigtiff,
                )
                dst = rasterio.open(output_raster, "w", **out_profile)

                if uncertainty_path:
                    unc_profile = src_profile.copy()
                    for key in (
                        "photometric",
                        "blockxsize",
                        "blockysize",
                        "interleave",
                        "bigtiff",
                        "BIGTIFF",
                    ):
                        unc_profile.pop(key, None)
                    unc_bigtiff = _resolve_bigtiff_option(
                        self.bigtiff,
                        width,
                        height,
                        1,
                        "float32",
                        self.block_size,
                    )
                    unc_profile.update(
                        driver="GTiff",
                        count=1,
                        dtype="float32",
                        nodata=uncertainty_nodata,
                        compress=self.compress,
                        tiled=True,
                        blockxsize=self.block_size,
                        blockysize=self.block_size,
                        BIGTIFF=unc_bigtiff,
                    )
                    unc_dst = rasterio.open(uncertainty_path, "w", **unc_profile)

            def _run_strip_into_buffer(
                strip_idx: int,
                target_buf_row0: int,
            ) -> None:
                """Run all tiles in ``strip_idx`` and accumulate rows >= target_buf_row0."""
                nonlocal validated_shape
                r_start, r_end = row_ranges[strip_idx]
                strip_tiles = [
                    (r_start, c_start, r_end, c_end) for c_start, c_end in col_ranges
                ]

                for b_start in range(0, len(strip_tiles), self.batch_size):
                    b_tiles = strip_tiles[b_start : b_start + self.batch_size]
                    batch_images = []
                    batch_meta: List[
                        Tuple[int, int, int, int, int, int, np.ndarray]
                    ] = []

                    for row_start, col_start, row_end, col_end in b_tiles:
                        actual_h = row_end - row_start
                        actual_w = col_end - col_start
                        win = Window(col_start, row_start, actual_w, actual_h)
                        raw_tile = src.read(input_bands, window=win)

                        if np.issubdtype(raw_tile.dtype, np.floating):
                            tile_nd = ~np.isfinite(raw_tile).all(axis=0)
                        else:
                            tile_nd = np.zeros((actual_h, actual_w), dtype=bool)
                        if src_nodata is not None and not _is_nan_scalar(src_nodata):
                            tile_nd |= (raw_tile == src_nodata).any(axis=0)

                        # Record nodata for pixels that fall inside current ring window
                        clip_r0 = max(row_start, target_buf_row0)
                        if clip_r0 < row_end:
                            src_r_off = clip_r0 - row_start
                            dst_r_off = clip_r0 - target_buf_row0
                            h_write = row_end - clip_r0
                            nodata_buf[
                                dst_r_off : dst_r_off + h_write, col_start:col_end
                            ] |= tile_nd[src_r_off : src_r_off + h_write, :]

                        # Skip forward pass for tiles that are 100% nodata
                        if bool(np.all(tile_nd)):
                            continue

                        if self.preprocess_fn is not None:
                            # Preserve native input precision (e.g. uint32) and NoData
                            # values through custom preprocessing, then apply the
                            # zero fill in model-input space after preprocessing.
                            tile_in = raw_tile
                            if actual_h != self.tile_size or actual_w != self.tile_size:
                                padded = np.zeros(
                                    (len(input_bands), self.tile_size, self.tile_size),
                                    dtype=raw_tile.dtype,
                                )
                                padded[:, :actual_h, :actual_w] = raw_tile
                                tile_in = padded
                            tile_proc = np.asarray(
                                preprocess(tile_in), dtype=np.float32
                            ).copy()
                            pad_nd = np.ones(
                                (self.tile_size, self.tile_size), dtype=bool
                            )
                            pad_nd[:actual_h, :actual_w] = tile_nd
                            if bool(np.any(pad_nd)):
                                tile_proc[:, pad_nd] = 0.0
                            tile_proc = np.nan_to_num(
                                tile_proc, nan=0.0, posinf=0.0, neginf=0.0
                            )
                        else:
                            tile_f32 = raw_tile.astype(np.float32, copy=True)
                            if bool(np.any(tile_nd)):
                                tile_f32[:, tile_nd] = 0.0
                            tile_f32 = np.nan_to_num(
                                tile_f32, nan=0.0, posinf=0.0, neginf=0.0
                            )

                            if actual_h != self.tile_size or actual_w != self.tile_size:
                                padded = np.zeros(
                                    (len(input_bands), self.tile_size, self.tile_size),
                                    dtype=np.float32,
                                )
                                padded[:, :actual_h, :actual_w] = tile_f32
                                tile_f32 = padded

                            tile_proc = preprocess(tile_f32)
                        batch_images.append(tile_proc)
                        batch_meta.append(
                            (
                                row_start,
                                col_start,
                                row_end,
                                col_end,
                                actual_h,
                                actual_w,
                                tile_nd,
                            )
                        )

                    if not batch_images:
                        continue

                    batch_tensor = torch.from_numpy(np.stack(batch_images)).to(device)
                    preds_np, var_np = self._forward_batch(
                        batch_tensor, device, resolved_task, need_tta_variance
                    )

                    if not validated_shape:
                        if preds_np.shape[1] != self.num_classes:
                            raise ValueError(
                                f"Model output has {preds_np.shape[1]} channels but "
                                f"num_classes={self.num_classes}. Set num_classes to "
                                "match the model output."
                            )
                        validated_shape = True

                    for i, (
                        row_start,
                        col_start,
                        row_end,
                        col_end,
                        actual_h,
                        actual_w,
                        _tile_nd,
                    ) in enumerate(batch_meta):
                        sides = (
                            row_start > 0,
                            row_end < height,
                            col_start > 0,
                            col_end < width,
                        )
                        if sides not in weight_masks:
                            weight_masks[sides] = _tile_weight_mask(
                                self.tile_size,
                                self.overlap,
                                self.blend_mode,
                                self.blend_power,
                                *sides,
                            )

                        clip_r0 = max(row_start, target_buf_row0)
                        if clip_r0 >= row_end:
                            continue
                        src_r_off = clip_r0 - row_start
                        dst_r_off = clip_r0 - target_buf_row0
                        h_write = row_end - clip_r0

                        pred_crop = preds_np[
                            i, :, src_r_off : src_r_off + h_write, :actual_w
                        ].astype(np.float64, copy=False)
                        w_crop = weight_masks[sides][
                            src_r_off : src_r_off + h_write, :actual_w
                        ].astype(np.float64, copy=False)

                        w_3d = w_crop[np.newaxis, :, :]
                        weighted_pred = np.zeros_like(pred_crop, dtype=np.float64)
                        np.multiply(
                            pred_crop, w_3d, out=weighted_pred, where=w_3d > 0.0
                        )
                        output_sum[
                            :, dst_r_off : dst_r_off + h_write, col_start:col_end
                        ] += weighted_pred
                        weight_sum[
                            :, dst_r_off : dst_r_off + h_write, col_start:col_end
                        ] += w_3d
                        if unc_var_sum is not None and var_np is not None:
                            var_crop = var_np[
                                i, src_r_off : src_r_off + h_write, :actual_w
                            ].astype(np.float64, copy=False)
                            weighted_var = np.zeros_like(var_crop, dtype=np.float64)
                            np.multiply(
                                var_crop, w_crop, out=weighted_var, where=w_crop > 0.0
                            )
                            unc_var_sum[
                                dst_r_off : dst_r_off + h_write, col_start:col_end
                            ] += weighted_var

            # Restore carry-over ring buffer on resume
            buf_row0 = (
                row_ranges[start_strip][0] if start_strip < num_strips else height
            )
            if resuming_files and start_strip > 0:
                restored_carry = False
                if carry_path and os.path.isfile(carry_path):
                    try:
                        with np.load(carry_path) as carry:
                            required_keys = {
                                "buf_row0",
                                "keep_h",
                                "output_sum",
                                "weight_sum",
                                "nodata_buf",
                            }
                            if unc_var_sum is not None:
                                required_keys.add("unc_var_sum")
                            if not required_keys.issubset(set(carry.files)):
                                raise KeyError(
                                    f"Missing carry keys: {sorted(required_keys - set(carry.files))}"
                                )
                            if int(carry["buf_row0"]) == buf_row0:
                                expected_keep_h = max(
                                    0, row_ranges[start_strip - 1][1] - buf_row0
                                )
                                kh = int(carry["keep_h"])
                                if kh != expected_keep_h or not (0 <= kh <= buf_h):
                                    raise ValueError(
                                        f"Carry keep_h={kh} does not match expected "
                                        f"pending overlap {expected_keep_h} (buf_h={buf_h})"
                                    )
                                if kh > 0:
                                    c_out = carry["output_sum"]
                                    c_w = carry["weight_sum"]
                                    c_nd = carry["nodata_buf"]
                                    if (
                                        c_out.shape != (self.num_classes, kh, width)
                                        or c_w.shape != (1, kh, width)
                                        or c_nd.shape != (kh, width)
                                    ):
                                        raise ValueError("Carry array shape mismatch")
                                    if unc_var_sum is not None and carry[
                                        "unc_var_sum"
                                    ].shape != (kh, width):
                                        raise ValueError(
                                            "Carry unc_var_sum shape mismatch"
                                        )
                                    output_sum[:, :kh, :] = c_out
                                    weight_sum[:, :kh, :] = c_w
                                    nodata_buf[:kh, :] = c_nd
                                    if unc_var_sum is not None:
                                        unc_var_sum[:kh, :] = carry["unc_var_sum"]
                                restored_carry = True
                    except Exception as exc:
                        logger.warning(
                            "Could not restore carry archive %s (%s); replaying overlapping strips.",
                            carry_path,
                            exc,
                        )
                        output_sum.fill(0.0)
                        weight_sum.fill(0.0)
                        nodata_buf.fill(False)
                        if unc_var_sum is not None:
                            unc_var_sum.fill(0.0)
                        restored_carry = False
                if not restored_carry:
                    for prev_idx in range(start_strip):
                        if row_ranges[prev_idx][1] > buf_row0:
                            _run_strip_into_buffer(prev_idx, buf_row0)

            try:
                strip_iter = range(start_strip, num_strips)
                if self.verbose:
                    strip_iter = tqdm(
                        strip_iter,
                        desc="Streaming row strips",
                        total=num_strips - start_strip,
                    )

                for strip_idx in strip_iter:
                    row_start, row_end = row_ranges[strip_idx]
                    _run_strip_into_buffer(strip_idx, buf_row0)

                    next_row_start = (
                        row_ranges[strip_idx + 1][0]
                        if strip_idx + 1 < num_strips
                        else height
                    )
                    flush_h = next_row_start - buf_row0

                    if flush_h > 0:
                        w_slice = weight_sum[:, :flush_h, :]
                        nd_slice = nodata_buf[:flush_h, :]
                        valid_3d = (w_slice > 0) & (~nd_slice[np.newaxis, :, :])
                        strip_pred = np.where(
                            valid_3d,
                            output_sum[:, :flush_h, :]
                            / np.where(w_slice > 0, w_slice, 1.0),
                            0.0,
                        ).astype(np.float32)

                        strip_unc = None
                        if uncertainty_path is not None:
                            strip_unc = self._compute_strip_uncertainty(
                                strip_pred=strip_pred,
                                valid_mask_2d=valid_3d[0],
                                resolved_task=resolved_task,
                                tta_prob_applied=tta_prob_applied,
                                unc_var_slice=(
                                    unc_var_sum[:flush_h, :]
                                    if unc_var_sum is not None
                                    else None
                                ),
                                weight_slice_2d=w_slice[0],
                                uncertainty_nodata=uncertainty_nodata,
                            )

                        strip_to_write = strip_pred
                        if self.postprocess_fn is not None:
                            strip_to_write = self.postprocess_fn(strip_pred)

                        # Convert to destination dtype first, then write NoData directly
                        # in the destination dtype so large integer sentinels never round
                        # through float32.
                        strip_out = strip_to_write.astype(out_dt, copy=True)
                        nodata_typed = (
                            out_dt.type(int(output_nodata))
                            if np.issubdtype(out_dt, np.integer)
                            else out_dt.type(output_nodata)
                        )
                        if strip_out.ndim == 2:
                            strip_out[~valid_3d[0]] = nodata_typed
                        elif strip_out.ndim == 3:
                            if strip_out.shape[0] == valid_3d.shape[0]:
                                strip_out[~valid_3d] = nodata_typed
                            else:
                                strip_out[:, ~valid_3d[0]] = nodata_typed

                        out_count = strip_out.shape[0] if strip_out.ndim == 3 else 1
                        _open_outputs(out_count)

                        write_win = Window(0, buf_row0, width, flush_h)
                        if strip_out.ndim == 3:
                            dst.write(strip_out, window=write_win)
                        else:
                            dst.write(strip_out, 1, window=write_win)

                        if unc_dst is not None and strip_unc is not None:
                            unc_dst.write(strip_unc, 1, window=write_win)

                    # Shift remaining overlap rows to top of ring buffer
                    keep_h = max(0, row_end - next_row_start)
                    if keep_h > 0:
                        output_sum[:, :keep_h, :] = output_sum[
                            :, flush_h : flush_h + keep_h, :
                        ]
                        weight_sum[:, :keep_h, :] = weight_sum[
                            :, flush_h : flush_h + keep_h, :
                        ]
                        nodata_buf[:keep_h, :] = nodata_buf[
                            flush_h : flush_h + keep_h, :
                        ]
                        if unc_var_sum is not None:
                            unc_var_sum[:keep_h, :] = unc_var_sum[
                                flush_h : flush_h + keep_h, :
                            ]
                    output_sum[:, keep_h:, :] = 0.0
                    weight_sum[:, keep_h:, :] = 0.0
                    nodata_buf[keep_h:, :] = False
                    if unc_var_sum is not None:
                        unc_var_sum[keep_h:, :] = 0.0
                    buf_row0 = next_row_start

                    if checkpoint_path:
                        # Close/reopen or flush GDAL handles before updating checkpoint
                        if dst is not None:
                            dst.close()
                            dst = rasterio.open(output_raster, "r+")
                        if unc_dst is not None and uncertainty_path:
                            unc_dst.close()
                            unc_dst = rasterio.open(uncertainty_path, "r+")
                        if carry_path and keep_h > 0:
                            carry_arrays = {
                                "buf_row0": np.array(buf_row0, dtype=np.int64),
                                "keep_h": np.array(keep_h, dtype=np.int64),
                                "output_sum": output_sum[:, :keep_h, :],
                                "weight_sum": weight_sum[:, :keep_h, :],
                                "nodata_buf": nodata_buf[:keep_h, :],
                            }
                            if unc_var_sum is not None:
                                carry_arrays["unc_var_sum"] = unc_var_sum[:keep_h, :]
                            _atomic_write_npz(carry_path, **carry_arrays)
                        ckpt_payload = dict(expected_job)
                        ckpt_payload["buf_row0"] = buf_row0
                        ckpt_payload["next_strip"] = strip_idx + 1
                        _atomic_write_json(checkpoint_path, ckpt_payload)

                if carry_path and os.path.isfile(carry_path):
                    try:
                        os.remove(carry_path)
                    except OSError:
                        pass
            finally:
                if dst is not None:
                    dst.close()
                if unc_dst is not None:
                    unc_dst.close()

        if self.verbose:
            logger.info("Streaming inference output saved to: %s", output_raster)
            if uncertainty_path:
                logger.info("Uncertainty raster saved to: %s", uncertainty_path)

        return output_raster


def stream_predict_geotiff(
    model: "torch.nn.Module",
    input_raster: str,
    output_raster: str,
    tile_size: int = 256,
    overlap: int = 64,
    batch_size: int = 4,
    input_bands: Optional[List[int]] = None,
    num_classes: int = 1,
    task: str = "auto",
    output_dtype: str = "float32",
    output_nodata: float = -9999.0,
    blend_mode: Union[str, BlendMode] = "cosine",
    blend_power: int = 2,
    tta: Union[bool, int] = False,
    use_amp: bool = False,
    from_logits: bool = True,
    preprocess_fn: Optional[Callable[..., np.ndarray]] = None,
    postprocess_fn: Optional[Callable[..., np.ndarray]] = None,
    uncertainty_path: Optional[str] = None,
    uncertainty_nodata: float = -9999.0,
    checkpoint_path: Optional[str] = None,
    resume: bool = False,
    nodata: Optional[float] = None,
    device: Optional[Union[str, "torch.device"]] = None,
    compress: str = "lzw",
    block_size: int = 256,
    bigtiff: Union[str, bool] = "auto",
    verbose: bool = True,
) -> str:
    """Convenience wrapper around :class:`TiledRasterPredictor` for streaming inference.

    Runs memory-bounded row-strip tiled inference on ``input_raster`` and writes
    tiled GeoTIFF output incrementally to ``output_raster``.

    Args:
        model: PyTorch model accepting ``(B, C, H, W)`` float tensors.
        input_raster: Path to the input GeoTIFF file.
        output_raster: Path to save the output GeoTIFF.
        tile_size: Square tile size in pixels. Defaults to 256.
        overlap: Overlap between adjacent tiles in pixels. Defaults to 64.
        batch_size: Number of tiles per forward pass. Defaults to 4.
        input_bands: Optional 1-based band indices to read.
        num_classes: Number of output channels/classes. Defaults to 1.
        task: Task type (``"auto"``, ``"multiclass"``, ``"binary"``,
            ``"segmentation"``, or ``"regression"``). Defaults to ``"auto"``.
        output_dtype: Output GeoTIFF dtype string. Defaults to ``"float32"``.
        output_nodata: Output NoData value. Defaults to ``-9999.0``.
        blend_mode: Blending strategy (``"none"``, ``"linear"``, ``"cosine"``,
            or ``"spline"``). Defaults to ``"cosine"``.
        blend_power: Exponent for spline blending. Defaults to 2.
        tta: Test-time augmentation (``False``, ``True``/``8``, or ``4``).
        use_amp: Enable ``torch.amp.autocast`` safely gated by device type.
        from_logits: Treat model outputs as logits when computing probabilities
            and entropy. Defaults to True.
        preprocess_fn: Optional per-tile preprocessing callable.
        postprocess_fn: Optional per-strip postprocessing callable.
        uncertainty_path: Optional path to save per-pixel uncertainty GeoTIFF.
        uncertainty_nodata: NoData value for ``uncertainty_path``.
        checkpoint_path: Optional JSON checkpoint file path for strip recovery.
        resume: Resume from ``checkpoint_path`` if True.
        nodata: Optional explicit input nodata value overriding ``src.nodata``.
        device: PyTorch device string or ``torch.device``.
        compress: Output GeoTIFF compression. Defaults to ``"lzw"``.
        block_size: Internal GeoTIFF tile block size. Defaults to 256.
        bigtiff: BigTIFF creation policy (``"auto"``, ``"yes"``, ``"no"``,
            ``"if_needed"``, ``"if_safer"``, or boolean). Defaults to ``"auto"``.
        verbose: Print progress information. Defaults to True.

    Returns:
        Path to the saved ``output_raster``.
    """
    predictor = TiledRasterPredictor(
        model=model,
        tile_size=tile_size,
        overlap=overlap,
        batch_size=batch_size,
        num_classes=num_classes,
        task=task,
        blend_mode=blend_mode,
        blend_power=blend_power,
        tta=tta,
        use_amp=use_amp,
        from_logits=from_logits,
        preprocess_fn=preprocess_fn,
        postprocess_fn=postprocess_fn,
        device=device,
        compress=compress,
        block_size=block_size,
        bigtiff=bigtiff,
        verbose=verbose,
    )
    return predictor.predict(
        input_raster=input_raster,
        output_raster=output_raster,
        input_bands=input_bands,
        output_dtype=output_dtype,
        output_nodata=output_nodata,
        uncertainty_path=uncertainty_path,
        uncertainty_nodata=uncertainty_nodata,
        checkpoint_path=checkpoint_path,
        resume=resume,
        nodata=nodata,
    )


def rank_uncertain_tiles(
    uncertainty_path: str,
    tile_size: int = 256,
    stride: Optional[int] = None,
    top_k: int = 20,
    nodata: Optional[float] = None,
    metric: str = "mean",
    min_valid_fraction: float = 0.0,
    output_path: Optional[str] = None,
    as_geodataframe: bool = False,
):
    """Rank raster tiles by aggregated uncertainty for active learning.

    Reads ``uncertainty_path`` via rasterio windows, aggregates valid pixel
    uncertainty per tile using ``metric``, and returns the highest-uncertainty
    tiles sorted in descending order.

    Args:
        uncertainty_path: Path to a single-band uncertainty GeoTIFF.
        tile_size: Square tile size in pixels. Defaults to 256.
        stride: Step between adjacent tiles in pixels. Defaults to
            ``tile_size`` (non-overlapping).
        top_k: Maximum number of top-ranked tiles to return. Set to None to
            return all valid tiles. Defaults to 20.
        nodata: Optional nodata value overriding ``src.nodata``.
        metric: Aggregation statistic per tile. One of ``"mean"``, ``"max"``,
            ``"median"``, ``"p90"``, ``"p95"``, or ``"sum"``. Defaults to
            ``"mean"``.
        min_valid_fraction: Minimum fraction of valid (non-nodata, finite)
            pixels required to include a tile. Defaults to 0.0.
        output_path: Optional path to export ranked tiles as a vector file
            (for example GeoJSON or GeoPackage).
        as_geodataframe: If True, return a ``geopandas.GeoDataFrame`` instead
            of a list of dictionaries. Defaults to False.

    Returns:
        List of ranked tile dicts (each containing ``rank``, ``window``,
        ``bounds``, ``score``, ``valid_fraction``, and ``crs``), or a
        ``geopandas.GeoDataFrame`` when ``as_geodataframe=True``.

    Raises:
        FileNotFoundError: If ``uncertainty_path`` does not exist.
        ValueError: If ``tile_size``, ``stride``, or ``metric`` is invalid.
    """
    import rasterio
    from rasterio.windows import Window

    if not os.path.exists(uncertainty_path):
        raise FileNotFoundError(f"Uncertainty raster not found: {uncertainty_path}")
    if tile_size <= 0:
        raise ValueError(f"tile_size must be > 0, got {tile_size}")
    if stride is None:
        stride = tile_size
    if stride <= 0:
        raise ValueError(f"stride must be > 0, got {stride}")

    metric_norm = str(metric).lower()
    if metric_norm not in ("mean", "max", "median", "p90", "p95", "sum"):
        raise ValueError(
            f"Unsupported metric: {metric!r}. Use 'mean', 'max', 'median', "
            "'p90', 'p95', or 'sum'."
        )

    records: List[Dict] = []

    with rasterio.open(uncertainty_path) as src:
        eff_nodata = nodata if nodata is not None else src.nodata
        crs = src.crs
        transform = src.transform
        height = src.height
        width = src.width

        for row in range(0, height, stride):
            win_h = min(tile_size, height - row)
            for col in range(0, width, stride):
                win_w = min(tile_size, width - col)
                win = Window(col, row, win_w, win_h)
                raw_arr = src.read(1, window=win)

                if np.issubdtype(raw_arr.dtype, np.floating):
                    valid = np.isfinite(raw_arr)
                else:
                    valid = np.ones(raw_arr.shape, dtype=bool)
                if eff_nodata is not None and not _is_nan_scalar(eff_nodata):
                    if np.issubdtype(raw_arr.dtype, np.floating):
                        valid &= raw_arr != raw_arr.dtype.type(eff_nodata)
                    else:
                        valid &= raw_arr != eff_nodata

                total_px = raw_arr.size
                valid_count = int(np.sum(valid))
                if valid_count == 0:
                    continue
                valid_fraction = float(valid_count / total_px)
                if valid_fraction < min_valid_fraction:
                    continue

                vals = raw_arr[valid].astype(np.float64, copy=False)
                if metric_norm == "mean":
                    score = float(np.mean(vals))
                elif metric_norm == "max":
                    score = float(np.max(vals))
                elif metric_norm == "median":
                    score = float(np.median(vals))
                elif metric_norm == "p90":
                    score = float(np.percentile(vals, 90.0))
                elif metric_norm == "p95":
                    score = float(np.percentile(vals, 95.0))
                else:
                    score = float(np.sum(vals))

                # Transform all four window corners so rotated/sheared affines
                # produce accurate bounds and footprint polygons.
                corners = [
                    transform * (col, row),
                    transform * (col + win_w, row),
                    transform * (col + win_w, row + win_h),
                    transform * (col, row + win_h),
                ]
                xs = [float(pt[0]) for pt in corners]
                ys = [float(pt[1]) for pt in corners]
                bounds = (min(xs), min(ys), max(xs), max(ys))
                records.append(
                    {
                        "window": win,
                        "bounds": bounds,
                        "score": score,
                        "valid_fraction": valid_fraction,
                        "crs": crs,
                    }
                )

    records.sort(key=lambda r: r["score"], reverse=True)
    if top_k is not None:
        records = records[: int(top_k)]

    for rank_idx, rec in enumerate(records, start=1):
        rec["rank"] = rank_idx

    if output_path is not None or as_geodataframe:
        import geopandas as gpd
        from shapely.geometry import Polygon

        gdf_rows = []
        for rec in records:
            w = rec["window"]
            c0, r0 = w.col_off, w.row_off
            c1, r1 = c0 + w.width, r0 + w.height
            poly_corners = [
                transform * (c0, r0),
                transform * (c1, r0),
                transform * (c1, r1),
                transform * (c0, r1),
            ]
            gdf_rows.append(
                {
                    "rank": rec["rank"],
                    "score": rec["score"],
                    "valid_fraction": rec["valid_fraction"],
                    "col_off": int(w.col_off),
                    "row_off": int(w.row_off),
                    "width": int(w.width),
                    "height": int(w.height),
                    "geometry": Polygon(poly_corners),
                }
            )
        crs_val = crs
        if gdf_rows:
            gdf = gpd.GeoDataFrame(gdf_rows, crs=crs_val)
        else:
            gdf = gpd.GeoDataFrame(
                columns=[
                    "rank",
                    "score",
                    "valid_fraction",
                    "col_off",
                    "row_off",
                    "width",
                    "height",
                    "geometry",
                ],
                geometry="geometry",
                crs=crs_val,
            )

        if output_path is not None:
            out_dir = os.path.dirname(os.path.abspath(output_path))
            if out_dir:
                os.makedirs(out_dir, exist_ok=True)
            gdf.to_file(output_path)

        if as_geodataframe:
            return gdf

    return records
