"""Internal helpers for the profiles of output rasters. Must not import torch."""

import os
from typing import Any, Dict, List

# Extensions of formats that are read-only (VRT) or lossy by default, so an output
# name derived from such an input must not reuse the extension for a class mask.
_NOT_FOR_MASKS = (".vrt", ".jp2", ".j2k", ".jpg", ".jpeg")


def _use_geotiff_driver(profile: Dict[str, Any]) -> None:
    """Make a profile copied from a source in any format describe a GeoTIFF.

    The profile is modified in place. Profiles that already use the GTiff driver
    are left unchanged. For any other driver, the layout and encoding options of
    the source are dropped: JPEG 2000 allows block sizes that GeoTIFF rejects
    (not a multiple of 16), and a JPEG source, or a VRT over JPEG-compressed
    files, carries ``compress="jpeg"`` and ``photometric="ycbcr"``, which make
    the output lossy or impossible to create.

    Args:
        profile (dict): Rasterio profile to update.
    """
    if profile.get("driver") != "GTiff":
        profile["driver"] = "GTiff"
        for key in (
            "blockxsize",
            "blockysize",
            "tiled",
            "compress",
            "interleave",
            "photometric",
        ):
            profile.pop(key, None)


def _use_driver_for_output(profile: Dict[str, Any], output_path: str) -> None:
    """Switch a profile to GeoTIFF unless the output name asks for another format.

    The profile is modified in place. The source driver is kept only when it can
    be written and ``output_path`` does not have a TIFF extension, so that a PNG
    mask saved as ``out.png`` is still a PNG. A VRT cannot be written, so its
    output is a GeoTIFF under any name.

    Args:
        profile (dict): Rasterio profile copied from the source.
        output_path (str): Path the profile will be used to write to.
    """
    extension = os.path.splitext(output_path)[1].lower()
    if profile.get("driver") == "VRT" or extension in (".tif", ".tiff"):
        _use_geotiff_driver(profile)


def _mask_extension(extension: str) -> str:
    """Return the extension for a mask whose name is derived from its input.

    Args:
        extension (str): Extension of the input file, including the dot.

    Returns:
        str: ``".tif"`` if the input format is read-only or lossy, otherwise
            ``extension`` unchanged.
    """
    return ".tif" if extension.lower() in _NOT_FOR_MASKS else extension


def _mask_filenames(input_paths: List[str], suffix: str) -> List[str]:
    """Return the output file name of each mask in a batch.

    Args:
        input_paths (list of str): Paths of the input rasters.
        suffix (str): Suffix to add to each input name.

    Returns:
        list of str: ``<name><suffix><extension>`` per input, with the extension
            from :func:`_mask_extension`. If a changed extension would give a name
            that another output uses (``a.tif`` and ``a.vrt``), the original
            extension is added to the stem (``a<suffix>_vrt.tif``), followed by a
            number if that name is used too.
    """
    parts = [os.path.splitext(os.path.basename(path)) for path in input_paths]
    # Names that keep their extension are fixed, so the others must avoid them
    used = {
        f"{name}{suffix}{ext}".lower()
        for name, ext in parts
        if _mask_extension(ext) == ext
    }
    outputs = []
    for name, ext in parts:
        output = f"{name}{suffix}{_mask_extension(ext)}"
        if _mask_extension(ext) != ext:
            stem, number = f"{name}{suffix}_{ext[1:]}", 1
            while output.lower() in used:
                output = f"{stem}.tif" if number == 1 else f"{stem}_{number}.tif"
                number += 1
            used.add(output.lower())
        outputs.append(output)
    return outputs
