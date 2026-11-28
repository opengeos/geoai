"""File download utilities."""

import logging
import os
import shutil
import tempfile
from typing import Any, Optional

import requests

__all__ = ["download_file", "download_model_from_hf"]

logger = logging.getLogger(__name__)


def _validate_zip_member(dest: str, dest_real: str, info: Any) -> Optional[str]:
    """Validate that a zip archive member stays inside *dest_real*.

    Returns the resolved extraction path, or ``None`` for root directory
    entries (such as ``"."`` or ``"./"``) that map to *dest_real* itself.
    Raises ``ValueError`` if the member would escape *dest_real* (Zip Slip).
    """
    member = info.filename
    member_path = os.path.realpath(os.path.join(dest, member))
    if member_path == dest_real and (member in (".", "./") or member.endswith("/")):
        return None
    if not member_path.startswith(dest_real + os.sep):
        raise ValueError(
            f"Zip member {member!r} would extract outside the target directory"
        )
    return member_path


def download_file(
    url: str,
    output_path: Optional[str] = None,
    overwrite: bool = False,
    unzip: bool = True,
    max_uncompressed_bytes: Optional[int] = 10 * 1024 * 1024 * 1024,
) -> str:
    """
    Download a file from a given URL with a progress bar.
    Optionally unzip the file if it's a ZIP archive.

    Args:
        url (str): The URL of the file to download.
        output_path (str, optional): The path where the downloaded file will be saved.
            If not provided, the filename from the URL will be used.
        overwrite (bool, optional): Whether to overwrite the file if it already exists.
        unzip (bool, optional): Whether to unzip the file if it is a ZIP archive.
        max_uncompressed_bytes (int, optional): Maximum allowed total uncompressed
            size when extracting a ZIP archive (zip-bomb guard). Defaults to 10 GiB.
            Set to None to disable the limit.

    Returns:
        str: The path to the downloaded file or the extracted directory.
    """

    import contextlib
    import hashlib
    import uuid
    import zipfile
    from urllib.parse import urlparse

    from ..progress import tqdm

    parsed_url = urlparse(url)
    if parsed_url.scheme not in ("http", "https") or not parsed_url.netloc:
        raise ValueError(
            f"Invalid URL {url!r}: scheme must be 'http' or 'https' with a valid host."
        )
    display_name = os.path.basename(parsed_url.path) or "downloaded_file"
    if output_path is None:
        if parsed_url.query:
            stem, ext = os.path.splitext(display_name)
            url_hash = hashlib.sha256(url.encode("utf-8")).hexdigest()[:8]
            output_path = f"{stem}_{url_hash}{ext}"
        else:
            output_path = display_name

    if os.path.exists(output_path) and not overwrite:
        logger.info("File already exists: %s", output_path)
    else:
        # Download the file with a progress bar
        with contextlib.closing(
            requests.get(url, stream=True, timeout=(30, 300))
        ) as response:
            response.raise_for_status()
            total_size = int(response.headers.get("content-length", 0))
            parent = os.path.dirname(output_path)
            if parent:
                os.makedirs(parent, exist_ok=True)

            # Write to a temporary file first, so a broken download never leaves
            # a partial file at output_path that the next call would reuse. Each
            # call gets its own file, so parallel downloads don't clash.
            temp_path = f"{output_path}.{uuid.uuid4().hex}.part"
            try:
                bytes_written = 0
                with (
                    open(temp_path, "wb") as file,
                    tqdm(
                        desc=f"Downloading {display_name}",
                        total=total_size,
                        unit="B",
                        unit_scale=True,
                        unit_divisor=1024,
                    ) as progress_bar,
                ):
                    for chunk in response.iter_content(chunk_size=65536):
                        if chunk:
                            written = file.write(chunk)
                            bytes_written += written
                            progress_bar.update(written)

                if (
                    total_size > 0
                    and not response.headers.get("content-encoding")
                    and bytes_written < total_size
                ):
                    raise IOError(
                        f"Incomplete download: received {bytes_written} of "
                        f"{total_size} bytes from {url}."
                    )
                os.replace(temp_path, output_path)
            finally:
                if os.path.exists(temp_path):
                    os.remove(temp_path)

    # If the file is a ZIP archive and unzip is True
    if unzip and zipfile.is_zipfile(output_path):
        extract_dir = os.path.splitext(output_path)[0]
        with zipfile.ZipFile(output_path, "r") as zip_ref:
            # Determine if zip contains a single top-level directory
            names = [n for n in zip_ref.namelist() if n not in (".", "./")]
            top_levels = {name.split("/")[0] for name in names}
            single_top_dir = None
            if len(top_levels) == 1:
                top = top_levels.pop()
                # Verify it is a real directory name (not ".." or absolute)
                if (
                    top not in ("", ".", "..")
                    and not os.path.isabs(top)
                    and all(name.startswith(top + "/") for name in names)
                ):
                    single_top_dir = top

            if single_top_dir:
                parent_dir = os.path.dirname(extract_dir) or "."
                extract_dir = os.path.join(parent_dir, single_top_dir)
            # else: extract_dir stays as the zip stem

        if not os.path.exists(extract_dir) or overwrite:
            parent_dir = os.path.dirname(os.path.abspath(extract_dir)) or "."
            os.makedirs(parent_dir, exist_ok=True)
            stage_dir = tempfile.mkdtemp(prefix=".extract_", dir=parent_dir)
            try:
                stage_real = os.path.realpath(stage_dir)
                with zipfile.ZipFile(output_path, "r") as zip_ref:
                    total_uncompressed = 0
                    # Validate paths (Zip Slip) and total uncompressed size (zip bomb)
                    for info in zip_ref.infolist():
                        if _validate_zip_member(stage_dir, stage_real, info) is None:
                            continue
                        total_uncompressed += info.file_size
                        if (
                            max_uncompressed_bytes is not None
                            and total_uncompressed > max_uncompressed_bytes
                        ):
                            raise ValueError(
                                f"Zip archive uncompressed size ({total_uncompressed} bytes) "
                                f"exceeds maximum allowed ({max_uncompressed_bytes} bytes)."
                            )
                    # Stream-extract into staging directory while tracking actual
                    # decompressed bytes to defend against forged file_size headers.
                    actual_extracted = 0
                    for info in zip_ref.infolist():
                        member_path = _validate_zip_member(stage_dir, stage_real, info)
                        if member_path is None:
                            continue
                        if info.is_dir():
                            os.makedirs(member_path, exist_ok=True)
                            continue
                        os.makedirs(os.path.dirname(member_path), exist_ok=True)
                        with (
                            zip_ref.open(info, "r") as src_f,
                            open(member_path, "wb") as dst_f,
                        ):
                            while True:
                                chunk = src_f.read(65536)
                                if not chunk:
                                    break
                                actual_extracted += len(chunk)
                                if (
                                    max_uncompressed_bytes is not None
                                    and actual_extracted > max_uncompressed_bytes
                                ):
                                    raise ValueError(
                                        f"Zip archive extracted size ({actual_extracted} bytes) "
                                        f"exceeds maximum allowed ({max_uncompressed_bytes} bytes)."
                                    )
                                dst_f.write(chunk)

                staged_target = (
                    os.path.join(stage_dir, single_top_dir)
                    if single_top_dir
                    else stage_dir
                )
                if single_top_dir:
                    os.makedirs(staged_target, exist_ok=True)
                if os.path.lexists(extract_dir) and (
                    os.path.islink(extract_dir) or not os.path.isdir(extract_dir)
                ):
                    os.remove(extract_dir)
                os.makedirs(extract_dir, exist_ok=True)
                # Validate file/directory conflicts before moving staged entries,
                # preserving destination directory permissions and unrelated files.
                for root, dirs, files in os.walk(staged_target):
                    rel_root = os.path.relpath(root, staged_target)
                    dst_root = (
                        extract_dir
                        if rel_root == "."
                        else os.path.join(extract_dir, rel_root)
                    )
                    for d in dirs:
                        dst_d = os.path.join(dst_root, d)
                        if os.path.lexists(dst_d) and not os.path.isdir(dst_d):
                            raise FileExistsError(
                                f"Cannot extract directory over existing file: {dst_d}"
                            )
                    for fname in files:
                        dst_f = os.path.join(dst_root, fname)
                        if os.path.isdir(dst_f) and not os.path.islink(dst_f):
                            raise IsADirectoryError(
                                f"Cannot extract file over existing directory: {dst_f}"
                            )
                for root, dirs, files in os.walk(staged_target):
                    rel_root = os.path.relpath(root, staged_target)
                    dst_root = (
                        extract_dir
                        if rel_root == "."
                        else os.path.join(extract_dir, rel_root)
                    )
                    os.makedirs(dst_root, exist_ok=True)
                    for d in dirs:
                        os.makedirs(os.path.join(dst_root, d), exist_ok=True)
                    for fname in files:
                        shutil.move(
                            os.path.join(root, fname), os.path.join(dst_root, fname)
                        )
            finally:
                if os.path.exists(stage_dir):
                    shutil.rmtree(stage_dir, ignore_errors=True)
            logger.info("Extracted to: %s", extract_dir)
        return extract_dir

    return output_path


def download_model_from_hf(model_path: str, repo_id: Optional[str] = None) -> str:
    """
    Download the object detection model from Hugging Face.

    Args:
        model_path: Path to the model file.
        repo_id: Hugging Face repository ID.

    Returns:
        Path to the downloaded model file
    """
    from huggingface_hub import hf_hub_download

    try:

        # Define the repository ID and model filename
        if repo_id is None:
            logger.info(
                "Repo is not specified, using default Hugging Face repo_id: giswqs/geoai"
            )
            repo_id = "giswqs/geoai"

        # Download the model
        model_path = hf_hub_download(repo_id=repo_id, filename=model_path)
        logger.info("Model downloaded to: %s", model_path)

        return model_path

    except Exception as e:
        logger.error("Error downloading model from Hugging Face: %s", e)
        logger.info(
            "Please specify a local model path or ensure internet connectivity."
        )
        raise
