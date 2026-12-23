"""Pure-Python serialization, validation, and export helpers for accuracy reports.

Uses only the Python standard library so importing this module inside QGIS
never loads NumPy, GDAL, GeoPandas, or PyTorch.
"""

from __future__ import annotations

import csv
import io
import json
import math
import os
import uuid
from typing import Any, Dict, List, Optional, Sequence

RASTER_CSV_COLUMNS = (
    "scope",
    "class_id",
    "class_name",
    "iou",
    "f1",
    "producers_accuracy",
    "users_accuracy",
    "boundary_f1",
    "boundary_iou",
    "support",
    "overall_accuracy",
    "cohen_kappa",
    "ece",
)

VECTOR_CSV_COLUMNS = (
    "scope",
    "class_name",
    "tp",
    "fp",
    "fn",
    "precision",
    "recall",
    "f1",
    "mean_matched_iou",
    "over_segmentation_error",
    "under_segmentation_error",
    "split_count",
    "merge_count",
    "mean_hausdorff_distance",
    "median_hausdorff_distance",
    "max_hausdorff_distance",
    "iou_threshold",
)


def serialize_accuracy_report(obj: Any) -> Any:
    """Recursively convert an accuracy report into RFC 8259 JSON-safe values.

    NumPy arrays and scalars are converted via ``tolist()`` / ``item()``,
    non-finite floats (``NaN``, ``Inf``, ``-Inf``) become ``None``, and
    dictionary keys are converted to strings.
    """
    if obj is None or isinstance(obj, (bool, str, int)):
        return obj
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, dict):
        return {str(k): serialize_accuracy_report(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [serialize_accuracy_report(item) for item in obj]
    if hasattr(obj, "tolist") and callable(obj.tolist):
        return serialize_accuracy_report(obj.tolist())
    if hasattr(obj, "item") and callable(obj.item):
        return serialize_accuracy_report(obj.item())
    return obj


def _norm_paths(path: str) -> tuple[str, str]:
    abs_p = os.path.normcase(os.path.abspath(path))
    real_p = os.path.normcase(os.path.realpath(path))
    return abs_p, real_p


def validate_output_paths(
    input_paths: Sequence[Optional[str]],
    output_paths: Sequence[Optional[str]],
) -> None:
    """Reject duplicate output paths or output paths colliding with inputs."""
    protected: set[str] = set()
    for path in input_paths:
        if path and str(path).strip():
            abs_p, real_p = _norm_paths(str(path).strip())
            protected.add(abs_p)
            protected.add(real_p)

    seen_outputs: set[str] = set()
    for path in output_paths:
        if not path or not str(path).strip():
            continue
        raw = str(path).strip()
        abs_p, real_p = _norm_paths(raw)
        if abs_p in protected or real_p in protected:
            raise ValueError(f"Output path '{raw}' would overwrite an input file.")
        if abs_p in seen_outputs or real_p in seen_outputs:
            raise ValueError(
                f"Output path '{raw}' duplicates another output destination."
            )
        seen_outputs.add(abs_p)
        seen_outputs.add(real_p)


def _atomic_write_text(output_path: str, content: str) -> str:
    """Atomically write UTF-8 text via a temporary sibling file."""
    target = os.path.abspath(output_path)
    parent = os.path.dirname(target)
    if parent:
        os.makedirs(parent, exist_ok=True)
    # Plain open() (not mkstemp, which forces mode 0600) so reports follow the umask.
    tmp_path = os.path.join(parent, f".geoai_acc_{uuid.uuid4().hex}.tmp")
    try:
        with open(tmp_path, "x", encoding="utf-8", newline="") as handle:
            handle.write(content)
        os.replace(tmp_path, target)
    except BaseException:
        try:
            if os.path.lexists(tmp_path):
                os.remove(tmp_path)
        except OSError:
            pass
        raise
    return output_path


def write_accuracy_json(report: Dict[str, Any], output_path: str) -> str:
    """Write a JSON-safe accuracy report atomically to *output_path*."""
    safe_report = serialize_accuracy_report(report)
    payload = json.dumps(safe_report, indent=2, allow_nan=False) + "\n"
    return _atomic_write_text(output_path, payload)


def _csv_cell(value: Any) -> Any:
    if value is None:
        return ""
    if isinstance(value, float) and not math.isfinite(value):
        return ""
    return value


def _csv_label(label: Any) -> str:
    """Quote a class label that a spreadsheet would evaluate as a formula.

    Args:
        label: Class label read from the data.

    Returns:
        The label, prefixed with ``'`` when it is formula-like text. Numbers
        such as ``-1`` are left alone.
    """
    text = str(label)
    if text.startswith(("=", "+", "-", "@", "\t", "\r")):
        try:
            float(text)
        except ValueError:
            return f"'{text}"
    return text


def write_raster_accuracy_csv(report: Dict[str, Any], output_path: str) -> str:
    """Write a raster confusion-matrix report as a flat CSV table."""
    safe = serialize_accuracy_report(report)
    class_names: List[str] = list(safe.get("class_names") or [])
    per_class: Dict[str, Any] = safe.get("per_class") or {}
    support_list: List[Any] = list(safe.get("support") or [])

    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=RASTER_CSV_COLUMNS, lineterminator="\n")
    writer.writeheader()

    total_support = 0
    for idx, name in enumerate(class_names):
        entry = per_class.get(str(name)) or {}
        sup = entry.get("support")
        if sup is None and idx < len(support_list):
            sup = support_list[idx]
        if isinstance(sup, (int, float)) and not isinstance(sup, bool):
            total_support += int(sup)
        writer.writerow(
            {
                "scope": "per_class",
                "class_id": idx,
                "class_name": _csv_label(name),
                "iou": _csv_cell(entry.get("iou")),
                "f1": _csv_cell(entry.get("f1")),
                "producers_accuracy": _csv_cell(entry.get("producers_accuracy")),
                "users_accuracy": _csv_cell(entry.get("users_accuracy")),
                "boundary_f1": _csv_cell(entry.get("boundary_f1")),
                "boundary_iou": _csv_cell(entry.get("boundary_iou")),
                "support": _csv_cell(sup),
                "overall_accuracy": "",
                "cohen_kappa": "",
                "ece": "",
            }
        )

    writer.writerow(
        {
            "scope": "summary",
            "class_id": "",
            "class_name": "MEAN",
            "iou": _csv_cell(safe.get("mean_iou")),
            "f1": _csv_cell(safe.get("mean_f1")),
            "producers_accuracy": _csv_cell(safe.get("mean_producers_accuracy")),
            "users_accuracy": _csv_cell(safe.get("mean_users_accuracy")),
            "boundary_f1": _csv_cell(safe.get("mean_boundary_f1")),
            "boundary_iou": _csv_cell(safe.get("mean_boundary_iou")),
            "support": total_support,
            "overall_accuracy": _csv_cell(safe.get("overall_accuracy")),
            "cohen_kappa": _csv_cell(safe.get("cohen_kappa")),
            "ece": _csv_cell(safe.get("ece")),
        }
    )
    return _atomic_write_text(output_path, buf.getvalue())


def write_vector_accuracy_csv(report: Dict[str, Any], output_path: str) -> str:
    """Write a vector object-level accuracy report as a flat CSV table."""
    safe = serialize_accuracy_report(report)
    iou_thr = _csv_cell(safe.get("iou_threshold"))

    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=VECTOR_CSV_COLUMNS, lineterminator="\n")
    writer.writeheader()

    def _row(scope: str, class_name: str, data: Dict[str, Any]) -> Dict[str, Any]:
        return {
            "scope": scope,
            "class_name": _csv_label(class_name),
            "tp": _csv_cell(data.get("tp")),
            "fp": _csv_cell(data.get("fp")),
            "fn": _csv_cell(data.get("fn")),
            "precision": _csv_cell(data.get("precision")),
            "recall": _csv_cell(data.get("recall")),
            "f1": _csv_cell(data.get("f1")),
            "mean_matched_iou": _csv_cell(data.get("mean_matched_iou")),
            "over_segmentation_error": _csv_cell(data.get("over_segmentation_error")),
            "under_segmentation_error": _csv_cell(data.get("under_segmentation_error")),
            "split_count": _csv_cell(data.get("split_count")),
            "merge_count": _csv_cell(data.get("merge_count")),
            "mean_hausdorff_distance": _csv_cell(data.get("mean_hausdorff_distance")),
            "median_hausdorff_distance": _csv_cell(
                data.get("median_hausdorff_distance")
            ),
            "max_hausdorff_distance": _csv_cell(data.get("max_hausdorff_distance")),
            "iou_threshold": iou_thr,
        }

    writer.writerow(_row("overall", "ALL", safe))
    per_class = safe.get("per_class") or {}
    for cls_name in sorted(per_class.keys(), key=str):
        entry = per_class[cls_name]
        if isinstance(entry, dict):
            writer.writerow(_row("per_class", str(cls_name), entry))
    return _atomic_write_text(output_path, buf.getvalue())
