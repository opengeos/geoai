"""Generic k-fold cross-validation with pooled out-of-fold (OOF) metrics.

Provides reproducible folds, callback-based orchestration, and pooled pixel or
instance counts. Depends only on NumPy; model training stays in the callback.

How it works:

- ``compute_fold_indices`` shuffles ``range(n_samples)`` once with a seed and
  splits it into K contiguous validation chunks, so folds never overlap and the
  split is reproducible. Keep your sample list in a fixed (e.g. sorted) order.
- ``run_kfold`` trains one model per fold through your ``train_fold`` callback.
  The callback predicts each held-out sample exactly once and returns raw
  confusion counts. Counts, not ratios, are stored so they pool exactly.
- After every fold, the result is written into ``kfold_manifest.json``. That
  lets ``only_fold=i`` retrain a single fold and still produce a full summary
  from the folds already on disk.
- The summary reports micro OOF metrics (counts pooled across folds, then
  scored) and macro OOF metrics (the mean of per-fold scores).

Usage::

    from geoai.cross_validation import run_kfold, update_counts

    def train_fold(fold_idx, train_indices, val_indices, fold_dir):
        model = train(train_indices)                    # your code
        counts = {}
        for i in val_indices:                           # each held-out sample once
            update_counts(counts, predict(model, i), target(i), threshold=0.5)
        return {"oof": {"mask": counts}, "best_val_loss": 0.12}

    summary = run_kfold(n_samples, k=5, seed=1337, experiment_dir="runs/exp1",
                        train_fold=train_fold, sample_names=names)

Experiment directory layout::

    kfold_manifest.json       fold assignment, metadata, each finished fold's result
    fold_<i>/oof_metrics.json scored OOF metrics of fold i
    kfold_summary.json        pooled micro + macro OOF metrics, fold means
"""

from __future__ import annotations

import json
import logging
import math
from numbers import Integral, Real
import os
import tempfile
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np

from ._cm_utils import confusion_matrix_summary as _confusion_matrix_summary

__all__ = [
    "compute_fold_indices",
    "spatial_kfold_split",
    "sample_index",
    "validate_paired_files",
    "validate_threshold",
    "update_counts",
    "update_confusion_matrix",
    "update_regression_counts",
    "update_detection_counts",
    "detection_counts_from_boxes",
    "instance_counts_from_labels",
    "add_counts",
    "metrics_from_counts",
    "summarize_oof",
    "run_kfold",
]

MANIFEST_NAME = "kfold_manifest.json"
SUMMARY_NAME = "kfold_summary.json"
logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Fold assignment
# ---------------------------------------------------------------------------


def compute_fold_indices(
    n_samples: int, k: int, seed: int, *, groups: list[str] | None = None
) -> list[dict[str, list[int]]]:
    """Return reproducible train/validation indices covering every sample once.

    Args:
        n_samples: Number of samples in a fixed input order.
        k: Number of folds, between two and the number of samples or groups.
        seed: Seed for NumPy's local random generator.
        groups: Optional site/scene identifiers, one string per sample. All
            samples with the same identifier stay in one validation fold.
            Groups are shuffled and split evenly by group count, not tile count.

    Returns:
        A list of dictionaries with sorted ``train`` and ``val`` indices.
    """
    if isinstance(n_samples, bool) or not isinstance(n_samples, int) or n_samples < 2:
        raise ValueError("n_samples must be an integer >= 2.")
    if isinstance(k, bool) or not isinstance(k, int):
        raise ValueError("k must be an integer.")
    if k < 2:
        raise ValueError("k must be >= 2.")
    if k > n_samples:
        raise ValueError(f"k ({k}) cannot exceed number of samples ({n_samples}).")

    rng = np.random.default_rng(seed)
    if groups is None:
        order = rng.permutation(n_samples)
        fold_val_sets = [list(map(int, chunk)) for chunk in np.array_split(order, k)]
    else:
        if len(groups) != n_samples or any(not isinstance(g, str) for g in groups):
            raise ValueError("groups must contain one string per sample.")
        unique_groups = list(dict.fromkeys(groups))
        if k > len(unique_groups):
            raise ValueError("k cannot exceed the number of distinct groups.")
        fold_val_sets = []
        for chunk in np.array_split(rng.permutation(len(unique_groups)), k):
            held_out = {unique_groups[int(i)] for i in chunk}
            fold_val_sets.append(
                [i for i, group in enumerate(groups) if group in held_out]
            )

    folds: list[dict[str, list[int]]] = []
    for i in range(k):
        val_idx = fold_val_sets[i]
        val_set = set(val_idx)
        train_idx = [int(j) for j in range(n_samples) if j not in val_set]
        folds.append({"train": sorted(train_idx), "val": sorted(val_idx)})
    return folds


def sample_index(path: str | Path) -> str:
    """Default sample key: the last '_'-separated token of the file stem (tile_12.tif -> '12')."""
    return Path(path).stem.split("_")[-1]


def validate_paired_files(
    files_by_name: dict[str, list[str | Path]],
    reference: str | None = None,
    index_fn: Callable[[str | Path], str] = sample_index,
) -> None:
    """Check that parallel file lists (e.g. images, masks) pair up position by position.

    Every list must have the same length, the same set of sample keys, and the
    same order as the ``reference`` list (default: the first one). Fold
    indices refer to positions, so a misaligned list silently pairs the wrong
    target with an image.
    """
    if not files_by_name:
        raise ValueError("files_by_name must contain at least one file list.")
    if reference is not None and reference not in files_by_name:
        raise ValueError(f"Unknown reference file list: {reference!r}.")
    indices_by_name = {
        name: [index_fn(path) for path in files]
        for name, files in files_by_name.items()
    }
    counts = {name: len(indices) for name, indices in indices_by_name.items()}
    for name, indices in indices_by_name.items():
        if len(set(indices)) != len(indices):
            raise RuntimeError(
                f"Duplicate sample keys in {name}; use a unique index_fn."
            )
    if len(set(counts.values())) != 1:
        raise RuntimeError(
            "Sample count mismatch across file lists: "
            + ", ".join(f"{name}={count}" for name, count in counts.items())
        )

    reference_name = reference if reference is not None else next(iter(files_by_name))
    reference_indices = indices_by_name[reference_name]
    reference_set = set(reference_indices)
    problems = []
    for name, indices in indices_by_name.items():
        if name == reference_name:
            continue
        index_set = set(indices)
        missing = sorted(reference_set - index_set)
        extra = sorted(index_set - reference_set)
        if missing or extra:
            detail = [name]
            if missing:
                detail.append(f"missing indices {missing}")
            if extra:
                detail.append(f"extra indices {extra}")
            problems.append(": ".join([detail[0], "; ".join(detail[1:])]))
        if indices != reference_indices:
            first_bad = next(
                (
                    i
                    for i, (left, right) in enumerate(zip(reference_indices, indices))
                    if left != right
                ),
                None,
            )
            if first_bad is not None:
                problems.append(
                    f"{name}: first order mismatch at position {first_bad}: "
                    f"{reference_name} index {reference_indices[first_bad]} vs {name} index {indices[first_bad]}"
                )
    if problems:
        raise RuntimeError(
            "File lists are not paired by sample index. " + " | ".join(problems)
        )


# ---------------------------------------------------------------------------
# Counts and metrics
# ---------------------------------------------------------------------------


def validate_threshold(threshold: float) -> float:
    """Return a finite probability threshold strictly between zero and one."""
    threshold = float(threshold)
    if not np.isfinite(threshold) or not 0 < threshold < 1:
        raise ValueError(f"Threshold must be between 0 and 1, got {threshold!r}.")
    return threshold


def update_counts(
    counts: dict, probabilities, targets, threshold: float = 0.5, valid=None
) -> dict:
    """Add the pixel confusion counts of one prediction to ``counts`` (start with {}).

    ``probabilities`` and ``targets`` are same-shaped arrays (numpy or CPU
    tensors). A target counts as positive when > 0.5. Non-finite target pixels,
    and pixels where ``valid`` is non-finite or <= 0.5, are ignored.
    """
    threshold = validate_threshold(threshold)
    probabilities = np.asarray(probabilities)
    pred = probabilities >= threshold
    targets = np.asarray(targets)
    if pred.shape != targets.shape:
        raise ValueError(
            f"Prediction and target shapes differ: {pred.shape} != {targets.shape}."
        )
    true = targets > 0.5
    mask = np.isfinite(targets)
    if valid is not None:
        valid = np.asarray(valid)
        if valid.shape != targets.shape:
            raise ValueError(
                f"Valid-area and target shapes differ: {valid.shape} != {targets.shape}."
            )
        mask &= np.isfinite(valid) & (valid > 0.5)
    if not np.all(np.isfinite(probabilities[mask])):
        raise ValueError("Predictions must be finite on valid pixels.")
    for name, hits in (
        ("tp", mask & pred & true),
        ("fp", mask & pred & ~true),
        ("fn", mask & ~pred & true),
        ("tn", mask & ~pred & ~true),
    ):
        counts[name] = counts.get(name, 0) + int(hits.sum())
    return counts


def instance_counts_from_labels(
    gt_labels, pred_labels, iou_threshold: float = 0.5
) -> dict:
    """Match predicted instances to ground-truth instances by IoU.

    Both inputs are same-shaped nonnegative integer label arrays (0 =
    background). IDs may be non-consecutive. Each object is matched at most
    once, with IoU >= iou_threshold. Thresholds from 0.5 to 1 are supported;
    exact-0.5 ties are resolved greedily from highest IoU down. The ``iou``
    score derived from these counts measures object detection, not mask IoU.
    """
    if not np.isfinite(iou_threshold) or not 0.5 <= iou_threshold <= 1:
        raise ValueError("iou_threshold must be between 0.5 and 1 inclusive.")
    gt = np.asarray(gt_labels)
    pred = np.asarray(pred_labels)
    if gt.shape != pred.shape:
        raise ValueError(
            f"GT and prediction label shapes differ: {gt.shape} != {pred.shape}."
        )

    for labels in (gt, pred):
        if not np.issubdtype(labels.dtype, np.integer) or np.any(labels < 0):
            raise ValueError("Instance labels must be nonnegative integers.")

    def compact(labels):
        """Map arbitrary positive instance IDs to contiguous count-array indices."""
        ids = np.unique(labels[labels > 0])
        return np.where(labels > 0, np.searchsorted(ids, labels) + 1, 0).ravel(), len(
            ids
        )

    gt, n_gt = compact(gt)
    pred, n_pred = compact(pred)
    if n_gt == 0 or n_pred == 0:
        return {"tp": 0, "fp": n_pred, "fn": n_gt, "matched_iou_sum": 0.0}

    gt_area = np.bincount(gt, minlength=n_gt + 1)
    pred_area = np.bincount(pred, minlength=n_pred + 1)

    # Pairwise intersection counts for pixels where both labels are non-zero.
    fg = (gt > 0) & (pred > 0)
    # Store only overlapping pairs, avoiding a dense objects-by-objects matrix.
    pairs, intersection = np.unique(
        np.column_stack((gt[fg], pred[fg])), axis=0, return_counts=True
    )
    union = gt_area[pairs[:, 0]] + pred_area[pairs[:, 1]] - intersection
    iou = intersection / union

    # Each object may be matched at most once. Assign greedily from the highest
    # IoU down; at threshold >= 0.5 this is optimal and also resolves exact-0.5
    # ties where one prediction overlaps two GT objects (a merge error).
    candidates = np.flatnonzero(iou >= iou_threshold)
    order = candidates[np.argsort(-iou[candidates], kind="stable")]
    used_gt: set[int] = set()
    used_pred: set[int] = set()
    tp = 0
    matched_iou_sum = 0.0
    for k in order:
        g, p = map(int, pairs[k])
        if g in used_gt or p in used_pred:
            continue
        used_gt.add(g)
        used_pred.add(p)
        tp += 1
        matched_iou_sum += float(iou[k])
    fp = n_pred - len(used_pred)
    fn = n_gt - len(used_gt)
    # matched_iou_sum lets folds pool correctly: mean IoU = sum / tp.
    return {"tp": tp, "fp": fp, "fn": fn, "matched_iou_sum": matched_iou_sum}


def add_counts(total: dict, counts: dict) -> dict:
    """Add every count in ``counts`` into ``total`` (start with {}).

    Supports binary/instance confusion counts, multi-class confusion matrices,
    Chan/Welford regression statistics, and per-class detection PR lists.
    """
    if "confusion_matrix" in counts:
        if "num_classes" not in counts:
            raise ValueError("Confusion matrix counts must include 'num_classes'.")
        cm_new = counts["confusion_matrix"]
        num_classes = int(counts["num_classes"])
        if len(cm_new) != num_classes or any(len(row) != num_classes for row in cm_new):
            raise ValueError(
                f"confusion_matrix must be {num_classes} x {num_classes} "
                "to match num_classes."
            )
        if "confusion_matrix" not in total:
            total["confusion_matrix"] = [[int(v) for v in row] for row in cm_new]
            total["num_classes"] = num_classes
        else:
            if int(total["num_classes"]) != num_classes:
                raise ValueError(
                    f"Cannot pool confusion matrices with different num_classes: "
                    f"{total['num_classes']} vs {num_classes}."
                )
            cm_tot = total["confusion_matrix"]
            for i in range(num_classes):
                for j in range(num_classes):
                    cm_tot[i][j] += int(cm_new[i][j])
        return total

    if "mean_y" in counts and "m2_y" in counts and "count" in counts:
        n_a = int(total.get("count", 0))
        n_b = int(counts["count"])
        if n_b == 0 and n_a == 0:
            total.setdefault("count", 0)
            total.setdefault("sum_sq_err", 0.0)
            total.setdefault("sum_abs_err", 0.0)
            total.setdefault("mean_y", 0.0)
            total.setdefault("m2_y", 0.0)
            return total
        if n_a == 0:
            total["count"] = n_b
            total["sum_sq_err"] = float(counts["sum_sq_err"])
            total["sum_abs_err"] = float(counts["sum_abs_err"])
            total["mean_y"] = float(counts["mean_y"])
            total["m2_y"] = float(counts["m2_y"])
            if "mean_origin" in counts:
                total["mean_origin"] = float(counts["mean_origin"])
            if "mean_offset" in counts:
                total["mean_offset"] = float(counts["mean_offset"])
            return total
        if n_b == 0:
            return total
        orig_a = float(total.get("mean_origin", total["mean_y"]))
        off_a = float(total.get("mean_offset", 0.0))
        orig_b = float(counts.get("mean_origin", counts["mean_y"]))
        off_b = float(counts.get("mean_offset", 0.0))
        m2_a = float(total["m2_y"])
        m2_b = float(counts["m2_y"])
        n_total = n_a + n_b
        delta = (orig_b - orig_a) + (off_b - off_a)
        new_offset = off_a + delta * (n_b / n_total)
        weight = (n_a / n_total) * n_b
        total["mean_origin"] = orig_a
        total["mean_offset"] = new_offset
        total["mean_y"] = orig_a + new_offset
        total["m2_y"] = m2_a + m2_b + (delta * weight) * delta
        total["count"] = n_total
        total["sum_sq_err"] = float(total["sum_sq_err"]) + float(counts["sum_sq_err"])
        total["sum_abs_err"] = float(total["sum_abs_err"]) + float(
            counts["sum_abs_err"]
        )
        return total

    if "detections" in counts:
        if "iou_threshold" not in counts:
            raise ValueError("Detection counts must include 'iou_threshold'.")
        thr = float(counts["iou_threshold"])
        if not np.isfinite(thr) or not 0.0 < thr <= 1.0:
            raise ValueError(f"Invalid detection iou_threshold: {thr!r}.")
        if "iou_threshold" in total and total["iou_threshold"] != thr:
            raise ValueError(
                "Cannot pool detection counts with different iou_threshold values."
            )
        det_tot = total.setdefault("detections", {})
        total["iou_threshold"] = thr
        for cls_key, cls_data in list(counts["detections"].items()):
            entry = det_tot.setdefault(
                cls_key,
                {"n_gt": 0, "scores": [], "tp_flags": [], "matched_iou_sum": 0.0},
            )
            scores_snap = [float(s) for s in cls_data["scores"]]
            flags_snap = [int(f) for f in cls_data["tp_flags"]]
            n_gt_snap = int(cls_data["n_gt"])
            has_iou_sum = "matched_iou_sum" in cls_data
            raw_iou_sum = cls_data.get("matched_iou_sum")
            iou_sum_snap = (
                float(raw_iou_sum)
                if (has_iou_sum and raw_iou_sum is not None)
                else None
            )
            tp_snap = sum(flags_snap)
            entry["n_gt"] += n_gt_snap
            entry["scores"].extend(scores_snap)
            entry["tp_flags"].extend(flags_snap)
            if tp_snap > 0 and (not has_iou_sum or raw_iou_sum is None):
                entry["matched_iou_sum"] = None
            elif (
                tp_snap > 0
                and entry.get("matched_iou_sum") is not None
                and iou_sum_snap is not None
            ):
                entry["matched_iou_sum"] += iou_sum_snap
        return total

    for name, value in counts.items():
        total[name] = total.get(name, 0) + value
    return total


def update_confusion_matrix(
    counts: dict,
    predictions,
    targets,
    num_classes: int,
    ignore_index: int | None = None,
    valid=None,
) -> dict:
    """Accumulate multi-class pixel confusion matrix into ``counts`` (start with {})."""
    if (
        isinstance(num_classes, bool)
        or not isinstance(num_classes, Integral)
        or num_classes < 2
    ):
        raise ValueError("num_classes must be an integer >= 2.")
    num_classes = int(num_classes)

    pred = np.asarray(predictions)
    targ = np.asarray(targets)
    if pred.shape != targ.shape:
        raise ValueError(
            f"Prediction and target shapes differ: {pred.shape} != {targ.shape}."
        )

    mask = np.ones(targ.shape, dtype=bool)
    if ignore_index is not None:
        mask &= targ != ignore_index
    if valid is not None:
        valid_arr = np.asarray(valid)
        if valid_arr.shape != targ.shape:
            raise ValueError(
                f"Valid-area and target shapes differ: {valid_arr.shape} != {targ.shape}."
            )
        mask &= np.isfinite(valid_arr) & (valid_arr > 0.5)

    t_valid = targ[mask]
    p_valid = pred[mask]
    if t_valid.size > 0:
        if not np.all(np.isfinite(t_valid)) or not np.all(np.isfinite(p_valid)):
            raise ValueError("Predictions and targets must be finite on valid pixels.")
        if not np.issubdtype(t_valid.dtype, np.integer):
            if not np.all(t_valid == np.floor(t_valid)):
                raise ValueError("Targets must contain integer class indices.")
            t_valid = t_valid.astype(np.int64)
        else:
            t_valid = t_valid.astype(np.int64, copy=False)
        if not np.issubdtype(p_valid.dtype, np.integer):
            if not np.all(p_valid == np.floor(p_valid)):
                raise ValueError("Predictions must contain integer class indices.")
            p_valid = p_valid.astype(np.int64)
        else:
            p_valid = p_valid.astype(np.int64, copy=False)

        if (
            t_valid.min() < 0
            or t_valid.max() >= num_classes
            or p_valid.min() < 0
            or p_valid.max() >= num_classes
        ):
            raise ValueError(
                f"Class indices must lie in [0, {num_classes - 1}] on valid pixels."
            )
        cm = np.bincount(
            t_valid * num_classes + p_valid,
            minlength=num_classes * num_classes,
        ).reshape(num_classes, num_classes)
    else:
        cm = np.zeros((num_classes, num_classes), dtype=np.int64)

    if "confusion_matrix" not in counts:
        counts["num_classes"] = num_classes
        counts["confusion_matrix"] = [[int(v) for v in row] for row in cm.tolist()]
    else:
        if int(counts["num_classes"]) != num_classes:
            raise ValueError("num_classes does not match existing confusion_matrix.")
        existing = counts["confusion_matrix"]
        for i in range(num_classes):
            for j in range(num_classes):
                existing[i][j] += int(cm[i, j])
    return counts


def update_regression_counts(counts: dict, predictions, targets, valid=None) -> dict:
    """Accumulate exact pooled regression statistics (RMSE, MAE, R2) into ``counts``.

    Pixels where ``targets`` is non-finite (e.g. NoData) or ``valid`` is
    non-finite / ``<= 0.5`` are ignored; non-finite ``predictions`` on valid
    pixels raise ``ValueError``.
    """
    pred = np.asarray(predictions, dtype=np.float64)
    targ = np.asarray(targets, dtype=np.float64)
    if pred.shape != targ.shape:
        raise ValueError(
            f"Prediction and target shapes differ: {pred.shape} != {targ.shape}."
        )
    mask = np.isfinite(targ)
    if valid is not None:
        valid_arr = np.asarray(valid)
        if valid_arr.shape != targ.shape:
            raise ValueError(
                f"Valid-area and target shapes differ: {valid_arr.shape} != {targ.shape}."
            )
        mask &= np.isfinite(valid_arr) & (valid_arr > 0.5)

    p_valid = pred[mask]
    t_valid = targ[mask]
    if p_valid.size > 0 and not np.all(np.isfinite(p_valid)):
        raise ValueError("Predictions must be finite on valid pixels.")

    n_b = int(t_valid.size)
    if n_b == 0:
        counts.setdefault("count", 0)
        counts.setdefault("sum_sq_err", 0.0)
        counts.setdefault("sum_abs_err", 0.0)
        counts.setdefault("mean_y", 0.0)
        counts.setdefault("m2_y", 0.0)
        return counts

    err = p_valid - t_valid
    t0 = float(t_valid[0])
    centered = t_valid - t0
    mean_offset = float(np.mean(centered))
    m2_b = float(np.sum((centered - mean_offset) ** 2))
    batch_stats = {
        "count": n_b,
        "sum_sq_err": float(np.sum(err * err)),
        "sum_abs_err": float(np.sum(np.abs(err))),
        "mean_y": t0 + mean_offset,
        "mean_origin": t0,
        "mean_offset": mean_offset,
        "m2_y": m2_b,
    }
    return add_counts(counts, batch_stats)


def detection_counts_from_boxes(
    gt_boxes,
    gt_labels,
    pred_boxes,
    pred_labels,
    pred_scores,
    iou_threshold: float = 0.5,
) -> dict:
    """Compute per-class detection match statistics for one image (COCO-style AP pooling).

    Zero-area boxes (for example, detections clipped to a tile edge) are
    accepted and never match, so they count as false positives or negatives.

    Raises:
        ValueError: If a box is non-finite or inverted (``x2 < x1`` or
            ``y2 < y1``), a class label is not a non-negative integer, a
            score is non-finite, or input lengths disagree.
    """
    if not np.isfinite(iou_threshold) or not 0.0 < iou_threshold <= 1.0:
        raise ValueError("iou_threshold must be in (0, 1].")

    gb = np.asarray(gt_boxes, dtype=np.float64).reshape(-1, 4)
    pb = np.asarray(pred_boxes, dtype=np.float64).reshape(-1, 4)
    ps = np.asarray(pred_scores, dtype=np.float64).ravel()

    for name, boxes in (("gt_boxes", gb), ("pred_boxes", pb)):
        if boxes.size > 0 and (
            not np.all(np.isfinite(boxes))
            or np.any(boxes[:, 2] < boxes[:, 0])
            or np.any(boxes[:, 3] < boxes[:, 1])
        ):
            raise ValueError(
                f"{name} must contain finite XYXY boxes with x2 >= x1 and y2 >= y1."
            )

    def _validate_labels(labels, name: str) -> np.ndarray:
        raw = (
            np.asarray(labels)
            if isinstance(labels, np.ndarray)
            else np.asarray(labels, dtype=object)
        )
        error = f"{name} must contain non-negative integer class IDs."
        if raw.size == 0:
            return np.empty(0, dtype=np.int64)
        if raw.dtype.kind in {"i", "u"}:
            if raw.size > 0 and (
                np.any(raw < 0)
                or (raw.dtype.kind == "u" and np.any(raw > np.iinfo(np.int64).max))
            ):
                raise ValueError(error)
            return raw.astype(np.int64).ravel()
        if raw.dtype.kind == "f":
            # Widen first so the range check cannot overflow small float dtypes.
            raw = raw.astype(np.promote_types(raw.dtype, np.float64))
            if raw.size > 0 and (
                not np.all(np.isfinite(raw))
                or np.any(raw < 0)
                or np.any(raw != np.floor(raw))
                or np.any(raw >= 2**63)
            ):
                raise ValueError(error)
            return raw.astype(np.int64).ravel()
        if raw.dtype.kind != "O":
            raise ValueError(error)

        values = []
        for value in raw.flat:
            if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
                raise ValueError(error)
            try:
                integer = int(value)
            except (OverflowError, TypeError, ValueError) as exc:
                raise ValueError(error) from exc
            if value != integer or not 0 <= integer <= np.iinfo(np.int64).max:
                raise ValueError(error)
            values.append(integer)
        return np.asarray(values, dtype=np.int64)

    gl = _validate_labels(gt_labels, "gt_labels")
    pl = _validate_labels(pred_labels, "pred_labels")

    if len(gb) != len(gl):
        raise ValueError("gt_boxes and gt_labels must have the same length.")
    if not (len(pb) == len(pl) == len(ps)):
        raise ValueError(
            "pred_boxes, pred_labels, and pred_scores must have the same length."
        )
    if ps.size > 0 and not np.all(np.isfinite(ps)):
        raise ValueError("pred_scores must be finite.")

    all_classes = sorted(set(gl.tolist()) | set(pl.tolist()))
    detections: dict[str, dict[str, Any]] = {}

    for cls_id in all_classes:
        g_idx = np.flatnonzero(gl == cls_id)
        p_idx = np.flatnonzero(pl == cls_id)
        n_gt = int(len(g_idx))
        if len(p_idx) == 0:
            detections[str(cls_id)] = {
                "n_gt": n_gt,
                "scores": [],
                "tp_flags": [],
                "matched_iou_sum": 0.0,
            }
            continue

        cls_pb = pb[p_idx]
        cls_ps = ps[p_idx]
        order = np.argsort(-cls_ps, kind="stable")
        cls_pb = cls_pb[order]
        cls_ps = cls_ps[order]

        tp_flags: list[int] = []
        matched_iou_sum = 0.0
        if n_gt == 0:
            tp_flags = [0] * len(cls_pb)
        else:
            cls_gb = gb[g_idx]
            used_gt: set[int] = set()
            g_areas = np.maximum(0.0, cls_gb[:, 2] - cls_gb[:, 0]) * np.maximum(
                0.0, cls_gb[:, 3] - cls_gb[:, 1]
            )
            for box in cls_pb:
                p_area = max(0.0, box[2] - box[0]) * max(0.0, box[3] - box[1])
                ix1 = np.maximum(box[0], cls_gb[:, 0])
                iy1 = np.maximum(box[1], cls_gb[:, 1])
                ix2 = np.minimum(box[2], cls_gb[:, 2])
                iy2 = np.minimum(box[3], cls_gb[:, 3])
                inter = np.maximum(0.0, ix2 - ix1) * np.maximum(0.0, iy2 - iy1)
                union = p_area + g_areas - inter
                ious = np.where(union > 0, inter / union, 0.0)

                best_g = -1
                best_iou = iou_threshold - 1e-12
                for gi in range(n_gt):
                    if (
                        gi not in used_gt
                        and ious[gi] >= iou_threshold
                        and ious[gi] > best_iou
                    ):
                        best_iou = float(ious[gi])
                        best_g = gi
                if best_g >= 0:
                    used_gt.add(best_g)
                    tp_flags.append(1)
                    matched_iou_sum += best_iou
                else:
                    tp_flags.append(0)

        detections[str(cls_id)] = {
            "n_gt": n_gt,
            "scores": [float(s) for s in cls_ps.tolist()],
            "tp_flags": tp_flags,
            "matched_iou_sum": float(matched_iou_sum),
        }

    return {"detections": detections, "iou_threshold": float(iou_threshold)}


def update_detection_counts(
    counts: dict,
    gt_boxes,
    gt_labels,
    pred_boxes,
    pred_labels,
    pred_scores,
    iou_threshold: float = 0.5,
) -> dict:
    """Accumulate detection match statistics from one image into ``counts``."""
    image_counts = detection_counts_from_boxes(
        gt_boxes,
        gt_labels,
        pred_boxes,
        pred_labels,
        pred_scores,
        iou_threshold=iou_threshold,
    )
    return add_counts(counts, image_counts)


def _compute_average_precision(
    n_gt: int, scores: list[float], tp_flags: list[int]
) -> float | None:
    """Compute all-point interpolated Average Precision (COCO/VOC-2010 standard)."""
    if n_gt <= 0:
        return None
    if not scores:
        return 0.0
    order = np.argsort(-np.asarray(scores, dtype=np.float64), kind="stable")
    tp = np.asarray(tp_flags, dtype=np.float64)[order]
    fp = 1.0 - tp
    tp_cum = np.cumsum(tp)
    fp_cum = np.cumsum(fp)
    recalls = tp_cum / float(n_gt)
    precisions = tp_cum / np.maximum(tp_cum + fp_cum, 1e-12)

    mrec = np.concatenate(([0.0], recalls, [1.0]))
    mpre = np.concatenate(([0.0], precisions, [0.0]))
    for i in range(len(mpre) - 2, -1, -1):
        mpre[i] = max(mpre[i], mpre[i + 1])
    idx = np.flatnonzero(mrec[1:] != mrec[:-1])
    return float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))


def metrics_from_counts(counts: dict) -> dict:
    """Score a counts dict (binary/instance, multi-class CM, regression, or detection)."""
    if "confusion_matrix" in counts:
        cm = np.asarray(counts["confusion_matrix"], dtype=np.float64)
        summary = _confusion_matrix_summary(cm)
        summary.pop("support", None)
        return {**counts, **summary}

    if "mean_y" in counts and "m2_y" in counts and "count" in counts:
        n = int(counts.get("count", 0))
        sum_sq = float(counts.get("sum_sq_err", 0.0))
        sum_abs = float(counts.get("sum_abs_err", 0.0))
        m2_y = float(counts.get("m2_y", 0.0))
        rmse = float(math.sqrt(sum_sq / n)) if n > 0 else 0.0
        mae = float(sum_abs / n) if n > 0 else 0.0
        if m2_y > 0:
            r2 = float(1.0 - sum_sq / m2_y)
        else:
            r2 = 1.0 if (n > 0 and sum_sq == 0.0) else 0.0
        return {**counts, "rmse": rmse, "mae": mae, "r2": r2}

    if "detections" in counts:
        ap_per_class: dict[str, float | None] = {}
        total_tp = total_fp = total_fn = 0
        matched_iou_sum = 0.0
        matched_iou_available = True
        for cls_key, cls_data in counts["detections"].items():
            n_gt = int(cls_data["n_gt"])
            tp_c = int(sum(cls_data["tp_flags"]))
            fp_c = int(len(cls_data["tp_flags"]) - tp_c)
            fn_c = max(0, n_gt - tp_c)
            total_tp += tp_c
            total_fp += fp_c
            total_fn += fn_c
            cls_matched_iou_sum = cls_data.get("matched_iou_sum")
            if tp_c > 0 and cls_matched_iou_sum is None:
                matched_iou_available = False
            elif cls_matched_iou_sum is not None:
                matched_iou_sum += float(cls_matched_iou_sum)
            ap_per_class[cls_key] = _compute_average_precision(
                n_gt, cls_data["scores"], cls_data["tp_flags"]
            )
        valid_aps = [v for v in ap_per_class.values() if v is not None]
        map_val = float(np.mean(valid_aps)) if valid_aps else None
        precision = total_tp / (total_tp + total_fp) if (total_tp + total_fp) else 0.0
        recall = total_tp / (total_tp + total_fn) if (total_tp + total_fn) else 0.0
        f1 = (
            2 * precision * recall / (precision + recall)
            if (precision + recall)
            else 0.0
        )
        mean_matched_iou = (
            (0.0 if total_tp == 0 else matched_iou_sum / total_tp)
            if matched_iou_available
            else None
        )
        return {
            **counts,
            "tp": total_tp,
            "fp": total_fp,
            "fn": total_fn,
            "precision": float(precision),
            "recall": float(recall),
            "f1": float(f1),
            "mean_matched_iou": mean_matched_iou,
            "ap_per_class": ap_per_class,
            "map": map_val,
        }

    tp = counts.get("tp", 0)
    fp = counts.get("fp", 0)
    fn = counts.get("fn", 0)

    iou = tp / (tp + fp + fn) if (tp + fp + fn) else 0.0
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0

    out = {**counts, "iou": iou, "precision": precision, "recall": recall, "f1": f1}
    if "matched_iou_sum" in counts:
        # Mean IoU over matched (true-positive) pairs: the boundary quality of
        # the objects that were detected, which F1 says nothing about.
        out["mean_matched_iou"] = counts["matched_iou_sum"] / tp if tp else 0.0
    return out


_RAW_STATE_KEYS = {
    "tp",
    "fp",
    "fn",
    "tn",
    "matched_iou_sum",
    "confusion_matrix",
    "num_classes",
    "count",
    "sum_sq_err",
    "sum_abs_err",
    "mean_y",
    "mean_origin",
    "mean_offset",
    "m2_y",
    "detections",
    "iou_threshold",
}


def _counts_schema_kind(counts: dict) -> str:
    """Identify the OOF counts schema family for homogeneous pooling checks."""
    if "confusion_matrix" in counts:
        return "confusion_matrix"
    if "mean_y" in counts and "m2_y" in counts and "count" in counts:
        return "regression"
    if "detections" in counts:
        return "detections"
    return "binary"


def summarize_oof(fold_oofs: list[dict[str, dict]]) -> dict:
    """Pool per-fold OOF counts ({target: counts}) into micro and macro metrics."""
    targets = list(dict.fromkeys(t for oof in fold_oofs for t in oof))
    micro = {}
    macro = {}
    for target in targets:
        per_fold = [oof[target] for oof in fold_oofs if target in oof]
        kinds = {_counts_schema_kind(c) for c in per_fold}
        if len(kinds) > 1:
            raise ValueError(
                f"Cannot pool mixed OOF count schemas for {target!r}: {sorted(kinds)}."
            )
        pooled: dict = {}
        for counts in per_fold:
            add_counts(pooled, counts)
        micro[target] = metrics_from_counts(pooled)
        scored = [metrics_from_counts(c) for c in per_fold]
        metric_names = [
            name
            for name, val in micro[target].items()
            if name not in _RAW_STATE_KEYS
            and (
                (isinstance(val, (int, float)) and not isinstance(val, bool))
                or val is None
            )
        ]
        macro[target] = {}
        for name in metric_names:
            vals = [
                m[name]
                for m in scored
                if name in m
                and isinstance(m[name], (int, float))
                and not isinstance(m[name], bool)
            ]
            if vals:
                macro[target][name] = float(np.mean(vals))
            elif micro[target][name] is None:
                macro[target][name] = None
    return {"micro": micro, "macro": macro}


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------


def _validate_split_indices(
    n_samples: int, train_indices: list[int], val_indices: list[int]
) -> tuple[list[int], list[int]]:
    """Validate explicit disjoint subsets; omitted samples remain unused."""
    cleaned = []
    for name, indices in (
        ("train_indices", train_indices),
        ("val_indices", val_indices),
    ):
        values = list(indices)
        if not values:
            raise ValueError(f"{name} must not be empty.")
        if any(isinstance(i, bool) or not isinstance(i, Integral) for i in values):
            raise ValueError(f"{name} must contain integer indices.")
        if any(i < 0 or i >= n_samples for i in values):
            raise ValueError(f"{name} contains indices outside [0, {n_samples - 1}].")
        if len(set(values)) != len(values):
            raise ValueError(f"{name} contains duplicate indices.")
        cleaned.append([int(i) for i in values])
    if set(cleaned[0]) & set(cleaned[1]):
        raise ValueError("train_indices and val_indices must be disjoint.")
    return cleaned[0], cleaned[1]


def _read_json(path: Path) -> Any | None:
    """Read persisted experiment state, or return None when no file exists."""
    if not path.exists():
        return None
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def _write_json(path: Path, data: Any) -> None:
    """Replace a JSON file atomically, preserving the old file on write failure."""
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=path.parent, delete=False
        ) as fh:
            temporary = Path(fh.name)
            json.dump(data, fh, indent=2, allow_nan=False)
            fh.write("\n")
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def _validate_oof(oof: Any) -> None:
    """Reject ratios, malformed counts, and non-finite callback results."""
    if not isinstance(oof, dict) or not oof:
        raise ValueError("oof must be a non-empty mapping of target names to counts.")
    for target, counts in oof.items():
        if not isinstance(target, str) or not isinstance(counts, dict):
            raise ValueError("Each oof target must map a string name to a counts dict.")

        if "confusion_matrix" in counts:
            if set(counts) != {"confusion_matrix", "num_classes"}:
                raise ValueError(
                    f"OOF confusion matrix target {target!r} must have exact keys "
                    "'confusion_matrix' and 'num_classes'."
                )
            num_classes = counts["num_classes"]
            if (
                isinstance(num_classes, bool)
                or not isinstance(num_classes, int)
                or num_classes < 2
            ):
                raise ValueError(f"Invalid num_classes in {target!r}: {num_classes!r}.")
            cm = counts["confusion_matrix"]
            if not isinstance(cm, list) or len(cm) != num_classes:
                raise ValueError(
                    f"confusion_matrix in {target!r} must have {num_classes} rows."
                )
            for row in cm:
                if not isinstance(row, list) or len(row) != num_classes:
                    raise ValueError(
                        f"Every confusion_matrix row in {target!r} must have length {num_classes}."
                    )
                for val in row:
                    if isinstance(val, bool) or not isinstance(val, int) or val < 0:
                        raise ValueError(
                            f"Invalid confusion_matrix entry in {target!r}: {val!r}."
                        )
            continue

        if any(
            k in counts
            for k in (
                "count",
                "sum_sq_err",
                "sum_abs_err",
                "mean_y",
                "mean_origin",
                "mean_offset",
                "m2_y",
            )
        ):
            required = {"count", "sum_sq_err", "sum_abs_err", "mean_y", "m2_y"}
            allowed = required | {"mean_origin", "mean_offset"}
            if not required.issubset(counts) or set(counts) - allowed:
                raise ValueError(
                    f"OOF regression target {target!r} has invalid keys: {sorted(counts)}."
                )
            n = counts["count"]
            if isinstance(n, bool) or not isinstance(n, int) or n < 0:
                raise ValueError(f"Invalid regression count in {target!r}: {n!r}.")
            for fname in (
                "sum_sq_err",
                "sum_abs_err",
                "mean_y",
                "m2_y",
                "mean_origin",
                "mean_offset",
            ):
                if fname not in counts:
                    continue
                val = counts[fname]
                if (
                    isinstance(val, bool)
                    or not isinstance(val, (int, float))
                    or not np.isfinite(val)
                ):
                    raise ValueError(
                        f"Invalid regression {fname} in {target!r}: {val!r}."
                    )
                if fname in ("sum_sq_err", "sum_abs_err", "m2_y") and val < 0:
                    raise ValueError(f"Regression {fname} in {target!r} must be >= 0.")
            continue

        if "detections" in counts:
            if set(counts) - {"detections", "iou_threshold"}:
                raise ValueError(
                    f"OOF detection target {target!r} contains unsupported keys."
                )
            if "iou_threshold" not in counts:
                raise ValueError(
                    f"OOF detection target {target!r} must include 'iou_threshold'."
                )
            thr = counts["iou_threshold"]
            if (
                isinstance(thr, bool)
                or not isinstance(thr, (int, float))
                or not np.isfinite(thr)
                or not 0.0 < float(thr) <= 1.0
            ):
                raise ValueError(f"Invalid iou_threshold in {target!r}: {thr!r}.")
            dets = counts["detections"]
            if not isinstance(dets, dict):
                raise ValueError(f"detections in {target!r} must be a dict.")
            for cls_key, entry in dets.items():
                if not isinstance(cls_key, str) or not isinstance(entry, dict):
                    raise ValueError(f"Invalid detection class entry in {target!r}.")
                if not {"n_gt", "scores", "tp_flags"}.issubset(entry):
                    raise ValueError(
                        f"Detection entry {target}.{cls_key} missing required fields."
                    )
                if set(entry) - {"n_gt", "scores", "tp_flags", "matched_iou_sum"}:
                    raise ValueError(
                        f"Detection entry {target}.{cls_key} contains unsupported fields."
                    )
                n_gt = entry["n_gt"]
                if isinstance(n_gt, bool) or not isinstance(n_gt, int) or n_gt < 0:
                    raise ValueError(f"Invalid n_gt in {target}.{cls_key}: {n_gt!r}.")
                scores = entry["scores"]
                tp_flags = entry["tp_flags"]
                if (
                    not isinstance(scores, list)
                    or not isinstance(tp_flags, list)
                    or len(scores) != len(tp_flags)
                ):
                    raise ValueError(
                        f"scores and tp_flags in {target}.{cls_key} must be equal-length lists."
                    )
                for s in scores:
                    if (
                        isinstance(s, bool)
                        or not isinstance(s, (int, float))
                        or not np.isfinite(s)
                    ):
                        raise ValueError(f"Invalid score in {target}.{cls_key}: {s!r}.")
                for f_val in tp_flags:
                    if isinstance(f_val, bool) or f_val not in (0, 1):
                        raise ValueError(
                            f"Invalid tp_flag in {target}.{cls_key}: {f_val!r}."
                        )
                tp_sum = sum(tp_flags)
                if tp_sum > n_gt:
                    raise ValueError(
                        f"Detection tp_flags sum ({tp_sum}) cannot exceed n_gt ({n_gt}) in {target}.{cls_key}."
                    )
                if "matched_iou_sum" in entry and entry["matched_iou_sum"] is not None:
                    iou_sum = entry["matched_iou_sum"]
                    min_expected = (
                        float(tp_sum) * float(thr) - 1e-9 if tp_sum > 0 else 0.0
                    )
                    if (
                        isinstance(iou_sum, bool)
                        or not isinstance(iou_sum, (int, float))
                        or not np.isfinite(iou_sum)
                        or iou_sum < min_expected
                        or iou_sum > tp_sum + 1e-9
                    ):
                        raise ValueError(
                            f"Invalid matched_iou_sum in {target}.{cls_key}: {iou_sum!r}."
                        )
            continue

        if not {"tp", "fp", "fn"}.issubset(counts):
            raise ValueError(f"OOF target {target!r} must include tp, fp, and fn.")
        if set(counts) - {"tp", "fp", "fn", "tn", "matched_iou_sum"}:
            raise ValueError(f"OOF target {target!r} contains unsupported count names.")
        for name, value in counts.items():
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not np.isfinite(value)
                or value < 0
                or (name != "matched_iou_sum" and value != int(value))
            ):
                raise ValueError(f"Invalid OOF count {target}.{name}: {value!r}.")
        if counts.get("matched_iou_sum", 0) > counts["tp"]:
            raise ValueError("matched_iou_sum cannot exceed tp.")


def _mean(values: list) -> float | None:
    """Average numeric callback fields, excluding missing and boolean values."""
    vals = [
        v for v in values if isinstance(v, (int, float)) and not isinstance(v, bool)
    ]
    return sum(vals) / len(vals) if vals else None


def _numpy_scalar_to_python(value: Any) -> Any:
    """Convert NumPy scalars for JSON while rejecting unsupported result types."""
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(
        f"Callback result is not JSON serializable: {type(value).__name__}."
    )


def spatial_kfold_split(
    tile_paths: Any,
    k: int = 5,
    seed: int = 42,
    method: str = "block",
    block_size: float | tuple[float, float] | None = None,
    buffer_distance: float = 0.0,
    bounds: Any = None,
    crs: Any = None,
    stratify_masks: Any = None,
) -> dict[str, Any]:
    """Partition geospatial tiles into spatial k-fold groups with optional exclusion buffers.

    Extracts each tile's spatial footprint (from GeoTIFF metadata via
    ``rasterio``, explicit ``bounds`` dicts/sequences, or a ``GeoDataFrame``),
    groups neighboring tiles into spatial blocks or bands so adjacent tiles stay
    in the same fold, and optionally removes training tiles within
    ``buffer_distance`` of any held-out validation tile per fold.

    Args:
        tile_paths: Sequence of tile file paths, sequence of dicts containing
            ``{"path": ..., "bounds": (minx, miny, maxx, maxy), "crs": ...}``,
            or a ``geopandas.GeoDataFrame`` of tile footprints.
        k: Number of folds (>= 2). Defaults to 5.
        seed: Random seed for deterministic group-to-fold assignment.
        method: Spatial grouping method: ``"block"`` (regular 2D grid blocks)
            or ``"band"`` (``k`` contiguous bands along the longer axis of the
            tile extent).
        block_size: Block width (scalar) or ``(bx, by)`` in CRS units (meters for
            projected CRSs; degrees for geographic CRSs such as EPSG:4326) for
            ``method="block"``. When ``None``, automatically sized to produce at
            least ``k`` distinct non-empty spatial blocks when possible.
        buffer_distance: Exclusion buffer halo in CRS units (meters for
            projected CRSs; degrees for geographic CRSs such as EPSG:4326).
            When ``> 0``, any training tile in a fold whose footprint lies closer
            than ``buffer_distance`` to any validation tile in that fold is removed
            from ``fold["train"]`` and listed in ``fold["excluded"]``.
        bounds: Optional explicit spatial bounds overriding raster metadata.
        crs: Optional target CRS for unifying mixed-CRS tiles.
        stratify_masks: Optional mask paths aligned with ``tile_paths`` for
            class-stratified block-to-fold assignment (only supported with
            ``method="block"``).

    Returns:
        Dictionary with:
            - ``"groups"``: List of group ID strings aligned with ``tile_paths``.
            - ``"folds"``: List of ``k`` dicts with ``"train"``, ``"val"``, and
              ``"excluded"`` index lists. Pass ``folds=split["folds"]`` to
              ``run_kfold`` whenever preserving the splitter's class-stratified
              fold assignment or ``buffer_distance > 0`` exclusion halos;
              passing only ``groups=split["groups"]`` re-shuffles groups without
              stratification or buffer exclusions.
            - ``"tile_paths"``: List of resolved tile path strings.
            - ``"metadata"``: Dict recording method, k, seed, block_size,
              buffer_distance, crs, n_samples, n_groups, and stratified flag.
    """
    if isinstance(k, bool) or not isinstance(k, Integral) or k < 2:
        raise ValueError("k must be an integer >= 2.")
    if buffer_distance < 0 or not np.isfinite(buffer_distance):
        raise ValueError(
            f"buffer_distance must be finite and >= 0, got {buffer_distance!r}."
        )
    method_norm = method.lower()
    if method_norm not in {"block", "band"}:
        raise ValueError(f"method must be 'block' or 'band', got {method!r}.")
    if stratify_masks is not None and method_norm != "block":
        raise ValueError("stratify_masks is only supported with method='block'.")
    if block_size is not None and method_norm != "block":
        raise ValueError("block_size is only supported with method='block'.")

    from shapely.geometry import box

    records: list[dict[str, Any]] = []
    if hasattr(tile_paths, "geometry") and hasattr(tile_paths, "iterrows"):
        geom_col = tile_paths.geometry
        for pos, (idx, row) in enumerate(tile_paths.iterrows()):
            path_val = str(row["path"]) if "path" in tile_paths.columns else str(idx)
            records.append(
                {
                    "path": path_val,
                    "geom": geom_col.iloc[pos],
                    "crs": tile_paths.crs,
                }
            )
    else:
        tile_list = list(tile_paths)
        for i, entry in enumerate(tile_list):
            tile_crs = None
            tile_geom = None
            if isinstance(entry, dict):
                path_val = str(entry["path"])
                tile_crs = entry.get("crs")
                if "geometry" in entry and entry["geometry"] is not None:
                    tile_geom = entry["geometry"]
                elif "bounds" in entry and entry["bounds"] is not None:
                    tile_geom = box(*entry["bounds"])
            else:
                path_val = os.fspath(entry)

            if tile_geom is None and bounds is not None:
                if hasattr(bounds, "geometry"):
                    tile_geom = bounds.geometry.iloc[i]
                    tile_crs = bounds.crs
                elif isinstance(bounds, dict):
                    b_val = bounds.get(path_val, bounds.get(os.path.basename(path_val)))
                    if b_val is not None:
                        tile_geom = (
                            b_val if hasattr(b_val, "geom_type") else box(*b_val)
                        )
                else:
                    b_val = bounds[i]
                    tile_geom = b_val if hasattr(b_val, "geom_type") else box(*b_val)

            if tile_geom is None:
                import rasterio
                from shapely.geometry import Polygon

                with rasterio.open(path_val) as src:
                    w, h = src.width, src.height
                    t = src.transform
                    corners = [
                        (t.a * col + t.b * row + t.c, t.d * col + t.e * row + t.f)
                        for col, row in ((0, 0), (w, 0), (w, h), (0, h))
                    ]
                    tile_geom = Polygon(corners)
                    tile_crs = src.crs

            records.append({"path": str(path_val), "geom": tile_geom, "crs": tile_crs})

    n_samples = len(records)
    if n_samples < k:
        raise ValueError(f"k ({k}) cannot exceed number of tiles ({n_samples}).")

    common_crs = crs
    if common_crs is None:
        for rec in records:
            if rec["crs"] is not None:
                common_crs = rec["crs"]
                break

    if common_crs is not None and any(rec["crs"] is None for rec in records):
        logger.warning(
            "Some tiles have no CRS; assuming they are already in %s.", common_crs
        )
    from rasterio.crs import CRS

    for rec in records:
        if (
            common_crs is not None
            and rec["crs"] is not None
            and CRS.from_user_input(rec["crs"]) != CRS.from_user_input(common_crs)
        ):
            from rasterio.warp import transform_geom
            from shapely.geometry import mapping, shape

            rec["geom"] = shape(
                transform_geom(rec["crs"], common_crs, mapping(rec["geom"]))
            )
            rec["crs"] = common_crs

    resolved_block_size: tuple[float, float] | None = None
    groups: list[str]
    centroids = [(rec["geom"].centroid.x, rec["geom"].centroid.y) for rec in records]

    if method_norm == "block":
        if len(set(centroids)) < k:
            raise ValueError(
                f"Only {len(set(centroids))} distinct tile centroids exist, which is "
                f"fewer than k={k}. Cannot form {k} distinct spatial blocks."
            )
        all_bounds = np.array([rec["geom"].bounds for rec in records], dtype=float)
        minx = float(all_bounds[:, 0].min())
        miny = float(all_bounds[:, 1].min())
        maxx = float(all_bounds[:, 2].max())
        maxy = float(all_bounds[:, 3].max())
        extent_x = maxx - minx
        extent_y = maxy - miny

        def _grid_groups(bx_val: float, by_val: float) -> list[str]:
            return [
                f"block_{int(math.floor((cx_val - minx) / bx_val)) if bx_val > 0 else 0}"
                f"_{int(math.floor((cy_val - miny) / by_val)) if by_val > 0 else 0}"
                for cx_val, cy_val in centroids
            ]

        if block_size is not None:
            if isinstance(block_size, (tuple, list)):
                if len(block_size) != 2:
                    raise ValueError("block_size tuple must have length 2.")
                bx, by = float(block_size[0]), float(block_size[1])
            else:
                bx = by = float(block_size)
            if bx <= 0 or by <= 0:
                raise ValueError(f"block_size must be positive, got {block_size!r}.")
            resolved_block_size = (bx, by)
            groups = _grid_groups(bx, by)
        else:
            start_axis = max(2, math.ceil(math.sqrt(float(k))))
            groups = []
            bx = by = 1.0
            n_axis = start_axis
            prev_failed = start_axis - 1
            while True:
                bx = (extent_x / n_axis) if extent_x > 0 else 1.0
                by = (extent_y / n_axis) if extent_y > 0 else 1.0
                candidate = _grid_groups(bx, by)
                groups = candidate
                if len(set(candidate)) >= k or n_axis >= n_samples:
                    break
                prev_failed = n_axis
                n_axis = min(n_samples, n_axis * 2)
            # Refine over (prev_failed, n_axis) so intermediate resolutions like 3 are not skipped
            if len(set(groups)) >= k and n_axis - prev_failed > 1:
                lo, hi = prev_failed + 1, n_axis - 1
                while lo <= hi:
                    mid = (lo + hi) // 2
                    bx_m = (extent_x / mid) if extent_x > 0 else 1.0
                    by_m = (extent_y / mid) if extent_y > 0 else 1.0
                    cand_m = _grid_groups(bx_m, by_m)
                    if len(set(cand_m)) >= k:
                        bx, by, groups = bx_m, by_m, cand_m
                        hi = mid - 1
                    else:
                        lo = mid + 1
            # Block counts are not monotonic in grid resolution, so the doubling
            # search can step over the only feasible ones; scan the skipped
            # resolutions (bounded) before giving up.
            if len(set(groups)) < k:
                for n_try in range(start_axis + 1, 1025):
                    bx_t = (extent_x / n_try) if extent_x > 0 else 1.0
                    by_t = (extent_y / n_try) if extent_y > 0 else 1.0
                    cand_t = _grid_groups(bx_t, by_t)
                    if len(set(cand_t)) >= k:
                        bx, by, groups = bx_t, by_t, cand_t
                        break
            resolved_block_size = (bx, by)

        if len(set(groups)) < k:
            raise ValueError(
                f"Only {len(set(groups))} distinct spatial blocks formed, which is "
                f"fewer than k={k}. Reduce k or specify a smaller block_size."
            )
    else:
        # Group identical footprints before forming bands so duplicates stay together
        footprint_groups: dict[tuple[float, float, float, float], list[int]] = {}
        footprint_centroids: dict[
            tuple[float, float, float, float], tuple[float, float]
        ] = {}
        for idx, rec in enumerate(records):
            fp_key = tuple(round(float(v), 9) for v in rec["geom"].bounds)
            footprint_groups.setdefault(fp_key, []).append(idx)
            footprint_centroids.setdefault(fp_key, centroids[idx])
        if len(footprint_groups) < k:
            raise ValueError(
                f"Only {len(footprint_groups)} distinct tile footprints exist, which is "
                f"fewer than k={k}. Cannot form {k} distinct spatial bands."
            )
        fp_keys = list(footprint_groups.keys())
        xs = np.array([footprint_centroids[fk][0] for fk in fp_keys], dtype=float)
        ys = np.array([footprint_centroids[fk][1] for fk in fp_keys], dtype=float)
        if np.ptp(xs) >= np.ptp(ys) and np.ptp(xs) > 0:
            fp_order = sorted(
                fp_keys,
                key=lambda fk: (footprint_centroids[fk][0], footprint_centroids[fk][1]),
            )
        else:
            fp_order = sorted(
                fp_keys,
                key=lambda fk: (footprint_centroids[fk][1], footprint_centroids[fk][0]),
            )
        groups = [""] * n_samples
        for band_idx, pos_chunk in enumerate(
            np.array_split(np.arange(len(fp_order)), k)
        ):
            for pos in pos_chunk:
                fk = fp_order[int(pos)]
                for idx in footprint_groups[fk]:
                    groups[idx] = f"band_{band_idx}"

    if stratify_masks is not None and method_norm == "block":

        def _dominant_mask_class(mask_path: str | Path) -> int:
            band_mask = None
            try:
                import rasterio

                with rasterio.open(mask_path) as src:
                    arr = src.read(1)
                    band_mask = src.read_masks(1)
                    nodata = src.nodata
            except Exception as rio_exc:
                from PIL import Image

                try:
                    arr = np.asarray(Image.open(mask_path))
                except Exception:
                    raise rio_exc from None
                if arr.ndim == 3:
                    arr = arr[:, :, 0]
                nodata = None

            valid = np.ones(arr.shape, dtype=bool)
            if band_mask is not None:
                valid &= band_mask > 0
            if nodata is not None:
                if isinstance(nodata, (float, np.floating)) and math.isnan(
                    float(nodata)
                ):
                    valid &= ~np.isnan(arr)
                else:
                    valid &= arr != nodata
            if np.issubdtype(arr.dtype, np.floating):
                valid &= np.isfinite(arr)

            vals = arr[valid]
            if vals.size == 0:
                return 0
            nonzero = vals[vals != 0]
            target_vals = nonzero if nonzero.size > 0 else vals
            unique_vals, counts = np.unique(target_vals, return_counts=True)
            return int(unique_vals[int(np.argmax(counts))])

        if isinstance(stratify_masks, dict):
            tile_classes = []
            for rec in records:
                p = rec["path"]
                mask_p = stratify_masks.get(p, stratify_masks.get(os.path.basename(p)))
                if mask_p is None:
                    raise ValueError(f"No stratification mask found for tile {p!r}.")
                tile_classes.append(_dominant_mask_class(mask_p))
        else:
            mask_list = list(stratify_masks)
            if len(mask_list) != n_samples:
                raise ValueError(
                    f"stratify_masks length ({len(mask_list)}) must match tile_paths ({n_samples})."
                )
            tile_classes = [_dominant_mask_class(m) for m in mask_list]

        from collections import Counter

        rng = np.random.default_rng(seed)
        blocks_map: dict[str, list[int]] = {}
        for idx, grp in enumerate(groups):
            blocks_map.setdefault(grp, []).append(idx)

        strata: dict[int, list[str]] = {}
        for grp in sorted(blocks_map):
            dom_cls = Counter(tile_classes[i] for i in blocks_map[grp]).most_common(1)[
                0
            ][0]
            strata.setdefault(dom_cls, []).append(grp)

        ordered_blocks: list[str] = []
        for dom_cls in sorted(strata):
            grp_list = list(strata[dom_cls])
            perm = rng.permutation(len(grp_list))
            ordered_blocks.extend(grp_list[int(i)] for i in perm)

        fold_val_sets: list[list[int]] = [[] for _ in range(k)]
        for pos, grp in enumerate(ordered_blocks):
            fold_val_sets[pos % k].extend(blocks_map[grp])

        folds = []
        for i in range(k):
            val_idx = sorted(fold_val_sets[i])
            val_set = set(val_idx)
            train_idx = [j for j in range(n_samples) if j not in val_set]
            folds.append({"train": train_idx, "val": val_idx, "excluded": []})
    else:
        base_folds = compute_fold_indices(n_samples, k, seed, groups=groups)
        folds = [{**f, "excluded": []} for f in base_folds]

    if buffer_distance > 0:
        from shapely.ops import unary_union

        for fold_idx, fold in enumerate(folds):
            val_union = unary_union([records[i]["geom"] for i in fold["val"]])
            kept_train: list[int] = []
            excluded: list[int] = []
            for idx in fold["train"]:
                if records[idx]["geom"].distance(val_union) < buffer_distance:
                    excluded.append(idx)
                else:
                    kept_train.append(idx)
            if not kept_train:
                raise ValueError(
                    f"buffer_distance={buffer_distance} excluded all training tiles in fold {fold_idx}."
                )
            fold["train"] = kept_train
            fold["excluded"] = excluded

    return {
        "groups": groups,
        "folds": folds,
        "tile_paths": [rec["path"] for rec in records],
        "metadata": {
            "method": method_norm,
            "k": k,
            "seed": seed,
            "block_size": resolved_block_size,
            "buffer_distance": float(buffer_distance),
            "crs": str(common_crs) if common_crs is not None else None,
            "n_samples": n_samples,
            "n_groups": len(set(groups)),
            "stratified": stratify_masks is not None,
        },
    }


def run_kfold(
    n_samples: int,
    k: int,
    seed: int,
    experiment_dir: str | Path,
    train_fold: Callable[[int, list[int], list[int], Path], dict],
    *,
    only_fold: int | None = None,
    sample_names: list[str] | None = None,
    metadata: dict | None = None,
    overwrite: bool = False,
    groups: list[str] | None = None,
    folds: list[dict[str, list[int]]] | None = None,
) -> dict:
    """Train and evaluate every fold, then write and return the CV summary.

    ``train_fold(fold_idx, train_indices, val_indices, fold_dir)`` must return a
    JSON-serialisable dict with an ``"oof"`` entry: ``{target: counts}``, where
    counts come from ``update_counts`` / ``instance_counts_from_labels`` summed
    over that fold's held-out samples. Other numeric entries (e.g.
    ``best_val_loss``) are averaged across folds in the summary. NumPy scalar
    counts and metrics are converted to Python values before validation/storage.

    ``only_fold`` trains a single fold. Folds that an earlier run already
    finished with the same assignment are kept from the manifest, so the summary
    still covers them. ``sample_names`` (same order as the indices) are recorded
    per fold for auditing. ``metadata`` (e.g. the training recipe) goes into the
    manifest. Restoring results requires identical sample names, groups,
    metadata, and fold assignments. ``overwrite=True`` permits rerunning in a
    non-empty directory; it never authorizes mixing incompatible experiments.
    ``groups`` optionally keeps tiles from the same scene/site together (see
    ``compute_fold_indices``). ``folds`` optionally supplies precomputed
    ``{"train", "val"}`` index dicts (e.g. ``spatial_kfold_split(...)["folds"]``)
    instead of computing them; any ``"excluded"`` indices are recorded in the
    manifest as ``excluded_indices``. Set framework seeds yourself, initialize a fresh
    model and optimizer per fold, and evaluate only the supplied held-out indices.
    This utility does not control model training or verify callback predictions.
    Calls sharing an experiment directory must run sequentially.
    """
    if (
        isinstance(n_samples, bool)
        or not isinstance(n_samples, Integral)
        or n_samples < 2
    ):
        raise ValueError("n_samples must be an integer >= 2.")
    n_samples = int(n_samples)
    if isinstance(k, bool) or not isinstance(k, Integral) or k < 2:
        raise ValueError("k must be an integer >= 2.")
    if k > n_samples:
        raise ValueError(f"k ({k}) cannot exceed number of samples ({n_samples}).")

    if folds is not None:
        if len(folds) != k:
            raise ValueError(f"folds length ({len(folds)}) must match k ({k}).")
        if groups is not None and (
            len(groups) != n_samples or any(not isinstance(g, str) for g in groups)
        ):
            raise ValueError("groups must contain one string per sample.")
        validated_folds: list[dict[str, list[int]]] = []
        seen_val: set[int] = set()
        seen_val_groups: set[str] = set()
        for f_idx, fold_entry in enumerate(folds):
            if not isinstance(fold_entry, dict) or not {"train", "val"}.issubset(
                fold_entry
            ):
                raise ValueError(
                    f"Fold {f_idx} must be a dict containing 'train' and 'val' indices."
                )
            tr, va = _validate_split_indices(
                n_samples, fold_entry["train"], fold_entry["val"]
            )
            if seen_val & set(va):
                raise ValueError("Validation folds must be pairwise disjoint.")
            if groups is not None:
                train_groups = {groups[i] for i in tr}
                val_groups = {groups[i] for i in va}
                if train_groups & val_groups:
                    raise ValueError(
                        f"Fold {f_idx} leaks groups between train and val: "
                        f"{sorted(train_groups & val_groups)}."
                    )
                if seen_val_groups & val_groups:
                    raise ValueError(
                        f"Validation folds must be disjoint by group: "
                        f"{sorted(seen_val_groups & val_groups)}."
                    )
                seen_val_groups.update(val_groups)
            seen_val.update(va)
            validated = {"train": tr, "val": va}
            excluded = fold_entry.get("excluded") or []
            if excluded:
                if any(
                    isinstance(j, bool) or not isinstance(j, Integral) for j in excluded
                ):
                    raise ValueError(f"Fold {f_idx} excluded indices must be integers.")
                ex = sorted({int(j) for j in excluded})
                if ex[0] < 0 or ex[-1] >= n_samples or set(ex) & (set(tr) | set(va)):
                    raise ValueError(
                        f"Fold {f_idx} excluded indices must be in range and "
                        "disjoint from train and val."
                    )
                validated["excluded"] = ex
            validated_folds.append(validated)
        if seen_val != set(range(n_samples)):
            missing = sorted(set(range(n_samples)) - seen_val)
            raise ValueError(
                f"Validation folds must cover every sample; missing {missing[:10]}."
            )
        folds = validated_folds
    else:
        folds = compute_fold_indices(n_samples, k, seed, groups=groups)
    if sample_names is not None and (
        len(sample_names) != n_samples
        or any(not isinstance(name, str) for name in sample_names)
        or len(set(sample_names)) != n_samples
    ):
        raise ValueError("sample_names must contain one unique string per sample.")
    if metadata is not None and not isinstance(metadata, dict):
        raise ValueError("metadata must be a dictionary.")
    if only_fold is not None and (
        isinstance(only_fold, bool)
        or not isinstance(only_fold, int)
        or not 0 <= only_fold < k
    ):
        raise ValueError(f"only_fold {only_fold} out of range [0, {k - 1}].")

    experiment_dir = Path(experiment_dir).expanduser().resolve()
    manifest_path = experiment_dir / MANIFEST_NAME
    existing_manifest = _read_json(manifest_path)
    if experiment_dir.exists() and any(experiment_dir.iterdir()) and not overwrite:
        raise FileExistsError(
            f"Experiment dir already exists and is not empty: {experiment_dir}. "
            "Pass overwrite=True to continue."
        )
    # Persist the exact fold assignment for reproducibility / auditing.
    manifest: dict[str, Any] = {
        "schema_version": 1,
        "n_samples": n_samples,
        "folds": k,
        "fold_seed": seed,
        "metadata": metadata or {},
        "sample_names": sample_names,
        "groups": groups,
        "fold_assignment": {},
    }
    for i, fold in enumerate(folds):
        entry: dict[str, Any] = {
            "train_indices": fold["train"],
            "val_indices": fold["val"],
        }
        if fold.get("excluded"):
            entry["excluded_indices"] = fold["excluded"]
        if sample_names is not None:
            entry["val_samples"] = [sample_names[j] for j in fold["val"]]
        manifest["fold_assignment"][f"fold_{i}"] = entry

    # Round-trip before any writes to validate JSON and compare persisted values.
    manifest = json.loads(json.dumps(manifest, allow_nan=False))
    if only_fold is not None and existing_manifest is not None:
        for key in (
            "schema_version",
            "n_samples",
            "folds",
            "fold_seed",
            "metadata",
            "sample_names",
            "groups",
        ):
            if existing_manifest.get(key) != manifest[key]:
                raise ValueError(
                    f"Cannot reuse results: manifest {key} differs. Use a new experiment_dir."
                )
        old_assignment = {
            name: {key: value for key, value in entry.items() if key != "result"}
            for name, entry in existing_manifest.get("fold_assignment", {}).items()
        }
        if old_assignment != manifest["fold_assignment"]:
            raise ValueError("Cannot reuse results: fold assignments differ.")
        # Keep other folds' finished results when their assignment is unchanged.
        for fold_name, existing_entry in existing_manifest.get(
            "fold_assignment", {}
        ).items():
            if (
                fold_name not in manifest["fold_assignment"]
                or fold_name == f"fold_{only_fold}"
            ):
                continue
            new_entry = manifest["fold_assignment"][fold_name]
            if (
                existing_entry.get("train_indices") == new_entry["train_indices"]
                and existing_entry.get("val_indices") == new_entry["val_indices"]
            ):
                manifest["fold_assignment"][fold_name] = existing_entry

    experiment_dir.mkdir(parents=True, exist_ok=True)
    # An interrupted rerun must not leave a stale successful summary behind.
    (experiment_dir / SUMMARY_NAME).unlink(missing_ok=True)
    _write_json(manifest_path, manifest)
    logger.info("Wrote fold manifest: %s", manifest_path)

    fold_range = range(k) if only_fold is None else [only_fold]
    overall_start = time.monotonic()

    for fold_idx in fold_range:
        fold = folds[fold_idx]
        fold_name = f"fold_{fold_idx}"
        fold_dir = experiment_dir / fold_name
        fold_dir.mkdir(parents=True, exist_ok=True)

        logger.info(
            "Fold %s/%s: %s train, %s validation samples",
            fold_idx + 1,
            k,
            len(fold["train"]),
            len(fold["val"]),
        )

        fold_start = time.monotonic()
        result = train_fold(fold_idx, list(fold["train"]), list(fold["val"]), fold_dir)
        if not isinstance(result, dict) or "oof" not in result:
            raise ValueError(
                f"train_fold must return a dict with an 'oof' entry (fold {fold_idx})."
            )
        if isinstance(result["oof"], dict) and any(
            not isinstance(target, str) for target in result["oof"]
        ):
            raise ValueError("OOF target names must be strings.")
        result = json.loads(
            json.dumps(result, allow_nan=False, default=_numpy_scalar_to_python)
        )
        _validate_oof(result["oof"])

        def _norm_keys(counts_dict: dict) -> set[str]:
            if _counts_schema_kind(counts_dict) == "regression":
                return set(counts_dict) - {"mean_origin", "mean_offset"}
            return set(counts_dict)

        for entry in manifest["fold_assignment"].values():
            if "result" in entry:
                previous = entry["result"]["oof"]
                if {
                    t: (_counts_schema_kind(c), _norm_keys(c))
                    for t, c in previous.items()
                } != {
                    t: (_counts_schema_kind(c), _norm_keys(c))
                    for t, c in result["oof"].items()
                }:
                    raise ValueError(
                        "All folds must report the same OOF targets and count names."
                    )
                for target_name, prev_counts in previous.items():
                    new_counts = result["oof"][target_name]
                    if "num_classes" in prev_counts and prev_counts[
                        "num_classes"
                    ] != new_counts.get("num_classes"):
                        raise ValueError(
                            f"All folds must report the same num_classes for {target_name!r}: "
                            f"{prev_counts['num_classes']} vs {new_counts.get('num_classes')}."
                        )
                    if "iou_threshold" in prev_counts and prev_counts[
                        "iou_threshold"
                    ] != new_counts.get("iou_threshold"):
                        raise ValueError(
                            f"All folds must report the same iou_threshold for {target_name!r}: "
                            f"{prev_counts['iou_threshold']} vs {new_counts.get('iou_threshold')}."
                        )
        result = {**result, "minutes": round((time.monotonic() - fold_start) / 60.0, 2)}

        _write_json(
            fold_dir / "oof_metrics.json",
            {
                target: metrics_from_counts(counts)
                for target, counts in result["oof"].items()
            },
        )
        manifest["fold_assignment"][fold_name]["result"] = result
        _write_json(manifest_path, manifest)
        logger.info("Fold %s done in %.1f min", fold_idx, result["minutes"])

    # Cross-validation summary across every fold with a result (trained now or restored).
    completed = [
        (i, manifest["fold_assignment"][f"fold_{i}"]["result"])
        for i in range(k)
        if "result" in manifest["fold_assignment"][f"fold_{i}"]
    ]
    scalar_names = list(
        dict.fromkeys(
            name
            for _, result in completed
            for name, value in result.items()
            if name != "oof"
            and isinstance(value, (int, float))
            and not isinstance(value, bool)
        )
    )
    summary = {
        "folds": k,
        "folds_completed": [i for i, _ in completed],
        "complete": len(completed) == k,
        "oof": summarize_oof([result["oof"] for _, result in completed]),
        "fold_means": {
            name: _mean([r.get(name) for _, r in completed]) for name in scalar_names
        },
        "per_fold": [{"fold": i, **result} for i, result in completed],
        "total_minutes": round((time.monotonic() - overall_start) / 60.0, 2),
    }
    summary_path = experiment_dir / SUMMARY_NAME
    _write_json(summary_path, summary)

    logger.info("Folds completed: %s of %s", summary["folds_completed"], k)
    for target, metrics in summary["oof"]["micro"].items():
        if "rmse" in metrics:
            logger.info(
                f"OOF micro {target}: RMSE={metrics['rmse']:.6f}, MAE={metrics['mae']:.6f}, "
                f"R2={metrics['r2']:.6f}"
            )
        elif "overall_accuracy" in metrics:
            logger.info(
                f"OOF micro {target}: OA={metrics['overall_accuracy']:.6f}, "
                f"Kappa={metrics['cohen_kappa']:.6f}, mIoU={metrics['mean_iou']:.6f}, "
                f"mF1={metrics['mean_f1']:.6f}"
            )
        elif "map" in metrics:
            map_str = f"{metrics['map']:.6f}" if metrics["map"] is not None else "n/a"
            logger.info(
                f"OOF micro {target}: mAP={map_str}, P={metrics['precision']:.6f}, "
                f"R={metrics['recall']:.6f}, F1={metrics['f1']:.6f}"
            )
        else:
            logger.info(
                f"OOF micro {target}: P={metrics['precision']:.6f}, R={metrics['recall']:.6f}, "
                f"IoU={metrics['iou']:.6f}, F1={metrics['f1']:.6f}"
            )
    logger.info("Summary: %s", summary_path)
    return summary
