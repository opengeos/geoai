"""Shared NumPy-only confusion matrix summary helpers."""

from __future__ import annotations

from typing import Any

import numpy as np


def confusion_matrix_summary(
    cm: np.ndarray, ignore_index: int | None = None
) -> dict[str, Any]:
    """Compute OA, Cohen's Kappa, and per-class PA/UA/IoU/F1 from a confusion matrix."""
    cm_f = np.asarray(cm, dtype=np.float64)
    num_classes = cm_f.shape[0]
    total = float(cm_f.sum())
    tp = np.diag(cm_f)
    row_sum = cm_f.sum(axis=1)
    col_sum = cm_f.sum(axis=0)
    fp = col_sum - tp
    fn = row_sum - tp
    union = tp + fp + fn

    oa = float(tp.sum() / total) if total > 0 else 0.0
    if total > 0:
        pe = float(np.sum(row_sum * col_sum) / (total * total))
        denom = 1.0 - pe
        kappa = (
            (1.0 if oa == 1.0 else 0.0)
            if abs(denom) < 1e-12
            else float((oa - pe) / denom)
        )
    else:
        kappa = 0.0

    ious = []
    f1s = []
    prod_acc = []
    user_acc = []
    for i in range(num_classes):
        if ignore_index is not None and i == ignore_index:
            ious.append(None)
            f1s.append(None)
            prod_acc.append(None)
            user_acc.append(None)
            continue
        ious.append(float(tp[i] / union[i]) if union[i] > 0 else None)
        f1_denom = 2.0 * tp[i] + fp[i] + fn[i]
        f1s.append(float(2.0 * tp[i] / f1_denom) if f1_denom > 0 else None)
        prod_acc.append(float(tp[i] / row_sum[i]) if row_sum[i] > 0 else None)
        user_acc.append(float(tp[i] / col_sum[i]) if col_sum[i] > 0 else None)

    valid_ious = [v for v in ious if v is not None]
    valid_f1s = [v for v in f1s if v is not None]
    return {
        "overall_accuracy": oa,
        "cohen_kappa": kappa,
        "iou": ious,
        "f1": f1s,
        "producers_accuracy": prod_acc,
        "users_accuracy": user_acc,
        "support": row_sum.astype(np.int64),
        "mean_iou": float(np.mean(valid_ious)) if valid_ious else 0.0,
        "mean_f1": float(np.mean(valid_f1s)) if valid_f1s else 0.0,
    }
