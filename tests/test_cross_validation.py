"""Tests for reproducible folds, OOF metrics, and experiment persistence."""

import json

import numpy as np
import pytest

import geoai
from geoai.cross_validation import (
    _write_json,
    add_counts,
    compute_fold_indices,
    detection_counts_from_boxes,
    instance_counts_from_labels,
    metrics_from_counts,
    run_kfold,
    spatial_kfold_split,
    summarize_oof,
    update_confusion_matrix,
    update_counts,
    update_detection_counts,
    update_regression_counts,
    validate_paired_files,
)


def test_public_api():
    """Expose the same runner and fold splitter through lazy public imports."""
    assert geoai.run_kfold is run_kfold
    assert geoai.compute_fold_indices is compute_fold_indices
    assert geoai.spatial_kfold_split is spatial_kfold_split
    assert geoai.update_confusion_matrix is update_confusion_matrix
    assert geoai.update_regression_counts is update_regression_counts
    assert geoai.update_detection_counts is update_detection_counts
    assert geoai.detection_counts_from_boxes is detection_counts_from_boxes
    assert geoai.cross_validation.run_kfold is run_kfold


@pytest.mark.parametrize(
    "train,val",
    [
        ([], [1]),
        ([0], []),
        ([0, 0], [1]),
        ([0], [1, 1]),
        ([0], [0]),
        ([-1], [1]),
        ([0], [4]),
        ([True], [1]),
        ([0.5], [1]),
    ],
)
def test_invalid_explicit_split_indices(train, val):
    """Reject empty, duplicate, overlapping, noninteger, and out-of-range splits."""
    from geoai.cross_validation import _validate_split_indices

    with pytest.raises(ValueError):
        _validate_split_indices(4, train, val)


def test_explicit_split_allows_excluded_test_samples():
    """Keep omitted test samples out of both explicit training subsets."""
    from geoai.cross_validation import _validate_split_indices

    assert _validate_split_indices(5, [np.int64(3), 0], [2]) == ([3, 0], [2])


def test_fold_coverage_reproducibility_and_balance():
    """Assign every sample once with reproducible, balanced held-out folds."""
    folds = compute_fold_indices(11, 3, 42)
    assert folds == compute_fold_indices(11, 3, 42)
    assert folds != compute_fold_indices(11, 3, 43)
    assert sorted(i for fold in folds for i in fold["val"]) == list(range(11))
    assert sorted(len(fold["val"]) for fold in folds) == [3, 4, 4]
    for fold in folds:
        assert not set(fold["train"]) & set(fold["val"])
        assert sorted(fold["train"] + fold["val"]) == list(range(11))


@pytest.mark.parametrize("n,k", [(1, 2), (4, 1), (3, 4), (3.5, 2), (4, True)])
def test_invalid_folds(n, k):
    """Reject invalid sample counts and fold numbers before splitting."""
    with pytest.raises(ValueError):
        compute_fold_indices(n, k, 42)


def test_grouped_folds():
    """Keep scene groups intact and reject insufficient or misaligned groups."""
    groups = ["site_a", "site_a", "site_b", "site_c", "site_c", "site_d"]
    folds = compute_fold_indices(6, 3, 42, groups=groups)
    assert folds == compute_fold_indices(6, 3, 42, groups=groups)
    assert sorted(i for fold in folds for i in fold["val"]) == list(range(6))
    for fold in folds:
        assert not {groups[i] for i in fold["train"]} & {groups[i] for i in fold["val"]}
    with pytest.raises(ValueError, match="distinct groups"):
        compute_fold_indices(6, 5, 42, groups=groups)
    with pytest.raises(ValueError, match="one string"):
        compute_fold_indices(6, 3, 42, groups=["a"])


def test_paired_files():
    """Reject missing, misordered, or ambiguous image/mask sample keys."""
    validate_paired_files(
        {
            "images": ["image_1.tif", "image_a.tif"],
            "masks": ["mask_1.tif", "mask_a.tif"],
        }
    )
    with pytest.raises(RuntimeError, match="missing indices"):
        validate_paired_files(
            {
                "images": ["image_1.tif", "image_a.tif"],
                "masks": ["mask_2.tif", "mask_b.tif"],
            }
        )
    with pytest.raises(RuntimeError, match="order mismatch"):
        validate_paired_files(
            {
                "images": ["image_1.tif", "image_2.tif"],
                "masks": ["mask_2.tif", "mask_1.tif"],
            }
        )
    with pytest.raises(RuntimeError, match="Duplicate"):
        validate_paired_files({"images": ["tile_a_1.tif", "tile_b_1.tif"]})
    with pytest.raises(RuntimeError, match="count mismatch"):
        validate_paired_files({"images": ["image_1.tif"], "masks": []})
    with pytest.raises(ValueError):
        validate_paired_files({})
    with pytest.raises(ValueError, match="reference"):
        validate_paired_files({"images": []}, reference="masks")


def test_pixel_counts_ignore_invalid_and_accumulate():
    """Accumulate confusion counts while excluding invalid target pixels."""
    counts = update_counts({}, [0.5, 0.8, 0.2, 0.1, np.nan], [1, 0, 1, 0, np.nan])
    assert counts == {"tp": 1, "fp": 1, "fn": 1, "tn": 1}
    update_counts(counts, [0.8, 0.8], [1, 0], valid=[1, 0])
    assert counts == {"tp": 2, "fp": 1, "fn": 1, "tn": 1}
    with pytest.raises(ValueError, match="finite"):
        update_counts({}, [np.nan], [1])


@pytest.mark.parametrize("threshold", [0, 1, -0.1, np.nan, np.inf])
def test_invalid_pixel_threshold(threshold):
    """Reject thresholds outside the finite open probability interval."""
    with pytest.raises(ValueError):
        update_counts({}, [0.5], [1], threshold=threshold)


def test_pixel_shapes():
    """Require aligned prediction, target, and validity-mask shapes."""
    with pytest.raises(ValueError, match="shapes"):
        update_counts({}, [[0.5]], [1])
    with pytest.raises(ValueError, match="shapes"):
        update_counts({}, [0.5], [1], valid=[[1]])


def test_nonfinite_valid_pixels_are_excluded():
    """Exclude nonfinite validity-mask pixels from confusion counts."""
    counts = update_counts({}, [np.nan, 0.8], [1, 1], valid=[np.inf, 1])
    assert counts == {"tp": 1, "fp": 0, "fn": 0, "tn": 0}


def test_instance_metrics_pool_matched_iou_by_object_count():
    """Pool matched-object IoU by object count rather than fold averages."""
    summary = summarize_oof(
        [
            {"crowns": {"tp": 1, "fp": 0, "fn": 0, "matched_iou_sum": 1.0}},
            {"crowns": {"tp": 3, "fp": 0, "fn": 0, "matched_iou_sum": 1.5}},
        ]
    )
    assert summary["micro"]["crowns"]["mean_matched_iou"] == 0.625
    assert summary["macro"]["crowns"]["mean_matched_iou"] == 0.75


def test_resume_rejects_tampered_assignment(tmp_path):
    """Reject changed persisted fold assignments before restoring results."""
    run_kfold(6, 3, 42, tmp_path, perfect_fold)
    path = tmp_path / "kfold_manifest.json"
    manifest = json.loads(path.read_text())
    manifest["fold_assignment"]["fold_0"]["val_indices"] = [0]
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="assignments differ"):
        run_kfold(6, 3, 42, tmp_path, perfect_fold, only_fold=1, overwrite=True)


def test_instance_sparse_ids_empty_and_no_overlap():
    """Handle sparse object IDs, empty masks, and disjoint instances."""
    assert instance_counts_from_labels([7, 7, 0, 9000], [42, 42, 0, 1000000]) == {
        "tp": 2,
        "fp": 0,
        "fn": 0,
        "matched_iou_sum": 2.0,
    }
    assert instance_counts_from_labels([0, 0], [100, 100])["fp"] == 1
    assert (
        instance_counts_from_labels(np.array([], dtype=int), np.array([], dtype=int))[
            "tp"
        ]
        == 0
    )
    result = instance_counts_from_labels([1, 0], [0, 2])
    assert result == {"tp": 0, "fp": 1, "fn": 1, "matched_iou_sum": 0.0}


def test_instance_merge_matches_once():
    """Match a merged prediction to at most one ground-truth instance."""
    result = instance_counts_from_labels([1, 1, 2, 2], [5, 5, 5, 5])
    assert result == {"tp": 1, "fp": 0, "fn": 1, "matched_iou_sum": 0.5}
    assert instance_counts_from_labels([1, 1], [2, 2], 1)["tp"] == 1


@pytest.mark.parametrize(
    "gt,pred,threshold",
    [
        ([1], [1], 0.4),
        ([1], [1], np.nan),
        ([1], [1], 1.1),
        ([-1], [1], 0.5),
        ([1.2], [1], 0.5),
        ([[1]], [1], 0.5),
    ],
)
def test_invalid_instance_inputs(gt, pred, threshold):
    """Reject unsupported IoU thresholds and malformed instance labels."""
    with pytest.raises(ValueError):
        instance_counts_from_labels(gt, pred, threshold)


def test_metrics_pool_counts_before_scoring():
    """Distinguish pooled micro scores from equally weighted fold macro scores."""
    summary = summarize_oof(
        [
            {"mask": {"tp": 1, "fp": 0, "fn": 0}},
            {"mask": {"tp": 0, "fp": 9, "fn": 9}},
        ]
    )
    assert summary["micro"]["mask"]["f1"] == pytest.approx(0.1)
    assert summary["macro"]["mask"]["f1"] == pytest.approx(0.5)
    total = add_counts({}, {"tp": 2, "matched_iou_sum": 1.5})
    assert metrics_from_counts(total)["mean_matched_iou"] == 0.75
    assert metrics_from_counts({})["f1"] == 0


def perfect_fold(fold, train, val, directory):
    """Return perfect held-out predictions while checking callback split isolation."""
    assert directory.is_dir()
    assert not set(train) & set(val)
    return {"oof": {"mask": {"tp": len(val), "fp": 0, "fn": 0}}, "loss": fold + 1}


def test_run_writes_manifest_metrics_and_summary(tmp_path):
    """Persist auditable assignments, per-fold metrics, and the pooled summary."""
    names = [f"tile_{i}" for i in range(7)]
    summary = run_kfold(7, 3, 42, tmp_path, perfect_fold, sample_names=names)
    assert summary["complete"]
    assert summary["folds_completed"] == [0, 1, 2]
    assert summary["oof"]["micro"]["mask"]["tp"] == 7
    assert summary["fold_means"]["loss"] == 2
    assert json.loads((tmp_path / "kfold_summary.json").read_text()) == summary
    manifest = json.loads((tmp_path / "kfold_manifest.json").read_text())
    for entry in manifest["fold_assignment"].values():
        assert entry["val_samples"] == [names[i] for i in entry["val_indices"]]
    assert (
        json.loads((tmp_path / "fold_0/oof_metrics.json").read_text())["mask"]["f1"]
        == 1
    )
    with pytest.raises(FileExistsError):
        run_kfold(7, 3, 42, tmp_path, perfect_fold)


def test_only_fold_preserves_compatible_results(tmp_path):
    """Complete a CV experiment through sequential single-fold reruns."""
    first = run_kfold(6, 3, 42, tmp_path, perfect_fold, only_fold=0)
    assert not first["complete"]
    second = run_kfold(6, 3, 42, tmp_path, perfect_fold, only_fold=1, overwrite=True)
    assert second["folds_completed"] == [0, 1]
    last = run_kfold(6, 3, 42, tmp_path, perfect_fold, only_fold=2, overwrite=True)
    assert last["complete"]
    assert last["oof"]["micro"]["mask"]["tp"] == 6


def test_numpy_callback_scalars_are_pooled_persisted_and_restored(tmp_path):
    """Normalize NumPy counts and metrics before validation and fold averaging."""

    def callback(fold, train, val, directory):
        """Return NumPy scalar metrics as a typical model-training callback does."""
        return {
            "oof": {
                "mask": {"tp": np.int64(len(val)), "fp": np.int32(1), "fn": np.int64(0)}
            },
            "loss": np.float32(fold + 0.25),
            "epoch": np.int64(fold + 1),
            "nested": {"scores": [np.float32(0.5), np.bool_(True)]},
        }

    run_kfold(6, 3, 42, tmp_path, callback, only_fold=0)
    run_kfold(6, 3, 42, tmp_path, callback, only_fold=1, overwrite=True)
    summary = run_kfold(6, 3, 42, tmp_path, callback, only_fold=2, overwrite=True)
    assert summary["complete"]
    assert summary["oof"]["micro"]["mask"]["tp"] == 6
    assert summary["oof"]["micro"]["mask"]["fp"] == 3
    assert summary["fold_means"]["loss"] == 1.25
    assert summary["fold_means"]["epoch"] == 2
    assert json.loads((tmp_path / "kfold_summary.json").read_text()) == summary
    for result in summary["per_fold"]:
        assert type(result["oof"]["mask"]["tp"]) is int
        assert type(result["loss"]) is float
        assert result["nested"] == {"scores": [0.5, True]}


@pytest.mark.parametrize(
    "value",
    [
        np.bool_(True),
        np.float32(-1),
        np.float32(0.5),
        np.float64(np.nan),
        np.float32(np.inf),
    ],
)
def test_numpy_oof_counts_still_require_finite_nonnegative_integers(tmp_path, value):
    """Scalar normalization must preserve strict confusion-count validation."""
    with pytest.raises(ValueError):
        run_kfold(
            4,
            2,
            42,
            tmp_path,
            lambda *args: {"oof": {"mask": {"tp": value, "fp": 0, "fn": 0}}},
        )


@pytest.mark.parametrize("value", [object(), np.array([1, 2])])
def test_non_json_callback_values_are_not_silently_stringified(tmp_path, value):
    """Unsupported callback values fail without writing a completed fold result."""
    with pytest.raises(TypeError, match="not JSON serializable"):
        run_kfold(
            4,
            2,
            42,
            tmp_path,
            lambda *args: {
                "oof": {"mask": {"tp": 1, "fp": 0, "fn": 0}},
                "extra": value,
            },
        )
    manifest = json.loads((tmp_path / "kfold_manifest.json").read_text())
    assert "result" not in manifest["fold_assignment"]["fold_0"]


@pytest.mark.parametrize(
    "changed",
    [
        {"seed": 43},
        {"sample_names": ["c", "b", "a", "d"]},
        {"metadata": {"threshold": 0.6}},
        {"groups": ["x", "x", "y", "y"]},
    ],
)
def test_resume_rejects_changed_experiment_without_writes(tmp_path, changed):
    """Preserve existing artifacts when a rerun changes experiment identity."""
    settings = dict(
        n_samples=4,
        k=2,
        seed=42,
        experiment_dir=tmp_path,
        train_fold=perfect_fold,
        sample_names=["a", "b", "c", "d"],
        metadata={"threshold": 0.5},
    )
    run_kfold(**settings)
    original = (tmp_path / "kfold_manifest.json").read_bytes()
    with pytest.raises(ValueError, match="Cannot reuse"):
        run_kfold(**{**settings, **changed}, only_fold=0, overwrite=True)
    assert (tmp_path / "kfold_manifest.json").read_bytes() == original
    assert (tmp_path / "kfold_summary.json").exists()


def test_failure_keeps_completed_results_and_removes_stale_summary(tmp_path):
    """Keep completed folds after interruption without a stale success summary."""
    run_kfold(6, 3, 42, tmp_path, perfect_fold)

    def failing(fold, train, val, directory):
        """Simulate an interrupted training run after the first completed fold."""
        if fold == 1:
            raise RuntimeError("training failed")
        return perfect_fold(fold, train, val, directory)

    with pytest.raises(RuntimeError, match="training failed"):
        run_kfold(6, 3, 42, tmp_path, failing, overwrite=True)
    manifest = json.loads((tmp_path / "kfold_manifest.json").read_text())
    assert "result" in manifest["fold_assignment"]["fold_0"]
    assert "result" not in manifest["fold_assignment"]["fold_1"]
    assert not (tmp_path / "kfold_summary.json").exists()


@pytest.mark.parametrize(
    "result",
    [
        None,
        {},
        {"oof": {}},
        {"oof": {1: {"tp": 1, "fp": 0, "fn": 0}}},
        {"oof": {"mask": {"tp": -1, "fp": 0, "fn": 0}}},
        {"oof": {"mask": {"tp": 1.5, "fp": 0, "fn": 0}}},
        {"oof": {"mask": {"tp": 1, "fp": 0, "fn": 0, "iou": 1}}},
    ],
)
def test_invalid_callback_results(tmp_path, result):
    """Reject missing OOF results, ratios, and malformed confusion counts."""
    with pytest.raises(ValueError):
        run_kfold(4, 2, 42, tmp_path, lambda *args: result)


def test_inconsistent_targets_rejected(tmp_path):
    """Require every fold to report the same OOF target schema."""

    def callback(fold, *args):
        """Return a different OOF target for each fold to exercise schema checks."""
        return {"oof": {str(fold): {"tp": 1, "fp": 0, "fn": 0}}}

    with pytest.raises(ValueError, match="same OOF targets"):
        run_kfold(4, 2, 42, tmp_path, callback)


def test_atomic_json_preserves_original_on_serialization_failure(tmp_path):
    """Preserve the previous JSON file when replacement serialization fails."""
    path = tmp_path / "manifest.json"
    _write_json(path, {"original": True})
    with pytest.raises(ValueError):
        _write_json(path, {"invalid": float("nan")})
    assert json.loads(path.read_text()) == {"original": True}
    assert list(tmp_path.iterdir()) == [path]


@pytest.mark.parametrize(
    "kwargs",
    [
        {"k": 1},
        {"only_fold": 2},
        {"only_fold": 0.5},
        {"sample_names": ["a"]},
        {"sample_names": ["a"] * 4},
        {"metadata": {"bad": float("nan")}},
    ],
)
def test_invalid_run_arguments_do_not_create_outputs(tmp_path, kwargs):
    """Validate experiment arguments before creating any output artifacts."""
    output = tmp_path / "new"
    settings = dict(
        n_samples=4, k=2, seed=42, experiment_dir=output, train_fold=perfect_fold
    )
    with pytest.raises(ValueError):
        run_kfold(**{**settings, **kwargs})
    assert not output.exists()


def test_multiclass_confusion_matrix_kfold_pooling(tmp_path):
    """Pool multi-class confusion matrices across folds without NaN JSON errors."""
    gt_samples = [
        np.array([[0, 0], [1, 1]], dtype=np.int64),
        np.array([[0, 1], [1, 2]], dtype=np.int64),
        np.array([[2, 2], [0, 0]], dtype=np.int64),
        np.array([[0, 0], [2, 2]], dtype=np.int64),
    ]
    pred_samples = [
        np.array([[0, 0], [1, 0]], dtype=np.int64),
        np.array([[0, 1], [1, 2]], dtype=np.int64),
        np.array([[2, 1], [0, 0]], dtype=np.int64),
        np.array([[0, 0], [2, 2]], dtype=np.int64),
    ]

    def train_fold(fold_idx, train_idx, val_idx, fold_dir):
        cm_counts = {}
        for i in val_idx:
            update_confusion_matrix(
                cm_counts, pred_samples[i], gt_samples[i], num_classes=3
            )
        return {"oof": {"landcover": cm_counts}}

    summary = run_kfold(4, 2, 42, tmp_path, train_fold)
    assert summary["complete"]
    micro = summary["oof"]["micro"]["landcover"]
    # 14 out of 16 pixels match (one class-1 missed in sample 0, one class-2->1 in sample 2)
    assert micro["overall_accuracy"] == pytest.approx(14.0 / 16.0)
    assert micro["cohen_kappa"] > 0.7
    assert len(micro["iou"]) == 3
    assert "mean_iou" in summary["oof"]["macro"]["landcover"]


def test_regression_kfold_exact_welford_pooling(tmp_path):
    """Pool regression RMSE, MAE, and R2 exactly across unequal folds."""
    rng = np.random.default_rng(7)
    targets = [rng.normal(loc=10.0 + i * 2.0, scale=1.5, size=(4, 4)) for i in range(5)]
    preds = [t + rng.normal(loc=0.0, scale=0.3, size=(4, 4)) for t in targets]

    def train_fold(fold_idx, train_idx, val_idx, fold_dir):
        reg_counts = {}
        for i in val_idx:
            update_regression_counts(reg_counts, preds[i], targets[i])
        return {"oof": {"height": reg_counts}}

    summary = run_kfold(5, 2, 42, tmp_path, train_fold)
    micro = summary["oof"]["micro"]["height"]

    all_t = np.concatenate([t.ravel() for t in targets])
    all_p = np.concatenate([p.ravel() for p in preds])
    expected_rmse = float(np.sqrt(np.mean((all_p - all_t) ** 2)))
    expected_mae = float(np.mean(np.abs(all_p - all_t)))
    expected_r2 = float(
        1.0 - np.sum((all_p - all_t) ** 2) / np.sum((all_t - np.mean(all_t)) ** 2)
    )

    assert micro["rmse"] == pytest.approx(expected_rmse, rel=1e-6)
    assert micro["mae"] == pytest.approx(expected_mae, rel=1e-6)
    assert micro["r2"] == pytest.approx(expected_r2, rel=1e-6)

    # Test empty-accumulator identity with extreme values (1e155)
    extreme_counts = update_regression_counts({}, np.array([1e155]), np.array([1e155]))
    pooled_extreme = add_counts({}, extreme_counts)
    assert pooled_extreme["m2_y"] == 0.0
    assert pooled_extreme["mean_y"] == 1e155


def test_detection_map_kfold_pooling(tmp_path):
    """Pool object-detection precision/recall/AP/mAP across folds."""
    samples = [
        # (gt_boxes, gt_labels, pred_boxes, pred_labels, pred_scores)
        ([[0, 0, 10, 10]], [1], [[0, 0, 10, 10]], [1], [0.95]),
        (
            [[0, 0, 10, 10], [20, 20, 30, 30]],
            [1, 2],
            [[0, 0, 10, 10], [50, 50, 60, 60]],
            [1, 2],
            [0.9, 0.4],
        ),
        ([[0, 0, 10, 10]], [2], [[0, 0, 10, 10]], [2], [0.85]),
        ([[0, 0, 10, 10]], [1], [[0, 0, 9, 10]], [1], [0.8]),
    ]

    def train_fold(fold_idx, train_idx, val_idx, fold_dir):
        det_counts = {}
        for i in val_idx:
            update_detection_counts(det_counts, *samples[i], iou_threshold=0.5)
        return {"oof": {"objects": det_counts}}

    summary = run_kfold(4, 2, 42, tmp_path, train_fold)
    micro = summary["oof"]["micro"]["objects"]
    assert micro["ap_per_class"]["1"] == pytest.approx(1.0)
    assert micro["ap_per_class"]["2"] == pytest.approx(0.5)
    assert micro["map"] == pytest.approx(0.75)
    assert micro["tp"] == 4
    assert micro["fp"] == 1
    assert micro["fn"] == 1


@pytest.mark.parametrize(
    "args,match",
    [
        (
            ([[0, 0, 10, 10]], [1], [[0, 0, np.nan, 10]], [1], [0.9]),
            "pred_boxes",
        ),
        (
            ([[0, 0, 10, 10]], [1], [[5, 10, 6, 0]], [1], [0.9]),
            "pred_boxes",
        ),
        (
            ([[10, 0, 0, 10]], [1], [[0, 0, 10, 10]], [1], [0.9]),
            "gt_boxes",
        ),
        (
            ([[0, 0, 10, 10]], [1.5], [[0, 0, 10, 10]], [1], [0.9]),
            "gt_labels",
        ),
        (
            ([[0, 0, 10, 10]], [1], [[0, 0, 10, 10]], [-1], [0.9]),
            "pred_labels",
        ),
        (
            ([[0, 0, 10, 10]], [np.nan], [[0, 0, 10, 10]], [1], [0.9]),
            "gt_labels",
        ),
        (
            ([[0, 0, 10, 10]], [1], [[0, 0, 10, 10]], [True], [0.9]),
            "pred_labels",
        ),
        (
            (
                [[0, 0, 10, 10], [20, 20, 30, 30]],
                [True, 1],
                [[0, 0, 10, 10]],
                [1],
                [0.9],
            ),
            "gt_labels",
        ),
        (
            (
                [[0, 0, 10, 10]],
                [1],
                [[0, 0, 10, 10]],
                np.array([True], dtype=object),
                [0.9],
            ),
            "pred_labels",
        ),
        (
            (
                [[0, 0, 10, 10]],
                np.array([2**63], dtype=np.uint64),
                [[0, 0, 10, 10]],
                [1],
                [0.9],
            ),
            "gt_labels",
        ),
        (
            ([[0, 0, 10, 10]], "1.0", [[0, 0, 10, 10]], [1], [0.9]),
            None,
        ),
        (
            (
                [[0, 0, 10, 10]],
                [1],
                [[0, 0, 10, 10]],
                np.array(["1.0"]),
                [0.9],
            ),
            None,
        ),
    ],
)
def test_detection_counts_reject_malformed_boxes_and_labels(args, match):
    """Reject invalid boxes and labels instead of silently corrupting AP counts."""
    with pytest.raises(ValueError, match=match):
        detection_counts_from_boxes(*args)


def test_detection_counts_accept_float16_labels_under_strict_errstate():
    """Validate float16 labels without overflowing the int64 range check."""
    labels = np.array([1], dtype=np.float16)
    with np.errstate(over="raise"):
        counts = detection_counts_from_boxes(
            [[0, 0, 10, 10]], labels, [[0, 0, 10, 10]], labels, [0.9]
        )
    assert counts["detections"]["1"]["tp_flags"] == [1]


def test_detection_counts_accept_empty_labels_of_any_dtype():
    """An image without predictions is valid whatever the empty array's dtype."""
    counts = detection_counts_from_boxes(
        [[0, 0, 10, 10]],
        [1],
        np.empty((0, 4)),
        np.array([], dtype=bool),
        np.array([]),
    )
    assert counts["detections"]["1"]["n_gt"] == 1
    assert counts["detections"]["1"]["tp_flags"] == []


def test_detection_counts_zero_area_prediction_is_false_positive():
    """Count a degenerate (zero-area) prediction as unmatched instead of raising."""
    counts = detection_counts_from_boxes(
        [[0, 0, 10, 10]], [1], [[5, 0, 5, 10]], [1], [0.9]
    )
    assert counts["detections"]["1"]["tp_flags"] == [0]
    assert counts["detections"]["1"]["n_gt"] == 1


def test_detection_counts_preserve_large_object_integer_labels():
    """Keep exact object-array class IDs above float64's integer precision limit."""
    label = 2**53 + 1
    args = ([[0, 0, 10, 10]], [[0, 0, 10, 10]], [0.9])
    from_object = detection_counts_from_boxes(
        args[0], np.array([label], dtype=object), args[1], [label], args[2]
    )
    from_integer = detection_counts_from_boxes(
        args[0], [label], args[1], [label], args[2]
    )

    assert from_object == from_integer
    assert set(from_object["detections"]) == {str(label)}


@pytest.mark.parametrize("score", [np.nan, np.inf, -np.inf])
def test_detection_counts_reject_nonfinite_pred_scores(score):
    """Reject non-finite confidence scores before detection aggregation."""
    with pytest.raises(ValueError, match="pred_scores must be finite"):
        detection_counts_from_boxes(
            [[0, 0, 10, 10]], [1], [[0, 0, 10, 10]], [1], [score]
        )


@pytest.mark.parametrize(
    "bad_oof",
    [
        {"cm": {"confusion_matrix": [[1, 0]], "num_classes": 2}},
        {"cm": {"confusion_matrix": [[1, -1], [0, 1]], "num_classes": 2}},
        {
            "reg": {
                "count": 4,
                "sum_sq_err": -1.0,
                "sum_abs_err": 1.0,
                "mean_y": 0.0,
                "m2_y": 1.0,
            }
        },
        {
            "det": {
                "detections": {"1": {"n_gt": 1, "scores": [0.9], "tp_flags": [2]}},
                "iou_threshold": 0.5,
            }
        },
        {"det": {"detections": {"1": {"n_gt": 1, "scores": [0.9], "tp_flags": [1]}}}},
        {
            "det": {
                "detections": {
                    "1": {"n_gt": 1, "scores": [0.9, 0.8], "tp_flags": [1, 1]}
                },
                "iou_threshold": 0.5,
            }
        },
        {
            "det": {
                "detections": {
                    "1": {
                        "n_gt": 1,
                        "scores": [0.9],
                        "tp_flags": [1],
                        "matched_iou_sum": 2.0,
                    }
                },
                "iou_threshold": 0.5,
            }
        },
    ],
)
def test_validate_oof_rejects_malformed_extended_schemas(tmp_path, bad_oof):
    """Reject malformed confusion matrix, regression, and detection OOF dicts."""
    with pytest.raises(ValueError):
        run_kfold(4, 2, 42, tmp_path, lambda *args: {"oof": bad_oof})


def test_run_kfold_rejects_mismatched_num_classes_or_threshold_before_saving(tmp_path):
    """Reject incompatible num_classes or iou_threshold across folds before persisting."""

    def bad_cm_fold(fold_idx, tr, va, d):
        nc = 2 if fold_idx == 0 else 3
        cm = [[1, 0], [0, 1]] if nc == 2 else [[1, 0, 0], [0, 1, 0], [0, 0, 1]]
        return {"oof": {"cm": {"confusion_matrix": cm, "num_classes": nc}}}

    with pytest.raises(ValueError, match="num_classes"):
        run_kfold(4, 2, 42, tmp_path / "cm_mismatch", bad_cm_fold)
    assert not (tmp_path / "cm_mismatch" / "fold_1" / "oof_metrics.json").exists()

    def bad_det_fold(fold_idx, tr, va, d):
        thr = 0.5 if fold_idx == 0 else 0.75
        return {
            "oof": {
                "det": detection_counts_from_boxes(
                    [[0, 0, 1, 1]], [1], [[0, 0, 1, 1]], [1], [0.9], iou_threshold=thr
                )
            }
        }

    with pytest.raises(ValueError, match="iou_threshold"):
        run_kfold(4, 2, 42, tmp_path / "det_mismatch", bad_det_fold)
    assert not (tmp_path / "det_mismatch" / "fold_1" / "oof_metrics.json").exists()


def test_spatial_kfold_split_block_band_buffer_and_run_kfold(tmp_path):
    """Group neighboring tiles into spatial folds, enforce buffer halo, and run K-fold CV."""
    # 4x2 grid of 100m tiles: blocks group adjacent tiles cleanly
    tiles = []
    for row in range(2):
        for col in range(4):
            x0, y0 = col * 100.0, row * 100.0
            tiles.append(
                {
                    "path": f"tile_{row}_{col}.tif",
                    "bounds": (x0, y0, x0 + 100.0, y0 + 100.0),
                    "crs": "EPSG:32610",
                }
            )

    split_block = spatial_kfold_split(
        tiles, k=2, seed=42, method="block", block_size=(200.0, 100.0)
    )
    assert len(split_block["groups"]) == 8
    assert split_block["metadata"]["n_groups"] == 4
    for fold in split_block["folds"]:
        val_groups = {split_block["groups"][i] for i in fold["val"]}
        train_groups = {split_block["groups"][i] for i in fold["train"]}
        assert not (val_groups & train_groups)

    split_quad = spatial_kfold_split(tiles, k=4, seed=42, method="band")
    assert split_quad["metadata"]["n_groups"] == 4
    # Each column pair (row 0 & row 1 at same x) should stay in the same spatial band
    assert split_quad["groups"][0] == split_quad["groups"][4]

    # Buffer distance > 0 must exclude adjacent training tiles bordering validation tiles
    split_buf = spatial_kfold_split(
        tiles, k=2, seed=42, method="band", buffer_distance=10.0
    )
    for fold in split_buf["folds"]:
        assert len(fold["excluded"]) > 0
        assert not (set(fold["excluded"]) & set(fold["train"]))
        assert not (set(fold["excluded"]) & set(fold["val"]))

    def _checked_buf_fold(f, tr, va, d):
        assert tr == split_buf["folds"][f]["train"]
        assert va == split_buf["folds"][f]["val"]
        return {"oof": {"mask": {"tp": len(va), "fp": 0, "fn": 0}}}

    summary = run_kfold(
        len(tiles),
        2,
        42,
        tmp_path,
        _checked_buf_fold,
        groups=split_buf["groups"],
        folds=split_buf["folds"],
    )
    assert summary["complete"]
    assert summary["oof"]["micro"]["mask"]["tp"] == len(tiles)
    manifest = json.loads((tmp_path / "kfold_manifest.json").read_text())
    for i, fold in enumerate(split_buf["folds"]):
        entry = manifest["fold_assignment"][f"fold_{i}"]
        assert entry["excluded_indices"] == fold["excluded"]

    # Reject explicit folds that leak groups or pass k=0 with empty folds=[]
    with pytest.raises(ValueError):
        run_kfold(
            2,
            0,
            42,
            tmp_path / "k0",
            lambda *a: {"oof": {"m": {"tp": 1, "fp": 0, "fn": 0}}},
            folds=[],
        )
    with pytest.raises(ValueError, match="leaks groups"):
        run_kfold(
            4,
            2,
            42,
            tmp_path / "leak",
            lambda *a: {"oof": {"m": {"tp": 1, "fp": 0, "fn": 0}}},
            groups=["A", "A", "B", "B"],
            folds=[{"train": [1, 3], "val": [0, 2]}, {"train": [0, 2], "val": [1, 3]}],
        )

    # Identical footprints under method="band" must not split copies across bands
    dup_tiles = [
        {"path": f"dup_{i}.tif", "bounds": (0.0, 0.0, 10.0, 10.0), "crs": "EPSG:32610"}
        for i in range(4)
    ]
    with pytest.raises(ValueError, match="distinct tile footprints"):
        spatial_kfold_split(dup_tiles, k=2, method="band")


def test_spatial_kfold_split_reads_geotiffs_and_stratifies(tmp_path):
    """Read footprints directly from GeoTIFFs and support mask stratification."""
    import rasterio
    from rasterio.transform import from_origin

    img_paths = []
    mask_paths = []
    for i in range(6):
        x0 = float(i * 100)
        img_p = tmp_path / f"img_{i}.tif"
        msk_p = tmp_path / f"msk_{i}.tif"
        profile = {
            "driver": "GTiff",
            "height": 8,
            "width": 8,
            "count": 1,
            "dtype": "uint8",
            "crs": "EPSG:32610",
            "transform": from_origin(x0, 100.0, 12.5, 12.5),
        }
        with rasterio.open(img_p, "w", **profile) as dst:
            dst.write(np.ones((1, 8, 8), dtype=np.uint8))
        cls_val = 1 if i < 3 else 2
        with rasterio.open(msk_p, "w", **profile) as dst:
            dst.write(np.full((1, 8, 8), cls_val, dtype=np.uint8))
        img_paths.append(str(img_p))
        mask_paths.append(str(msk_p))

    split = spatial_kfold_split(
        img_paths,
        k=3,
        seed=42,
        method="block",
        block_size=100.0,
        stratify_masks=mask_paths,
    )
    assert split["metadata"]["stratified"] is True
    assert len(split["folds"]) == 3
    # Every fold should contain one tile from class 1 (idx < 3) and one from class 2 (idx >= 3)
    for fold in split["folds"]:
        val_classes = {1 if idx < 3 else 2 for idx in fold["val"]}
        assert val_classes == {1, 2}


def test_regression_overflow_safe_pooling_and_mixed_crs_polygon_buffer():
    """Avoid overflow at 1e153 and preserve non-rectangular polygons on mixed-CRS reprojection."""
    from shapely.geometry import Polygon, box

    c1 = update_regression_counts({}, np.array([-7e153]), np.array([-7e153]))
    c2 = update_regression_counts({}, np.array([7e153]), np.array([7e153]))
    pooled = add_counts(add_counts({}, c1), c2)
    assert np.isfinite(pooled["m2_y"])
    assert pooled["m2_y"] == pytest.approx(9.8e307, rel=1e-6)

    c_huge = update_regression_counts(
        {}, np.array([1e308, 1e308]), np.array([1e308, 1e308])
    )
    assert np.isfinite(c_huge["mean_y"]) and c_huge["m2_y"] == 0.0

    # Auto grid refinement picks intermediate n_axis=3 rather than jumping from 2 to 4
    tiles_3 = [
        {
            "path": f"t_{i}.tif",
            "bounds": (i * 10.0, 0.0, (i + 1) * 10.0, 10.0),
            "crs": "EPSG:32610",
        }
        for i in range(6)
    ]
    sp_3 = spatial_kfold_split(tiles_3, k=3, method="block")
    assert sp_3["metadata"]["n_groups"] == 3

    # Non-rectangular triangle far from box in geometry space, closer in bbox space
    tiles = [
        {
            "path": "tri.tif",
            "geometry": Polygon([(0, 0), (100, 0), (0, 100)]),
            "crs": "EPSG:3857",
        },
        {"path": "sq.tif", "geometry": box(105, 105, 110, 110), "crs": "EPSG:3857"},
    ]
    sp = spatial_kfold_split(
        tiles, k=2, method="band", buffer_distance=10.0, crs="EPSG:3395"
    )
    assert all(len(f["excluded"]) == 0 for f in sp["folds"])

    # Empty batch must preserve existing legacy accumulator mean/m2 without inserting mean_origin=0
    legacy_reg = {
        "count": 1,
        "sum_sq_err": 0.0,
        "sum_abs_err": 0.0,
        "mean_y": 10.0,
        "m2_y": 0.0,
    }
    update_regression_counts(
        legacy_reg, np.array([1.0]), np.array([1.0]), valid=np.array([0])
    )
    assert "mean_origin" not in legacy_reg
    assert "mean_offset" not in legacy_reg
    update_regression_counts(legacy_reg, np.array([10.0]), np.array([10.0]))
    assert legacy_reg["count"] == 2
    assert legacy_reg["mean_y"] == pytest.approx(10.0)
    assert legacy_reg["m2_y"] == pytest.approx(0.0)

    # Reject stratify_masks when method != "block" and accept Shapely geometry in bounds
    with pytest.raises(ValueError, match="method='block'"):
        spatial_kfold_split(
            ["a.tif", "b.tif"],
            k=2,
            method="band",
            bounds=[box(0, 0, 10, 10), box(20, 0, 30, 10)],
            stratify_masks=["m1.tif", "m2.tif"],
        )

    sp_geom_bounds = spatial_kfold_split(
        ["a.tif", "b.tif"],
        k=2,
        method="band",
        bounds={"a.tif": box(0, 0, 10, 10), "b.tif": box(20, 0, 30, 10)},
    )
    assert len(sp_geom_bounds["folds"]) == 2


def test_centered_residuals_and_sequential_large_offset_merges():
    """Preserve offset precision across large-origin batches and sequential singleton merges."""
    # [1e16, 1e16 + 2] has mean=1e16+1, m2=2; [1e16, 1e16] preds => sse=4, m2=2, r2=-1
    c_single = update_regression_counts(
        {}, np.array([1e16, 1e16]), np.array([1e16, 1e16 + 2])
    )
    m_single = metrics_from_counts(c_single)
    assert m_single["m2_y"] == pytest.approx(2.0)
    assert m_single["r2"] == pytest.approx(-1.0)

    # Sequential singleton merges: 1e16, 1e16+2, 1e16+4 => exact m2_y = 8.0
    s1 = update_regression_counts({}, np.array([1e16]), np.array([1e16]))
    s2 = update_regression_counts({}, np.array([1e16 + 2]), np.array([1e16 + 2]))
    s3 = update_regression_counts({}, np.array([1e16 + 4]), np.array([1e16 + 4]))
    pooled = add_counts(add_counts(add_counts({}, s1), s2), s3)
    assert pooled["m2_y"] == pytest.approx(8.0)


def test_run_kfold_regression_with_empty_and_legacy_folds(tmp_path):
    """Allow regression folds with zero valid pixels (or legacy dicts without optional keys)."""

    def train_fold(fold_idx, tr, va, d):
        if fold_idx == 0:
            return {
                "oof": {
                    "reg": {
                        "count": 0,
                        "sum_sq_err": 0.0,
                        "sum_abs_err": 0.0,
                        "mean_y": 0.0,
                        "m2_y": 0.0,
                    }
                }
            }
        return {"oof": {"reg": update_regression_counts({}, [1.0, 2.0], [1.0, 3.0])}}

    res = run_kfold(4, 2, 42, tmp_path / "reg_empty", train_fold)
    assert res["complete"]
    assert res["oof"]["micro"]["reg"]["count"] == 2


def test_detection_self_add_mixed_schema_missing_iou_and_empty_map():
    """Handle self-addition, mixed schemas, missing matched_iou_sum, and empty-GT macro mAP."""
    det = detection_counts_from_boxes([[0, 0, 2, 2]], [1], [[0, 0, 2, 2]], [1], [0.9])
    # Self-addition must terminate cleanly and double counts
    add_counts(det, det)
    assert det["detections"]["1"]["n_gt"] == 2
    assert len(det["detections"]["1"]["scores"]) == 2

    # Mixed schema in summarize_oof must raise
    with pytest.raises(ValueError, match="mixed OOF count schemas"):
        summarize_oof(
            [
                {"obj": {"tp": 1, "fp": 0, "fn": 0}},
                {
                    "obj": detection_counts_from_boxes(
                        [[0, 0, 1, 1]], [1], [[0, 0, 1, 1]], [1], [0.9]
                    )
                },
            ]
        )

    # Missing matched_iou_sum when tp > 0 marks mean_matched_iou as None rather than 0.0
    no_iou_sum = {
        "detections": {"1": {"n_gt": 1, "scores": [0.9], "tp_flags": [1]}},
        "iou_threshold": 0.5,
    }
    assert metrics_from_counts(no_iou_sum)["mean_matched_iou"] is None
    # Passing unknown accumulator as incoming counts (empty total) and merging with numeric sum
    unknown_acc = add_counts({}, no_iou_sum)
    re_pooled_none = add_counts({}, unknown_acc)
    assert re_pooled_none["detections"]["1"]["matched_iou_sum"] is None
    pooled_none = add_counts(add_counts({}, det), unknown_acc)
    assert pooled_none["detections"]["1"]["matched_iou_sum"] is None
    assert metrics_from_counts(pooled_none)["mean_matched_iou"] is None

    # Empty detection entry with matched_iou_sum=None (tp=0) must not discard real IoUs
    empty_none_iou = {
        "detections": {
            "1": {"n_gt": 0, "scores": [], "tp_flags": [], "matched_iou_sum": None}
        },
        "iou_threshold": 0.5,
    }
    pooled_with_empty = add_counts(add_counts({}, det), empty_none_iou)
    assert metrics_from_counts(pooled_with_empty)["mean_matched_iou"] == pytest.approx(
        1.0
    )

    # Empty GT fold has undefined map (None); macro averages only folds with GT
    empty_gt = detection_counts_from_boxes(
        np.zeros((0, 4)), [], [[0, 0, 1, 1]], [1], [0.95]
    )
    has_gt = detection_counts_from_boxes(
        [[0, 0, 1, 1]], [1], [[0, 0, 1, 1]], [1], [0.9]
    )
    oof_res = summarize_oof([{"obj": empty_gt}, {"obj": has_gt}])
    assert oof_res["micro"]["obj"]["map"] == pytest.approx(0.5)
    assert oof_res["macro"]["obj"]["map"] == pytest.approx(1.0)


def test_spatial_kfold_active_geometry_column_and_band_mask(tmp_path):
    """Read active non-'geometry' GeoDataFrame column and respect raster band masks."""
    import geopandas as gpd
    import rasterio
    from rasterio.transform import from_origin
    from shapely.geometry import box

    gdf = gpd.GeoDataFrame(
        {
            "path": ["a.tif", "b.tif"],
            "footprint": [box(0, 0, 10, 10), box(20, 0, 30, 10)],
        },
        geometry="footprint",
        crs="EPSG:32610",
    )
    sp = spatial_kfold_split(gdf, k=2, method="band")
    assert len(sp["folds"]) == 2

    # Write 2 tiles where tile 0 has class 1 valid and class 2 masked via dataset mask
    imgs, masks = [], []
    for idx in range(2):
        img_p = tmp_path / f"img_{idx}.tif"
        msk_p = tmp_path / f"msk_{idx}.tif"
        profile = {
            "driver": "GTiff",
            "height": 2,
            "width": 2,
            "count": 1,
            "dtype": "uint8",
            "crs": "EPSG:32610",
            "transform": from_origin(idx * 20, 10, 5, 5),
        }
        with rasterio.open(img_p, "w", **profile) as dst:
            dst.write(np.ones((1, 2, 2), dtype=np.uint8))
        with rasterio.open(msk_p, "w", **profile) as dst:
            dst.write(np.array([[[1, 2], [2, 2]]], dtype=np.uint8))
            if idx == 0:
                dst.write_mask(np.array([[255, 0], [0, 0]], dtype=np.uint8))
        imgs.append(str(img_p))
        masks.append(str(msk_p))
    sp_masked = spatial_kfold_split(
        imgs, k=2, method="block", block_size=10.0, stratify_masks=masks
    )
    assert len(sp_masked["folds"]) == 2


def test_spatial_kfold_auto_block_size_finds_skipped_resolution():
    """Find a feasible grid resolution that the doubling search steps over."""
    tiles = [
        {"path": str(i), "bounds": b}
        for i, b in enumerate(
            [(0, 0, 0.6, 0.1), (0.34, 0, 0.36, 0.1), (0.6, 0, 1, 0.1), (0.6, 0, 1, 0.1)]
        )
    ]
    split = spatial_kfold_split(tiles, k=3)
    assert len(set(split["groups"])) == 3
    assert split["groups"][2] == split["groups"][3]


def test_add_counts_rejects_bad_matrix_and_threshold_without_mutation():
    """Reject malformed confusion matrices and leave totals unchanged on threshold mismatch."""
    with pytest.raises(ValueError, match="confusion_matrix must be"):
        add_counts({}, {"confusion_matrix": [[1, 0]], "num_classes": 2})
    total = {"iou_threshold": 0.5}
    with pytest.raises(ValueError, match="iou_threshold"):
        add_counts(
            total,
            {
                "iou_threshold": 0.75,
                "detections": {"0": {"n_gt": 1, "scores": [], "tp_flags": []}},
            },
        )
    assert total == {"iou_threshold": 0.5}


def test_spatial_kfold_auto_block_size_beyond_tile_count():
    """Allow grid resolutions finer than the number of tiles."""
    tiles = [
        {"path": "a", "bounds": (0, 0, 10, 1)},
        {"path": "b", "bounds": (2, 0, 10, 1)},
    ]
    split = spatial_kfold_split(tiles, k=2)
    assert len(set(split["groups"])) == 2


def test_run_kfold_rejects_fractional_excluded_indices(tmp_path):
    """Reject non-integer excluded indices instead of truncating them."""
    with pytest.raises(ValueError, match="excluded indices must be integers"):
        run_kfold(
            4,
            2,
            42,
            tmp_path,
            lambda *a: {"oof": {"m": {"tp": 1, "fp": 0, "fn": 0}}},
            folds=[
                {"train": [1], "val": [0], "excluded": [2.9]},
                {"train": [0], "val": [1, 3]},
            ],
        )


def test_run_kfold_rejects_folds_missing_samples(tmp_path):
    """Require explicit validation folds to cover every sample."""
    with pytest.raises(ValueError, match="cover every sample"):
        run_kfold(
            4,
            2,
            42,
            tmp_path,
            lambda *a: {"oof": {"m": {"tp": 1, "fp": 0, "fn": 0}}},
            folds=[{"train": [1, 2], "val": [0]}, {"train": [0, 2], "val": [1]}],
        )


def test_kfold_argument_guards(tmp_path):
    """Accept NumPy n_samples and reject unsupported argument combinations."""
    summary = run_kfold(
        np.int64(4),
        2,
        42,
        tmp_path,
        lambda f, tr, va, d: {"oof": {"m": {"tp": len(va), "fp": 0, "fn": 0}}},
    )
    assert summary["complete"]
    with pytest.raises(ValueError, match="num_classes"):
        add_counts({}, {"confusion_matrix": [[1, 0], [0, 1]]})
    tiles = [{"path": str(i), "bounds": (i, 0, i + 1, 1)} for i in range(4)]
    with pytest.raises(ValueError, match="block_size"):
        spatial_kfold_split(tiles, k=2, method="band", block_size=2.0)
