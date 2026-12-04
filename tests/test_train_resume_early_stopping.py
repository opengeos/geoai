"""Early stopping must continue where it left off when training is resumed.

The epoch and validation functions are replaced by stubs that return a fixed
IoU sequence, so the tests check only the bookkeeping of the training loops:
an interrupted-then-resumed run must stop after the same number of epochs as
an uninterrupted run with the same patience.
"""

import os
import tempfile
import unittest
from unittest import mock

import numpy as np
import rasterio
import torch
from rasterio.transform import from_origin

import geoai.train as T

PATIENCE = 3
# Best IoU at epoch 1, then no improvement: patience 3 stops after epoch 4.
IOUS = [0.5, 0.4, 0.4, 0.4, 0.4, 0.4, 0.4, 0.4, 0.4, 0.4]
EXPECTED_EPOCHS = 1 + PATIENCE


def _write_tif(path, arr):
    arr = arr if arr.ndim == 3 else arr[np.newaxis]
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        height=arr.shape[1],
        width=arr.shape[2],
        count=arr.shape[0],
        dtype=str(arr.dtype),
        crs="EPSG:32610",
        transform=from_origin(500000.0, 4200000.0, 1.0, 1.0),
    ) as dst:
        dst.write(arr)


def _make_tiles(root, n=6, size=32):
    images, labels = os.path.join(root, "images"), os.path.join(root, "labels")
    os.makedirs(images)
    os.makedirs(labels)
    rng = np.random.default_rng(0)
    for i in range(n):
        _write_tif(
            os.path.join(images, f"tile_{i}.tif"),
            rng.integers(0, 255, (3, size, size), dtype=np.uint8),
        )
        label = np.zeros((size, size), dtype=np.uint8)
        label[8:24, 8:24] = 1
        _write_tif(os.path.join(labels, f"tile_{i}.tif"), label)
    return images, labels


class _ScriptedRun:
    """Stub epoch and validation functions shared by every part of one run.

    ``epochs`` counts training epochs. Validation returns the IoU of the epoch
    just trained, so an extra validation after the loop (the detection trainer
    scores the best model once more) does not shift the sequence.
    """

    def __init__(self):
        self.epochs = 0

    def train_epoch(self, *args, **kwargs):
        self.epochs += 1
        return 0.1

    def validate(self, *args, **kwargs):
        iou = IOUS[max(self.epochs - 1, 0)]
        return {"loss": 1.0, "IoU": iou, "F1": iou, "Precision": iou, "Recall": iou}


class TestResumeKeepsEarlyStoppingCounter(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.images, self.labels = _make_tiles(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    # ---------------------------------------------------------------- semantic
    def _semantic(self, out_dir, num_epochs, run, **kwargs):
        with (
            mock.patch.object(
                T, "train_semantic_one_epoch", side_effect=run.train_epoch
            ),
            mock.patch.object(T, "evaluate_semantic", side_effect=run.validate),
        ):
            T.train_segmentation_model(
                images_dir=self.images,
                labels_dir=self.labels,
                output_dir=out_dir,
                architecture="unet",
                encoder_name="resnet18",
                encoder_weights=None,
                num_channels=3,
                num_classes=2,
                batch_size=2,
                num_epochs=num_epochs,
                early_stopping_patience=PATIENCE,
                device=torch.device("cpu"),
                num_workers=0,
                verbose=False,
                **kwargs,
            )

    def test_semantic_resume_keeps_patience(self):
        straight = _ScriptedRun()
        self._semantic(os.path.join(self.tmp.name, "straight"), 10, straight)
        self.assertEqual(straight.epochs, EXPECTED_EPOCHS)

        # Interrupt after 3 epochs (2 without improvement), then resume.
        out = os.path.join(self.tmp.name, "resumed")
        run = _ScriptedRun()
        self._semantic(out, 3, run)
        self.assertEqual(run.epochs, 3)
        self._semantic(
            out,
            10,
            run,
            checkpoint_path=os.path.join(out, "last_checkpoint.pth"),
            resume_training=True,
        )
        self.assertEqual(run.epochs, EXPECTED_EPOCHS)

    def test_semantic_checkpoint_without_counter_still_resumes(self):
        """Checkpoints written before the counter was saved resume with it at 0."""
        out = os.path.join(self.tmp.name, "old")
        run = _ScriptedRun()
        self._semantic(out, 3, run)
        ckpt_path = os.path.join(out, "last_checkpoint.pth")
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        ckpt.pop("epochs_without_improvement", None)
        torch.save(ckpt, ckpt_path)
        self._semantic(out, 10, run, checkpoint_path=ckpt_path, resume_training=True)
        self.assertEqual(run.epochs, 3 + PATIENCE)

    # ---------------------------------------------------------------- detection
    def _detection(
        self, out_dir, num_epochs, run, *, data_parallel=False, model=None, **kwargs
    ):
        if model is None:
            model = torch.nn.Conv2d(3, 1, 1)  # never run: the epoch functions are stubs
        if data_parallel:
            model = torch.nn.DataParallel(model)
        with (
            mock.patch.object(T, "train_one_epoch", side_effect=run.train_epoch),
            mock.patch.object(T, "evaluate", side_effect=run.validate),
        ):
            T.train_MaskRCNN_model(
                images_dir=self.images,
                labels_dir=self.labels,
                output_dir=out_dir,
                num_channels=3,
                model=model,
                pretrained=False,
                batch_size=2,
                num_epochs=num_epochs,
                early_stopping_patience=PATIENCE,
                device=torch.device("cpu"),
                num_workers=0,
                verbose=False,
                **kwargs,
            )
        return model

    @staticmethod
    def _filled_conv(value):
        """Return a 1x1 conv whose parameters all equal ``value``."""
        conv = torch.nn.Conv2d(3, 1, 1)
        with torch.no_grad():
            for param in conv.parameters():
                param.fill_(value)
        return conv

    def _assert_weights(self, model, value):
        """Assert every parameter of ``model`` equals ``value``."""
        for param in model.parameters():
            self.assertTrue(torch.all(param == value), msg=f"expected {value}")

    def test_detection_resume_keeps_patience(self):
        straight = _ScriptedRun()
        self._detection(os.path.join(self.tmp.name, "straight"), 10, straight)
        self.assertEqual(straight.epochs, EXPECTED_EPOCHS)

        out = os.path.join(self.tmp.name, "resumed")
        run = _ScriptedRun()
        self._detection(out, 3, run)
        self.assertEqual(run.epochs, 3)
        self._detection(
            out, 10, run, resume_from=os.path.join(out, "last_checkpoint.pth")
        )
        self.assertEqual(run.epochs, EXPECTED_EPOCHS)

    def test_detection_data_parallel_reloads_best_weights(self):
        """Final evaluation must see epoch 1's weights, not the last epoch's."""
        run = _ScriptedRun()
        train_epoch, validate = run.train_epoch, run.validate
        evaluated = []

        def stamp_weights(model, *args, **kwargs):
            # Give each epoch distinct weights: epoch N fills them with N.
            loss = train_epoch()
            with torch.no_grad():
                for param in model.parameters():
                    param.fill_(float(run.epochs))
            return loss

        def record_weights(model, *args, **kwargs):
            evaluated.append(next(model.parameters()).flatten()[0].item())
            return validate()

        run.train_epoch, run.validate = stamp_weights, record_weights
        out = os.path.join(self.tmp.name, "parallel")
        # IOUS peaks in epoch 1, so best_model.pth holds the epoch-1 weights.
        self._detection(out, 2, run, data_parallel=True)
        self.assertTrue(os.path.isfile(os.path.join(out, "best_model.pth")))
        self.assertEqual(evaluated, [1.0, 2.0, 1.0])

    def test_detection_plain_model_loads_prefixed_weights(self):
        weights = os.path.join(self.tmp.name, "wrapped.pth")
        torch.save(torch.nn.DataParallel(self._filled_conv(7.0)).state_dict(), weights)
        model = self._detection(
            os.path.join(self.tmp.name, "target"),
            0,
            _ScriptedRun(),
            model=self._filled_conv(0.0),
            pretrained_model_path=weights,
        )
        self._assert_weights(model, 7.0)

    def test_detection_data_parallel_resumes_from_checkpoint(self):
        out = os.path.join(self.tmp.name, "checkpoint")
        run = _ScriptedRun()
        self._detection(out, 1, run, model=self._filled_conv(7.0))
        model = self._detection(
            out,
            2,
            run,
            data_parallel=True,
            model=self._filled_conv(0.0),
            resume_from=os.path.join(out, "last_checkpoint.pth"),
        )
        self.assertEqual(run.epochs, 2)
        self._assert_weights(model, 7.0)

    def test_detection_data_parallel_loads_raw_weights(self):
        source = os.path.join(self.tmp.name, "source")
        self._detection(source, 1, _ScriptedRun(), model=self._filled_conv(7.0))
        model = self._detection(
            os.path.join(self.tmp.name, "target"),
            0,
            _ScriptedRun(),
            data_parallel=True,
            model=self._filled_conv(0.0),
            pretrained_model_path=os.path.join(source, "best_model.pth"),
        )
        self._assert_weights(model, 7.0)

    def test_detection_data_parallel_loads_prefixed_weights(self):
        weights = os.path.join(self.tmp.name, "wrapped.pth")
        torch.save(torch.nn.DataParallel(self._filled_conv(7.0)).state_dict(), weights)
        model = self._detection(
            os.path.join(self.tmp.name, "target"),
            0,
            _ScriptedRun(),
            data_parallel=True,
            model=self._filled_conv(0.0),
            pretrained_model_path=weights,
        )
        self._assert_weights(model, 7.0)


if __name__ == "__main__":
    unittest.main()
