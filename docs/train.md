# train module

Provides comprehensive model training pipelines for object detection, instance segmentation, and semantic segmentation on geospatial imagery. This module handles dataset preparation, augmentation, training loops, evaluation, and model export, supporting architectures such as Mask R-CNN, Faster R-CNN, and U-Net variants with geospatial-aware data loading.

## Mixed Precision, Gradient Accumulation, and Checkpoint Resume

Both `train_segmentation_model` and `train_MaskRCNN_model` support modern training controls for faster convergence and resilient long runs:

- **Automatic Mixed Precision (`use_amp=True`)**: Accelerates training and reduces GPU memory consumption on CUDA devices using `torch.amp`.
- **Gradient Accumulation (`grad_accum_steps`)**: Accumulate gradients across multiple mini-batches to simulate larger effective batch sizes when GPU VRAM is constrained.
- **Checkpoint Resume (`resume_from`)**: Pass the path to a saved checkpoint to resume training from the recorded epoch, model weights, optimizer state, and scheduler state.

```python
import geoai

geoai.train_segmentation_model(
    images_dir="tiles/images",
    labels_dir="tiles/labels",
    output_dir="models/unet_amp",
    architecture="unet",
    encoder_name="resnet34",
    num_channels=3,
    num_classes=2,
    batch_size=8,
    num_epochs=30,
    use_amp=True,
    grad_accum_steps=2,
    resume_from=None,  # Set to checkpoint path to resume an interrupted run
)
```

Before training, use `geoai.utils.validate_training_dataset()` to audit chip alignment, NoData ratios, and class balance, and `geoai.utils.spatial_train_val_test_split(..., buffer_distance=...)` (with `buffer_distance > 0` when tiles overlap split boundaries) to prevent spatial data leakage across splits.

## K-Fold Cross-Validation

Pass `k_folds=5` to `train_segmentation_model` for built-in CV with fresh models,
training on K-1 folds and validation on the remaining fold. That held-out fold
also selects the checkpoint and supplies OOF predictions; `val_split` is ignored
in CV mode. Each fold retains the usual history/checkpoint format for
`plot_performance_metrics` and `semantic_segmentation_batch`. See
[K-fold cross-validation](cross_validation.md) for built-in and callback-based usage.
Choose `monitor="val_loss"` or `monitor="val_iou"` for checkpoint selection and
early stopping. Pass the returned `ensemble_model_paths` to batch inference to
average selected fold models' probabilities on new imagery.

!!! example "Related Examples"
    - [Spatial Split and Dataset Audit](examples/spatial_split_and_dataset_audit.md)
    - [Streaming Tiled Inference](examples/streaming_tiled_inference.md)
    - [Train Object Detection Model](examples/train_object_detection_model.md)
    - [Train Segmentation Model](examples/train_segmentation_model.md)
    - [K-fold Cross-validation](examples/kfold_cross_validation.md)
    - [Train Instance Segmentation Model](examples/train_instance_segmentation_model.md)

::: geoai.train
