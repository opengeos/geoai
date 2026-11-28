# onnx module

Provides ONNX export and inference capabilities for geospatial models. This module enables converting trained PyTorch models and Hugging Face transformers to the ONNX format for optimized, framework-independent deployment with ONNX Runtime.

Install the optional `onnx` extra (`onnx`, `onnxruntime`, and `onnxscript`) to enable export and inference:

```bash
pip install "geoai-py[onnx]"
```

## Native PyTorch-to-ONNX Export (`export_pytorch_to_onnx`)

Use `export_pytorch_to_onnx()` to export either an in-memory PyTorch `nn.Module` or a saved GeoAI checkpoint (`.pth`) directly to `.onnx`:

- **Parity verification**: Set `verify_parity=True` (default) to compare PyTorch and ONNX Runtime outputs within `parity_atol` immediately after export.
- **Normalization sidecar metadata**: Pass a `normalization` statistics dictionary (for example from `geoai.utils.normalization.compute_raster_normalization_stats()`) to persist preprocessing metadata alongside the exported model so `ONNXGeoModel` applies identical scaling at inference time.
- **Dynamic shapes and quantization**: Supports `dynamic_axes=True`, configurable `opset_version` (default `17`), and optional post-export quantization (`quantize`).

```python
from geoai.onnx import ONNXGeoModel, export_pytorch_to_onnx

report = export_pytorch_to_onnx(
    model_or_checkpoint="models/unet_resnet34.pth",
    output_path="models/unet_resnet34.onnx",
    input_shape=(1, 3, 256, 256),
    task="segmentation",
    architecture="unet",
    encoder_name="resnet34",
    num_classes=2,
    in_channels=3,
    verify_parity=True,
)

if not report["parity_ok"]:
    raise RuntimeError(
        f"ONNX parity check failed (max_abs_diff={report['max_abs_diff']})"
    )

onnx_model = ONNXGeoModel(report["onnx_path"], task="semantic-segmentation")
```

!!! example "Related Examples"
    - [Streaming Tiled Inference](examples/streaming_tiled_inference.md)
    - [ONNX Export and Inference](examples/onnx.md)

::: geoai.onnx
