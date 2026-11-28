# Foundation Models

The `geoai.foundation_models` module provides a curated catalog of remote sensing foundation models, a unified backbone adapter interface (`GeoFoundationBackbone`), a factory loader (`load_foundation_model()`), and a parameter-efficient LoRA segmentation head (`FoundationSegmenter`).

## Unified Backbone Adapters and LoRA Fine-Tuning

- **Model catalog discovery**: Browse registered foundation models with `list_foundation_models()` (filtering by `category`, `modality`, `task`, `terratorch_only`, or `huggingface_only`) and inspect metadata via `get_foundation_model_info()`.
- **Unified `GeoFoundationBackbone` adapters**: Wrap heterogeneous vision backbones behind a consistent `extract_features()` contract using `DINOv3BackboneAdapter`, `PrithviBackboneAdapter`, `UniverSatBackboneAdapter`, `TerraTorchBackboneAdapter`, and `TimmBackboneAdapter`.
- **Single-entry loading (`load_foundation_model`)**: Load a backbone by registry name or backend (`backend="terratorch"`, `"timm"`, `"dinov3"`, `"prithvi"`, `"universat"`) and set `wrap=True` to receive a `GeoFoundationBackbone` adapter ready for downstream feature extraction or segmentation.
- **Parameter-efficient segmentation (`FoundationSegmenter` and `inject_lora`)**: Attach a lightweight segmentation decoder on top of any `GeoFoundationBackbone`, freeze the pretrained backbone, and inject low-rank adaptation layers (`LoRALinear`) with `use_lora=True`. Note that `inject_lora` adapts `nn.Linear` layers (such as transformer attention and MLP projections); purely convolutional backbones without `nn.Linear` feature layers (such as `resnet34` with `num_classes=0`) receive no LoRA adapters and only train the decoder head. Export or reload compact adapter checkpoints with `save_lora_weights()` and `load_lora_weights()`.

```python
from geoai.foundation_models import FoundationSegmenter, load_foundation_model

# Use a transformer backbone with nn.Linear projections so LoRA adapters are injected.
# vit_tiny_patch16_224 expects 224x224 inputs by default. Pass dynamic_img_size=True
# for varying patch-divisible tile sizes, or pass img_size=256 to lock a fixed 256x256
# input size (which rejects other sizes such as 224x224).
backbone = load_foundation_model(
    "vit_tiny_patch16_224",
    backend="timm",
    pretrained=True,
    wrap=True,
    dynamic_img_size=True,
)

segmenter = FoundationSegmenter(
    backbone=backbone,
    num_classes=4,
    head_type="conv",
    use_lora=True,
    lora_rank=4,
    freeze_backbone=True,
)

# Save only LoRA adapters and decoder weights after fine-tuning
segmenter.save_lora_weights("lora_segmenter.pt")
```

!!! example "Related Examples"
    - [Foundation Model Adapters](examples/foundation_model_adapters.md)
    - [Foundation Models](examples/foundation_models.md)

::: geoai.foundation_models
