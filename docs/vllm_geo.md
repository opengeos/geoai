# vllm_geo module

Integrates open-source vision language models served by [vLLM](https://docs.vllm.ai) for geospatial image analysis. vLLM's PagedAttention provides high-throughput self-hosted inference, filling the gap between Ollama (easy but slow) and cloud APIs (fast but costly). This module supports image captioning, visual question answering, prompt-based object detection with sliding window support for large rasters, and bi-temporal visual change comparison in both server mode (`vllm serve <model>`) and in-process mode (`offline=True`).

Suggested models include [Qwen2-VL-7B](https://huggingface.co/Qwen/Qwen2-VL-7B-Instruct), [LLaVA-1.6](https://huggingface.co/llava-hf/llava-v1.6-mistral-7b-hf), and [InternVL2-8B](https://huggingface.co/OpenGVLab/InternVL2-8B).

## Bi-Temporal Change Comparison (`VLLMGeo.compare` and `vllm_compare`)

Compare paired before (`image_t1`) and after (`image_t2`) GeoTIFFs, PIL images, or NumPy arrays to generate natural-language or structured JSON change descriptions:

```python
from geoai.vllm_geo import VLLMGeo

vlm = VLLMGeo(model_id="Qwen/Qwen2-VL-7B-Instruct", base_url="http://localhost:8000/v1")
report = vlm.compare(
    image_t1="site_2020.tif",
    image_t2="site_2024.tif",
    output_format="json",
    resize_to_match=True,
    side_by_side=False,
)
print(report)
```

You can also call the top-level convenience function `vllm_compare()` directly without instantiating `VLLMGeo`.

!!! example "Related Examples"
    - [Geo Embedding Search and Change](examples/geo_embedding_search_and_change.md)

::: geoai.vllm_geo
