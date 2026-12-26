# pansharpen module

Classical pansharpening of multispectral imagery with a higher-resolution panchromatic band (`pansharpen_image` with `brovey`, `ihs`, `pca`, and `gram_schmidt`), plus fidelity metrics for Wald's protocol (`evaluate_pansharpening`: SAM, ERGAS, RMSE, PSNR, CC, UIQI, and SSIM).

```python
import geoai

# ms.tif: Landsat 8/9 Level-1 bands 4, 3, 2; pan.tif: band 8
geoai.pansharpen_image(
    "ms.tif", "pan.tif", "fused.tif", method="gram_schmidt", weights="landsat8_rgb"
)
```

::: geoai.tools.pansharpen
