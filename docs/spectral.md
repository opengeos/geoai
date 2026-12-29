# spectral module

Lightweight NumPy/SciPy/Rasterio preprocessing utilities for multispectral and hyperspectral imagery and spectral libraries:

- `savitzky_golay_smooth`: Savitzky-Golay smoothing (or smoothed derivatives) along the spectral axis with strict NoData isolation.
- `continuum_removal`: Upper-convex-hull continuum removal via Andrew's monotone chain, supporting arbitrary strictly increasing wavelength grids.
- `spectral_derivative`: 1st- and 2nd-order spectral derivatives via `numpy.gradient`, supporting non-uniform band spacing.
- `dark_object_subtraction`: DOS1 additive haze correction with two-pass whole-scene dark-object estimation for seamless tiled GeoTIFF outputs.

```python
import geoai

geoai.savitzky_golay_smooth(
    "hyperspectral.tif", "smoothed.tif", window_length=11, polyorder=2
)
geoai.dark_object_subtraction(
    "radiance.tif", "dos1.tif", method="percentile", percentile=1.0
)
```

::: geoai.tools.spectral