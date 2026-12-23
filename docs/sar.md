# sar module

Synthetic Aperture Radar (SAR) processing and open-water flood mapping utilities for pre-calibrated / terrain-corrected GeoTIFF imagery (e.g., Sentinel-1 RTC).

This module provides decibel conversions (`linear_to_db`, `db_to_linear`), speckle filtering (`speckle_filter` with Lee, simplified 8-direction half-plane Refined Lee, median, and boxcar filters), dual-polarization SAR indices (`calculate_sar_indices`: `vv_vh_ratio`, `vh_vv_ratio`, `ndi`, `rvi`), and flood extent detection (`detect_sar_flood` with single-scene Otsu, split-based bimodal `tiled_otsu`, bi-temporal log-ratio, temporal baseline Z-score, hysteresis region growing via `grow_threshold`, interior hole filling via `max_hole_pixels`, dual-polarization VV+VH modes via `DUAL_POL_MODES`, double-bounce flooded vegetation/urban detection via `double_bounce_db`, DEM slope masking, permanent water exclusion, and optional vector export). When `double_bounce_db` is enabled, `flood_pixels`, `flood_fraction`, and `flood_area_m2` report the combined extent of class `1` (`open_water_pixels`) and class `2` (`double_bounce_pixels`).

In `fused` mode, `threshold` and `grow_threshold` apply to the mean of VV and VH in dB (or to its change in dB from the baseline), not to VV alone. With `method="zscore"`, which `auto` selects for two or more baseline scenes, they are in baseline standard deviations instead. In `union` and `intersection` modes, VH has its own `vh_threshold` and `vh_grow_threshold`, because VH backscatter is usually several dB darker than VV. Without `pre_flood_path`, setting `threshold` requires `vh_threshold`, and setting `grow_threshold` requires `vh_grow_threshold`. With `pre_flood_path`, each defaults to its VV counterpart.

See the [SAR Flood Mapping](examples/sar_flood_mapping.md) example notebook for a complete walkthrough.

::: geoai.tools.sar
