# Task L3: global-Kittler pre/post flood workflow in Google Earth Engine

## Goal
Write a complete Python program `solution.py` that uses the Earth Engine Python API to implement the specified global-Kittler pre/post flood workflow for one frozen window over Harris County, Texas (Hurricane Harvey, 2017). Read `task.json`, write `result.json`, and export three rasters named `pre_water`, `post_water` and `flood` through `runner_io.save_raster`. Geometry, initialisation and file transport are provided; the scientific processing is your responsibility.

## Supplied files and helper
The working directory contains `task.json`, `county_geometry_5070.json` and `runner_io.py`.

`task.json` fields: `task_id`, `gee_project`, `crs` (EPSG:5070), `window_transform` (Earth Engine affine [a, b, c, d, e, f]), `width` and `height` (4096), `pre_id` and `post_id` (full COPERNICUS/S1_GRD asset IDs), `histogram` ({"min": -40, "max": 10, "bins": 256}), `max_pixels` (100000000), `tile_scale` (4), `threshold_range` ([−30, −5] dB) and `jrc` (source descriptions).

`runner_io` provides two functions:
- `get_inputs()` initialises Earth Engine in this process and returns a dict of `ee.Image`: `county_mask` (1 inside the county on the window grid, masked outside), `jrc_waterclass` (raw JRC/GSW1_4/YearlyHistory 2016 band `waterClass`; pixels where water was never detected are masked in this source) and `jrc_valid_obs` (raw JRC/GSW1_4/Metadata band `valid_obs`). Call it before any other Earth Engine call. Do not call `ee.Initialize` or `ee.Authenticate` yourself.
- `save_raster(image, name)` exports one single-band `ee.Image` on the frozen window grid and returns a receipt dict. `name` must be `pre_water`, `post_water` or `flood`, each used once. Unmasked values must be exactly 0 or 1; masked pixels are written as unknown. The helper writes uint8: 0, 1, 2 = unknown inside the county, 255 = outside the county (NoData). It raises an error for other values. Do not use `selfMask()` on these outputs: it would turn valid zeros into unknown.

## Data
Select band `VV` (already in dB) from each of the two specified Sentinel-1 scenes. Preserve each scene's own mask. Apply no speckle filter, unit conversion, mosaicking, terrain filter or morphological cleaning. All sampling uses Earth Engine's default nearest-neighbour resampling on the frozen grid.

## Histograms and thresholds
For each date separately, reduce the valid VV pixels inside the county and the window. Use the window rectangle (from `window_transform`, `width`, `height`) as the region, mask the image with `county_mask`, and use `ee.Reducer.fixedHistogram(-40, 10, 256, False).unweighted()` with `crs` and `crsTransform` from `task.json`, `maxPixels` = 100000000, `tileScale` = 4 and `bestEffort` = False. Do not pass `scale`. Bins are [−40, 10); values outside this interval are excluded from the histogram but are still classified. If the reduction returns a missing, null or empty histogram, use 256 zero counts; a malformed non-empty result is an error.

Apply this Kittler calculation to each histogram, using bin centres x_i = (edge_i + edge_(i+1)) / 2 with edges −40 + i·(50/256):
- Candidate splits are s = 0 … 254 whose threshold edge_(s+1) lies within `threshold_range`, i.e. −30 ≤ edge_(s+1) ≤ −5 dB (inclusive); other splits are not considered. For a candidate s, class 0 is bins 0..s and class 1 is bins s+1..255 (all bins, not only those inside the range). For each class compute the count share P, the count-weighted mean and the population variance (no sample correction); σ is the population standard deviation.
- A split is invalid if either class has total count 0 or non-positive variance. A class has zero variance exactly when fewer than two of its bins have a positive count; apply this rule directly rather than testing a floating-point variance against zero.
- Minimise J = 1 + 2[P0 ln(σ0) + P1 ln(σ1)] − 2[P0 ln(P0) + P1 ln(P1)] (natural logarithms) over the valid candidates. Choose the smallest s with J(s) ≤ J_min + 1e−12. The threshold is edge_(s+1).
- If no candidate split is valid, the date has status `NO_VALID_SPLIT`.

## Water, permanent water and flood
- Water on a date: VV < threshold (equality is non-water), defined only where that date's VV is valid.
- JRC 2016 is known where `waterClass` is 1, 2 or 3, and also where `waterClass` is masked and `valid_obs` > 0 (water never detected, but observed). `waterClass` 0, or masked without observations, is unknown. Permanent water: `waterClass` == 3.
- Flood = post water AND NOT pre water AND NOT permanent water. Flood is valid only where both VV observations, the JRC status and both thresholds are valid; elsewhere it is masked (unknown). Pre and post water keep their own observation masks.
- If a date has no valid split, export that date's water and the flood as entirely masked, keep the other date where possible, and set the top-level status to `NO_VALID_SPLIT`.

## result.json
Write UTF-8 JSON with exactly: `task_id`; `status` (`OK` only if both thresholds exist and all three exports completed); `pre` and `post`, each with `status`, `split_index`, `threshold`, `criterion` (J at the split) and `histogram_counts` (the 256 counts used); and `outputs`, mapping `pre_water`, `post_water` and `flood` to the receipts returned by `save_raster`. Use null for a missing split, threshold or criterion. Never write NaN or Infinity. An export failure must not be reported as OK.

## Public checks
After execution the runner checks: `result.json` schema; three completed receipts and files; the frozen grid, size, one band, uint8, NoData 255 and allowed values {0, 1, 2, 255}; threshold = edge(split_index + 1) for OK dates; 256 finite non-negative histogram counts per date; and that each water raster contains classified zeros. Passing these checks does not prove scientific correctness; the outputs are evaluated separately.

## Execution
Return one complete Python code block. Allowed packages: the Python standard library, NumPy and `earthengine-api`. The limit is 20 minutes for the whole program, including all three exports, under one shared deadline. No interactive login, asset writes or other exports.
