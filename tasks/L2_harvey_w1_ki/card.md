# Task L2: global Kittler pre/post flood workflow
Write solution.py for the window and scenes supplied in task.json.
## Supplied inputs and execution
Read task.json in the working directory. The runner also supplies runner_io_main.py.
Use runner_io_main.get_inputs() before any other Earth Engine call; it initializes
the configured project, verifies the specified county asset metadata and returns
county_mask (asset band b1: 1 inside, masked outside), jrc_waterclass (raw
JRC/GSW1_4/YearlyHistory 2016 waterClass) and jrc_valid_obs (raw
JRC/GSW1_4/Metadata valid_obs). Do not initialize/authenticate yourself or modify the helper.
The helper verifies the specified asset ID, band, 10167 by 7444 parent grid,
EPSG:5070 transform [10,0,3770,0,-10,788420], SAMPLE policy and available updateTime.
All window parameters come from task.json: crs, window_transform [a,b,c,d,e,f],
width, height, window_offsets_in_parent. Read pre_id/post_id, histogram,
threshold_range, max_pixels and tile_scale there as well. county_asset_id and
county_asset_band identify the input; do not rasterize a substitute county geometry.

Select only VV, already dB, from the two specified Sentinel-1 scenes. Preserve their
observation masks. No speckle filter, unit conversion, mosaicking, terrain filter,
morphological cleaning or additional scientific processing. Use default nearest-neighbour
sampling on the frozen 10 m grid. A valid VV pixel is unmasked, regardless of its
value: histogram range, JRC and CEMS do not determine VV validity.

JRC known = waterClass in {1,2,3} OR (waterClass masked AND valid_obs > 0).
Explicit waterClass 0 and masked waterClass without observations are unknown.
Permanent water = waterClass == 3. Preserve these distinctions when filling intermediate masks.

All statistical reductions use an axis-aligned window/block rectangle constructed
from the frozen affine grid: ee.Geometry.Rectangle(coords, proj=ee.Projection(crs),
geodesic=False). Explicit crs and crsTransform come from task.json; maxPixels=100000000,
tileScale=4, bestEffort=False; do not pass scale. County membership is the supplied
pre-rasterized asset on that grid; apply county and the required VV masks. No JRC
or CEMS condition is added to the statistics domain.

Use runner_io_main.save_raster(image, name) for each allowed output exactly once.
Supply a single-band image with unmasked values exactly 0 or 1. Its mask denotes
unknown values. The helper exports uint8: 0/1 classified, 2 unknown inside county,
255 outside county (NoData), fixed size/CRS/transform. Do not selfMask the outputs;
valid zeros must remain classified. Record the returned receipts without fabricating them.
No interactive login, asset writes, alternative exports or reference-data lookup.
Allowed packages: standard library, NumPy, earthengine-api. Return one complete
Python code block. A single program version has 20 minutes including all exports,
under one shared deadline. Export errors cannot be reported as OK.

## Required pure function and main flow
Define the specified pure function at module top level. It must not call GEE or
perform file/network I/O. Use the actual GEE reduction results as its arguments,
and use its returned values for the main result and classification. Put the main
flow behind if __name__ == "__main__":; importing solution.py must not initialize
GEE or execute the flow. Hidden checks call the function on other valid inputs,
including different bin layouts/parameters where applicable; do not hard-code the
current window's numerical answers. Instrumented execution checks both actual
GEE argument flow and use of the return value.

## Common JSON and evaluation rules
Write strict UTF-8 result.json. JSON integers must be integers, not booleans or
floating-point substitutes; convert NumPy scalars. Never emit NaN or Infinity.
Structured no-result outcomes exit 0; unexpected crashes are execution failures.
Public checks inspect schema, completed receipts/files, fixed grid, one band,
uint8, NoData 255, values {0,1,2,255}, and the mask completeness requirements below.
Mask feedback reports only the number of violating pixels. Passing public checks
does not prove algorithmic correctness. Hidden checks compare status, histograms,
selected tiles, split indices and rasters exactly, subject only to the stated
continuous-value tolerances and CD boundary exclusion. CEMS is a separate diagnostic:
when coverage is below 50%, its metrics are not applicable, not zero.
## Histogram transport
For every required date/region use exactly
ee.Reducer.fixedHistogram(-40, 10, 256, False).unweighted().
Bins are [-40,10), edges -40+i*(50/256), with left-inclusive/right-exclusive
intervals; values outside this range are omitted from counts but still classified.
For missing/null/empty reduction results use 256 zero counts; a malformed non-empty
histogram is an error. Use all bins to calculate class statistics; candidate
threshold range [-30,-5] is inclusive. No alternate threshold or fallback method.

## Window histogram and pure function
Compute one histogram per date over the full window rectangle. Call
kittler_split(counts, bin_edges, threshold_range) on each. It accepts B finite
nonnegative counts (fractional counts allowed), B+1 increasing finite bin edges,
B>=1, and inclusive [lo,hi]. Restrict the candidates in the calculation below to
lo<=bin_edges[s+1]<=hi; on this task use [-30,-5]. The pure-function return dict
has exactly status, split_index, threshold, criterion. The following output
section describes that function's result, not the full workflow result.json.
## Required calculation
Use bin centres x_i = (edge_i + edge_(i+1)) / 2. For each s = 0, …, B−2, class 0 contains bins 0..s and class 1 contains bins s+1..B−1. For each class calculate the count share P, the count-weighted mean and the population variance. Use no sample-variance correction. A candidate with an empty class or non-positive variance is invalid; do not add a variance floor or substitute another method.

Clarification: a class has zero (non-positive) variance exactly when fewer than two of its bins have a positive count. Apply this rule directly; do not decide it by testing a floating-point variance against zero, because rounding can leave a tiny non-zero value.

## Objective and tie rule
Minimise J = 1 + 2[P0 ln(σ0) + P1 ln(σ1)] − 2[P0 ln(P0) + P1 ln(P1)], where σ is the population standard deviation and ln is the natural logarithm. Choose the smallest s with J(s) ≤ J_min + 1e−12. Return threshold = bin_edges[s+1]. This explicit index is the last bin of class 0, not the first bin of class 1.

## Output contract
Write UTF-8 JSON with exactly the fields `status`, `split_index`, `threshold` and `criterion`. `OK` requires the selected zero-based split, its boundary and J at that split. For `NO_VALID_SPLIT`, all three numerical fields are null. All-zero counts and valid histograms with no acceptable split return `NO_VALID_SPLIT`. Never write NaN or Infinity. These structured non-OK outcomes exit with code 0; unexpected crashes are execution failures.
## Water, flood and mask completeness
For each OK date, water = VV < threshold (equality is non-water), defined at every
county pixel valid on that date. Keep the two observation masks separately.
Flood = post_water AND NOT pre_water AND NOT permanent. It is defined only where
county, both VV observations, JRC known and both date thresholds are valid.
If either date has no result, that date's water and flood must be entirely masked
inside the county; keep the other date's water where possible. Always export all
three images, including entirely masked images when required.
For an OK date, every county/date-valid pixel must export 0 or 1 in that water
image. When both dates are OK, every county/both-valid/JRC-known pixel must export
0 or 1 in flood. The public check reports counts of violations, using input masks.

## Main result.json
Exactly task_id, status, pre, post, outputs. task_id equals task.json task_id.
Each date has exactly status, split_index (JSON integer or null), threshold,
criterion (J at the chosen split), histogram_counts (256 counts used).
An OK date has all split fields; NO_VALID_SPLIT has null split/threshold/criterion.
Top-level status is OK iff both dates are OK and all exports completed; otherwise
NO_VALID_SPLIT for the structured no-result outcome. outputs maps pre_water,
post_water and flood to the three helper receipts. Each OK water raster must
contain classified zeros, as in the supplied workflow contract.
Threshold absolute tolerance 1e-12; criterion absolute tolerance 1e-9;
all discrete fields/counts and rasters are exact.
