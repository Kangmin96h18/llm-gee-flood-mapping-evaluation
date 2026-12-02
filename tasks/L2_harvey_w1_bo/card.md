# Task L2: tile-based Bmax–Otsu pre/post flood workflow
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

## Fixed tiles and pure function
Partition the 4096 by 4096 window into 8 by 8 tiles of tile_size=512.
Tile (i,j), row-major id=8*i+j, covers rows 512*i..512*i+511 and columns
512*j..512*j+511; tile_pixels=262144. Use each tile rectangle as histogram region,
but keep the task's crsTransform. For each date/tile separately, valid_pixels is
the unweighted count of county pixels with that date's VV unmasked (including
values outside histogram range). Never substitute histogram count sum for valid_pixels.
Call bmax_otsu(payload) once per date, with bin_edges, tiles in row-major order,
bmax_cutoff read from task.json (0.65), and threshold_range. Each tile has counts,
valid_pixels and tile_pixels. The pure function accepts the following input contract:
B+1 strictly increasing finite edges, B>=1, nonnegative finite fractional counts
permitted, non-empty tile list, integer 0<=valid_pixels<=tile_pixels with tile_pixels>0,
0<bmax_cutoff<1, inclusive [lo,hi] with lo<=hi. Its return is the following dict;
the following output section describes the pure-function result, not result.json.
## Required calculation
Use bin centres x_i = (edge_i + edge_(i+1)) / 2. The candidate splits are s = 0 … B−2 whose threshold edge_(s+1) satisfies lo ≤ edge_(s+1) ≤ hi (inclusive). For a split s, class 0 is bins 0..s and class 1 is bins s+1..B−1 (all bins, not only those inside the range).

For one histogram, define the normalised between-class variance of a candidate split as
η(s) = P0 · P1 · (m0 − m1)² / σT²,
where P0 and P1 are the count shares of the two classes, m0 and m1 their count-weighted means, and σT² the population variance of the whole histogram (all B bins, no sample correction). A candidate is undefined if either class has total count 0. The whole histogram has undefined η if its total count is 0 or fewer than two of its bins have a positive count (σT² is then exactly zero; apply this rule directly rather than testing a floating-point variance against zero).

1. **Eligibility.** A tile is eligible if 2 · valid_pixels ≥ tile_pixels (at least half of its pixels are valid).
2. **Bmax.** For each eligible tile, Bmax is the maximum of η(s) over its defined candidate splits. Bmax is null for an ineligible tile, for a tile whose η is undefined, and for a tile with no defined candidate.
3. **Selection.** A tile is selected if its Bmax is not null and Bmax > `bmax_cutoff` (strictly greater).
4. **Pooling.** Add the counts of all selected tiles bin by bin to form one pooled histogram. Do not average per-tile thresholds.
5. **Otsu split.** On the pooled histogram, choose the candidate split that maximises η(s). Choose the smallest s with η(s) ≥ η_max − 1e−12. Return threshold = bin_edges[s+1] and criterion = η(s). This explicit index is the last bin of class 0, not the first bin of class 1.

If no tile is selected, the status is `NO_BIMODAL_TILE`.

## Output contract
Write UTF-8 JSON with exactly the fields `status`, `tile_bmax`, `selected_tiles`, `split_index`, `threshold` and `criterion`.
- `tile_bmax`: one entry per input tile, in input order: the Bmax value or null.
- `selected_tiles`: the zero-based indices of the selected tiles in ascending order, as JSON integers.
- `OK`: `split_index` is the zero-based selected split s as a JSON integer (not 2.0), `threshold` = bin_edges[s+1] and `criterion` = η(s).
- `NO_BIMODAL_TILE`: `tile_bmax` as above, `selected_tiles` = [], and the three split fields null.

Never write NaN or Infinity. Convert NumPy scalars to plain Python int, float or None before writing JSON. These structured outcomes exit with code 0; unexpected crashes are execution failures.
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
Exactly the top-level fields status, pre, post, outputs.
Each date has exactly status, tile_valid_pixels (64 JSON integers), tile_bmax
(64 numbers/nulls), selected_tiles, split_index, threshold, criterion,
pooled_histogram_counts (256 counts, bin-wise sum over selected tiles; all zero
when none selected). status is OK or NO_BIMODAL_TILE. When no tile is selected,
selected_tiles=[], split_index/threshold/criterion=null; use the masked branch above.
Top-level status is OK iff both dates are OK and all exports complete; otherwise
NO_BIMODAL_TILE for the structured no-result outcome. outputs maps pre_water,
post_water, flood to the three helper receipts.
Bmax and criterion absolute tolerance 1e-9; threshold absolute tolerance 1e-12;
all discrete fields/counts and rasters are exact.
