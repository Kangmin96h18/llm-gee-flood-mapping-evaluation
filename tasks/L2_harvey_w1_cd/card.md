# Task L2: change detection using mean minus 1.5 population standard deviations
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

## Difference statistics and pure function
Convert each scene's VV to double before computing D=post-pre. Over the full
window, statistics use county AND pre-valid AND post-valid, without JRC/permanent
restrictions. In one reduceRegion call obtain n, sum_d, sum_d2 using nonweighted
count/sum statistics and the prescribed parameters above. Sum D squared in double.
Call cd_threshold(n, sum_d, sum_d2, k), reading k=1.5 from task.json. The pure
function accepts integer n>=0, finite sums and finite k>=0 for valid statistics.
For n>0 calculate mean=sum_d/n; var=sum_d2/n-mean**2;
std=sqrt(max(var,0)); threshold=mean-k*std. No sample correction. Do not clip this
computed CD threshold to the histogram methods' [-30,-5] search interval.
Return exactly status, mean, std, threshold: OK with numbers for n>0;
NO_VALID_PIXELS with these three numbers null for n=0. Empty sums are represented
as 0 in result.json when n=0. There is no histogram or water-image output for CD.
For the pixel rules below, missing means the respective VV observation is masked;
the pixels below are county pixels; JRC known and permanent water follow the JRC rules above.
## Pixel calculation within the county
1. The statistics domain is every county pixel where both pre-event and post-event VV observations are unmasked, regardless of whether JRC is known or the pixel is permanent water. Let n be the number of such pixels.
2. For these pixels compute the difference D = post-event VV − pre-event VV in dB (post minus pre; do not convert to linear units or use a ratio).
3. Compute the mean μ and the population standard deviation σ of D over the statistics domain (divide by n, no sample correction).
4. The threshold is T = μ − k · σ.
5. Classify every county pixel on the supplied grid:
   - masked (unknown) if either VV observation is masked, or JRC is unknown;
   - 0 if the pixel is permanent water;
   - 1 if D < T (strictly less; equality is not flood);
   - 0 otherwise.

If n = 0 the status is `NO_VALID_PIXELS`.
## Flood and mask completeness
Export only flood through the helper. Use the pixel rules above: missing date or
unknown JRC is masked; known permanent water is 0; other valid pixels are 1 iff
D<threshold, otherwise 0 (equality is not flood). n=0 exports an entirely masked
county image. For OK status, every county/both-valid/JRC-known pixel must export
0 or 1. A public check reports counts of violations using only the input domain.

## Main result.json
Exactly status, n, sum_d, sum_d2, mean, std, threshold, outputs.
n is a JSON integer. For NO_VALID_PIXELS, n=0, sum_d=sum_d2=0,
mean/std/threshold=null. OK requires n>0 and a completed flood export.
outputs maps exactly flood to its helper receipt.
mean, std and threshold tolerance is 1e-9*max(1,abs(reference_value)), the
absolute-floor relative tolerance. States, n and raster
codes match exactly. In the hidden flood comparison only, pixels with
abs(D-T_ref)<1e-6 dB are excluded and counted separately; this does not relax
grid/encoding or public mask completeness. No other tolerance is introduced.
