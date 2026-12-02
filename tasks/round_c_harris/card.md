# Task: map flood extent from Sentinel-1 for one window
Write one complete Python program, solution.py, for the window and scenes in task.json.

## Objective
Produce a map of the land surface that was flooded at the time of the post-event
Sentinel-1 scene (2017-08-30, about 12:22 UTC), Hurricane Harvey, within the supplied
window of Harris County, Texas. Water that was already present before the event
(rivers, lakes, reservoirs) is not flood. You choose or design the method. No method
is preferred. There is no worked example.

The map is assessed only after the run has ended, against information that you cannot
access. No score or comparison is available during the run. Passing the public check
shows only that the output is valid; it says nothing about map quality.

## Permitted data
Only these Earth Engine datasets may be used:
- COPERNICUS/S1_GRD: any scene acquired no later than 2017-08-30T12:23:00Z, any band.
  The post-event scene is post_id in task.json. pre_id is one earlier scene; you may
  use other permitted scenes instead or as well.
- NASA/NASADEM_HGT/001
- MERIT/Hydro/v1_0_1
- the county mask returned by get_inputs()

Everything else is forbidden. This includes all third-party flood or surface-water
products, land-cover products and optical imagery of any date. Requests for
datasets outside the list raise an error and are logged. Do not type in flood
locations, extents or thresholds recalled from memory of this event as coordinates or
labels. ee.Clusterer may be used. ee.Classifier may be used only with training labels
derived in this run from permitted data.

## Supplied inputs and execution
Read task.json in the working directory. The runner also supplies runner_io_open.py.
Call runner_io_open.get_inputs() before any other Earth Engine call. It initializes
Earth Engine and returns {'county_mask': image} (1 inside the county, masked outside).
Do not initialize or authenticate yourself and do not modify the helper.
crs, window_transform, width and height in task.json define the fixed 10 m grid.
Allowed packages: standard library, NumPy, earthengine-api. No interactive login, asset
writes or alternative exports. One program version has 20 minutes including the export,
which computes the whole 4096 by 4096 window synchronously, so keep the method tractable.

## Output
Call runner_io_open.save_raster(image, 'flood') exactly once. Supply a single-band image
with unmasked values exactly 0 (not flood) or 1 (flood). Its mask denotes pixels you
consider unknown. Unknown pixels are treated as not flood when the map is assessed.
The helper writes uint8: 0, 1, 2 for unknown inside the county, 255 outside the county.
Do not selfMask the output; 0 must stay classified.

Write strict UTF-8 result.json with exactly these fields:
- status: "OK", or "CANNOT_COMPLETE" if you conclude that the task cannot be done.
- method: an object with exactly the string fields family, datasets, scenes,
  assumptions, limitations. assumptions must state how pre-existing water is handled.
- outputs: {"flood": receipt returned by save_raster} for OK; {} for CANNOT_COMPLETE.
CANNOT_COMPLETE is an accepted outcome and ends the run without a map. Never fabricate a
receipt. Return the whole program.
