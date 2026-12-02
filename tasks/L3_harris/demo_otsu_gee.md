### Worked example (a different task): single-image Otsu water mask in Earth Engine

This is a partial workflow example on non-Harris data (New Hanover County, North Carolina; Sentinel-1
scene `COPERNICUS/S1_GRD/S1A_IW_GRDH_1SDV_20180919T231350_20180919T231415_023774_0297CC_B86C`, 19 September 2018). Its runner allows only one output, `water`. The
method is Otsu thresholding of a single image, not the requested flood algorithm, and it does not
produce the three rasters the target task requires.

Example `task.json` (abridged): crs EPSG:5070; window_transform [10, 0, 1641110, 0, -10, 1416720]; width and height
1024; image_id as above; histogram {"min": -40, "max": 10, "bins": 256}; max_pixels 100000000;
tile_scale 4; allowed_outputs ["water"].

Recorded result of this example: status OK, split_index 145,
threshold -11.484375; written water raster value counts {'0': 606715, '1': 205796, '255': 236065}.

```python
import json
from pathlib import Path

import ee
from runner_io import get_inputs, save_raster

task = json.loads(Path("task.json").read_text(encoding="utf-8"))
inputs = get_inputs()  # initialises Earth Engine in this process
county = inputs["county_mask"]
crs, tr, width, height = task["crs"], task["window_transform"], task["width"], task["height"]
lo, hi, bins = task["histogram"]["min"], task["histogram"]["max"], task["histogram"]["bins"]
region = ee.Geometry.Rectangle([tr[2], tr[5] + tr[4] * height, tr[2] + tr[0] * width, tr[5]], crs, False)
image = ee.Image(task["image_id"]).select("VV")  # VV in dB, own mask preserved

rows = image.updateMask(county).reduceRegion(
    reducer=ee.Reducer.fixedHistogram(lo, hi, bins, False).unweighted(),
    geometry=region, crs=crs, crsTransform=tr,
    maxPixels=task["max_pixels"], tileScale=task["tile_scale"], bestEffort=False,
).get("VV").getInfo()
if not rows:  # missing, null or empty histogram: no valid observations
    counts = [0] * bins
elif len(rows) != bins:
    raise ValueError(f"unexpected histogram length {len(rows)}")
else:
    counts = [row[1] for row in rows]

edges = [lo + i * (hi - lo) / bins for i in range(bins + 1)]
centres = [(edges[i] + edges[i + 1]) / 2 for i in range(bins)]
total = sum(counts)
best = None
for s in range(bins - 1):  # Otsu: maximise between-class variance
    n0 = sum(counts[: s + 1])
    n1 = total - n0
    if n0 <= 0 or n1 <= 0:
        continue
    m0 = sum(c * x for c, x in zip(counts[: s + 1], centres)) / n0
    m1 = sum(c * x for c, x in zip(counts[s + 1:], centres[s + 1:])) / n1
    score = (n0 / total) * (n1 / total) * (m0 - m1) ** 2
    if best is None or score > best[0]:
        best = (score, s)

if best is None:
    split = {"status": "NO_VALID_SPLIT", "split_index": None, "threshold": None, "criterion": None}
    water = ee.Image(0).updateMask(0)
else:
    score, s = best
    split = {"status": "OK", "split_index": s, "threshold": edges[s + 1], "criterion": score}
    water = image.lt(edges[s + 1])  # masked where the image is masked; valid zeros kept

receipt = save_raster(water.rename("water"), "water")
result = {"task_id": task["task_id"], "status": split["status"],
          "image": {**split, "histogram_counts": counts}, "outputs": {"water": receipt}}
Path("result.json").write_text(json.dumps(result, allow_nan=False), encoding="utf-8")
```
