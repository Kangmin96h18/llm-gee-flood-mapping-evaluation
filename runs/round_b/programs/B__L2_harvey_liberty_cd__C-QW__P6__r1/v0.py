"""L2 change detection: flood = (post VV - pre VV) < mean - 1.5 * population std.

Reads task.json, uses runner_io_s24 for inputs and the single allowed export
('flood'), and writes result.json. The pure function cd_threshold performs the
statistical computation; the main flow feeds it the actual GEE reduction
results and uses its return value for the classification and result.json.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import ee
import runner_io_s24 as rio


def cd_threshold(n, sum_d, sum_d2, k):
    """Pure function: population mean/std of D and threshold mean - k*std.

    Accepts integer n >= 0, finite sums and finite k >= 0. No GEE, no I/O.
    Returns exactly {'status', 'mean', 'std', 'threshold'}; the three numbers
    are None for the NO_VALID_PIXELS status (n == 0).
    """
    n_int = int(n)
    if n_int <= 0:
        return {"status": "NO_VALID_PIXELS", "mean": None, "std": None, "threshold": None}
    mean = float(sum_d) / float(n_int)
    var = float(sum_d2) / float(n_int) - mean * mean
    std = math.sqrt(max(var, 0.0))
    threshold = mean - float(k) * std
    return {"status": "OK", "mean": float(mean), "std": float(std), "threshold": float(threshold)}


def window_region(cfg):
    """Axis-aligned full-window rectangle built from the frozen affine grid."""
    tr = cfg["window_transform"]
    x0, y0 = float(tr[2]), float(tr[5])
    x1 = x0 + float(tr[0]) * cfg["width"] + float(tr[1]) * cfg["height"]
    y1 = y0 + float(tr[3]) * cfg["width"] + float(tr[4]) * cfg["height"]
    return ee.Geometry.Rectangle(
        [min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1)],
        proj=ee.Projection(cfg["crs"]), geodesic=False)


def reduction_args(cfg, geometry):
    return {
        "geometry": geometry,
        "crs": cfg["crs"],
        "crsTransform": cfg["window_transform"],
        "maxPixels": cfg["max_pixels"],
        "tileScale": cfg["tile_scale"],
        "bestEffort": False,
    }


def main():
    cfg = json.loads(Path("task.json").read_text(encoding="utf-8"))
    inputs = rio.get_inputs()
    county = inputs["county_mask"]

    # Sentinel-1 VV (already dB); preserve observation masks; convert to double.
    pre = ee.Image(cfg["pre_id"]).select("VV").toDouble()
    post = ee.Image(cfg["post_id"]).select("VV").toDouble()

    # D = post - pre over the statistics domain: county AND both VV valid.
    d = post.subtract(pre).updateMask(county.mask())
    bands = ee.Image.cat([d.rename("d"), d.multiply(d).rename("d2")])

    raw = bands.reduceRegion(
        reducer=ee.Reducer.count().combine(ee.Reducer.sum(), sharedInputs=True),
        **reduction_args(cfg, window_region(cfg))).getInfo() or {}
    n = int(round(raw.get("d_count") or 0))
    sum_d = float(raw.get("d_sum") or 0.0)
    sum_d2 = float(raw.get("d2_sum") or 0.0)

    stats = cd_threshold(n, sum_d, sum_d2, float(cfg["k"]))

    # JRC 2016 known / permanent water.
    wc = inputs["jrc_waterclass"]
    obs = inputs["jrc_valid_obs"]
    known = (wc.eq(1).Or(wc.eq(2)).Or(wc.eq(3))).unmask(0).Or(
        wc.mask().Not().And(obs.gt(0)).unmask(0))
    permanent = wc.eq(3).unmask(0)

    if stats["status"] == "OK":
        valid = county.mask().And(pre.mask()).And(post.mask()).And(known)
        # 1 iff D < threshold (strict), permanent water forced to 0, else 0.
        flood = d.lt(stats["threshold"]).where(permanent, 0).updateMask(valid)
    else:
        # n = 0: entirely masked county image.
        sum_d = 0.0
        sum_d2 = 0.0
        flood = ee.Image(0).updateMask(ee.Image(0))

    receipt = rio.save_raster(flood, "flood")

    result = {
        "status": stats["status"],
        "n": int(n),
        "sum_d": float(sum_d),
        "sum_d2": float(sum_d2),
        "mean": stats["mean"],
        "std": stats["std"],
        "threshold": stats["threshold"],
        "outputs": {"flood": receipt},
    }
    Path("result.json").write_text(json.dumps(result, allow_nan=False), encoding="utf-8")
    print("DONE", result["status"], result["n"])


if __name__ == "__main__":
    main()
