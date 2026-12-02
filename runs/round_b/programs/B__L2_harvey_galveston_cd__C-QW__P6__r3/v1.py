"""L2 change detection: mean minus k * population standard deviation.

Pure threshold function cd_threshold() at module top level (no GEE / no I/O).
Main flow behind __main__ guard: importing this module only defines things.
"""

import json
import math
from pathlib import Path

import ee
import runner_io_s24 as rio


def cd_threshold(n, sum_d, sum_d2, k):
    """Change-detection threshold from population moments (pure; no GEE / no I/O).

    Accepts integer n >= 0, finite sums and finite k >= 0.
    Returns a dict with exactly: status, mean, std, threshold.
      n > 0 -> status OK with numeric mean/std/threshold
      n == 0 -> status NO_VALID_PIXELS with mean/std/threshold None
    mean = sum_d / n ; var = sum_d2 / n - mean**2 ; std = sqrt(max(var, 0))
    threshold = mean - k * std.  Population variance, no sample correction.
    The threshold is NOT clipped to any histogram search interval.
    """
    n = int(n)
    if n <= 0:
        return {"status": "NO_VALID_PIXELS", "mean": None, "std": None, "threshold": None}
    mean = float(sum_d) / n
    var = float(sum_d2) / n - mean * mean
    if var < 0.0:
        var = 0.0
    std = math.sqrt(var)
    threshold = mean - float(k) * std
    return {"status": "OK", "mean": mean, "std": std, "threshold": threshold}


def region(cfg, row=0, col=0, w=None, h=None):
    """Axis-aligned rectangle built from the frozen affine grid (geodesic=False)."""
    tr = cfg["window_transform"]
    w = cfg["width"] if w is None else w
    h = cfg["height"] if h is None else h
    left = tr[2] + col * tr[0]
    top = tr[5] + row * tr[4]
    right = left + w * tr[0]
    bottom = top + h * tr[4]
    return ee.Geometry.Rectangle([left, bottom, right, top],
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
    wc = inputs["jrc_waterclass"]
    obs = inputs["jrc_valid_obs"]

    # Sentinel-1 VV (already dB) -> double, observation masks preserved, clipped to
    # the county grid. No speckle filter / unit conversion / mosaicking / terrain.
    pre = ee.Image(cfg["pre_id"]).select("VV").toDouble().updateMask(county)
    post = ee.Image(cfg["post_id"]).select("VV").toDouble().updateMask(county)

    # D = post - pre (double). Mask = county AND pre-valid AND post-valid.
    d = post.subtract(pre)

    # Statistics over the full window with a single reduceRegion call.
    # A single-input reducer (sum) applied to a multi-band image reduces each band
    # and returns band-name keys: summing a ones band == nonweighted count (n),
    # summing D == sum_d, summing D*D (double) == sum_d2. Same domain/mask for all.
    ones = d.multiply(0).add(1).rename("n")
    sd = d.rename("sd")
    sd2 = d.multiply(d).rename("sd2")
    stat_img = ones.addBands(sd).addBands(sd2)
    raw = stat_img.reduceRegion(reducer=ee.Reducer.sum(),
                                **reduction_args(cfg, region(cfg))).getInfo()
    raw = raw or {}

    n_val = raw.get("n")
    sum_d_val = raw.get("sd")
    sum_d2_val = raw.get("sd2")
    n = int(n_val) if n_val is not None else 0
    sum_d = float(sum_d_val) if sum_d_val is not None else 0.0
    sum_d2 = float(sum_d2_val) if sum_d2_val is not None else 0.0
    if n == 0:
        sum_d = 0.0
        sum_d2 = 0.0

    k = float(cfg["k"])
    thr = cd_threshold(n, sum_d, sum_d2, k)
    status = thr["status"]
    mean = thr["mean"]
    std = thr["std"]
    threshold = thr["threshold"]

    # JRC known / permanent-water distinctions preserved when filling masks.
    # known = waterClass in {1,2,3} OR (waterClass masked AND valid_obs > 0)
    in_123 = wc.eq(1).Or(wc.eq(2)).Or(wc.eq(3)).unmask(0)
    masked_with_obs = wc.mask().Not().And(obs.gt(0)).unmask(0)
    known = in_123.Or(masked_with_obs)
    permanent = wc.eq(3).unmask(0)

    if status == "OK":
        t = float(threshold)
        # 1 iff D < T (strict; equality is not flood); permanent water forced to 0;
        # masked (unknown) if either VV missing (already in d's mask) or JRC unknown.
        flood_val = d.lt(t).where(permanent, 0)
        flood = flood_val.updateMask(known).rename("flood")
    else:
        # n == 0 -> entirely masked county image (all unknown inside county).
        flood = ee.Image.constant(0).updateMask(ee.Image.constant(0)).rename("flood")

    receipt = rio.save_raster(flood, "flood")

    result = {
        "status": status,
        "n": int(n),
        "sum_d": float(sum_d),
        "sum_d2": float(sum_d2),
        "mean": mean,
        "std": std,
        "threshold": threshold,
        "outputs": {"flood": receipt},
    }
    Path("result.json").write_text(json.dumps(result, allow_nan=False), encoding="utf-8")
    print("DONE", status, n, mean, std, threshold)


if __name__ == "__main__":
    main()
