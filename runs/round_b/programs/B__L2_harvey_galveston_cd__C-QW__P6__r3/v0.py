"""L2 change detection: mean minus k * population standard deviation.

Pure threshold function cd_threshold() at module top level (no GEE / no I/O).
Main flow behind __main__ guard: importing this module does nothing but define.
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
    Population variance (divide by n), no sample correction.
    threshold = mean - k * std.  Not clipped to any search interval.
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
    """Axis-aligned rectangle on the frozen affine grid (geodesic=False)."""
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


def _extract(raw):
    """Robustly pull (n, sum_d, sum_d2) from the single reduceRegion result dict."""
    n_val = None
    sums = []
    for key, val in (raw or {}).items():
        kl = str(key).lower()
        if "count" in kl:
            n_val = val
        elif "sum" in kl:
            sums.append(val)
    sum_d = sums[0] if len(sums) > 0 else None
    sum_d2 = sums[1] if len(sums) > 1 else None
    return n_val, sum_d, sum_d2


def main():
    cfg = json.loads(Path("task.json").read_text(encoding="utf-8"))
    inputs = rio.get_inputs()
    county = inputs["county_mask"]
    wc = inputs["jrc_waterclass"]
    obs = inputs["jrc_valid_obs"]

    # Sentinel-1 VV (already dB), converted to double, observation masks preserved,
    # restricted to the county grid. No filtering / unit conversion / mosaicking.
    pre = ee.Image(cfg["pre_id"]).select("VV").toDouble().updateMask(county)
    post = ee.Image(cfg["post_id"]).select("VV").toDouble().updateMask(county)

    # D = post - pre (double). Mask = county AND pre-valid AND post-valid.
    d = post.subtract(pre)

    # Statistics over the full window: county AND both-valid (no JRC restriction).
    d2 = d.multiply(d)
    stat_img = d.rename("cnt").addBands(d.rename("sd")).addBands(d2.rename("sd2"))
    reducer = ee.Reducer.count().add(ee.Reducer.sum()).add(ee.Reducer.sum())
    raw = stat_img.reduceRegion(reducer=reducer,
                                **reduction_args(cfg, region(cfg))).getInfo()

    n_val, sum_d_val, sum_d2_val = _extract(raw)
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

    # JRC known / permanent water distinctions.
    in_123 = wc.eq(1).Or(wc.eq(2)).Or(wc.eq(3)).unmask(0)
    masked_with_obs = wc.mask().Not().And(obs.gt(0)).unmask(0)
    known = in_123.Or(masked_with_obs)
    permanent = wc.eq(3).unmask(0)

    if status == "OK":
        t = float(threshold)
        # 1 iff D < T (strict); permanent water forced to 0; masked if JRC unknown.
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
