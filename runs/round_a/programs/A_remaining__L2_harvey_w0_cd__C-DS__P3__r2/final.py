import json
import math
from pathlib import Path

import ee
import runner_io_main as rio


def cd_threshold(n, sum_d, sum_d2, k):
    """Pure change-detection threshold calculation.

    Returns (status, mean, std, threshold).  For n == 0 the status is
    NO_VALID_PIXELS and the three numeric values are None.
    """
    n = int(n)
    if n <= 0:
        return ("NO_VALID_PIXELS", None, None, None)

    mean = float(sum_d) / n
    var = float(sum_d2) / n - mean * mean
    if var < 0.0:
        var = 0.0
    std = math.sqrt(var)
    threshold = mean - float(k) * std
    return ("OK", mean, std, threshold)


def _window_geometry(cfg):
    """Axis-aligned window rectangle from the frozen affine grid."""
    tr = cfg["window_transform"]
    w = cfg["width"]
    h = cfg["height"]

    xs = [
        tr[2],
        tr[2] + tr[0] * w,
        tr[2] + tr[1] * h,
        tr[2] + tr[0] * w + tr[1] * h,
    ]
    ys = [
        tr[5],
        tr[5] + tr[3] * w,
        tr[5] + tr[4] * h,
        tr[5] + tr[3] * w + tr[4] * h,
    ]
    coords = [min(xs), min(ys), max(xs), max(ys)]
    return ee.Geometry.Rectangle(
        coords, proj=ee.Projection(cfg["crs"]), geodesic=False
    )


def _extract(raw, band, suffix):
    """Read a reducer output value, tolerating reducer naming variations."""
    if not raw:
        return 0.0

    key = f"{band}_{suffix}"
    if key in raw and raw[key] is not None:
        return raw[key]

    for k, v in raw.items():
        if v is not None and k.startswith(band) and k.endswith("_" + suffix):
            return v
    return 0.0


def main():
    cfg = json.loads(Path("task.json").read_text(encoding="utf-8"))

    # Must be the first Earth Engine initialization / call.
    inputs = rio.get_inputs()
    county = inputs["county_mask"]

    pre = ee.Image(cfg["pre_id"]).select("VV").toDouble().updateMask(county)
    post = ee.Image(cfg["post_id"]).select("VV").toDouble().updateMask(county)

    both_valid = pre.mask().And(post.mask())
    d = post.subtract(pre).updateMask(both_valid).rename("d")
    d2 = d.multiply(d).rename("d2")
    ones = d.multiply(0).add(1).rename("ones")

    stack = ee.Image.cat([d, d2, ones])

    reducer = (
        ee.Reducer.sum()
        .unweighted()
        .combine(ee.Reducer.count(), sharedInputs=True)
    )

    raw = stack.reduceRegion(
        reducer=reducer,
        geometry=_window_geometry(cfg),
        crs=cfg["crs"],
        crsTransform=cfg["window_transform"],
        maxPixels=cfg.get("max_pixels", 100000000),
        tileScale=cfg.get("tile_scale", 4),
        bestEffort=False,
    ).getInfo()

    n_val = _extract(raw, "d", "count")
    if float(n_val or 0.0) == 0.0:
        alt_n = _extract(raw, "ones", "sum")
        if alt_n:
            n_val = alt_n

    sum_d = float(_extract(raw, "d", "sum") or 0.0)
    sum_d2 = float(_extract(raw, "d2", "sum") or 0.0)
    n = int(round(float(n_val or 0.0)))

    if n == 0:
        sum_d = 0.0
        sum_d2 = 0.0

    k = float(cfg.get("k", 1.5))
    status, mean, std, threshold = cd_threshold(n, sum_d, sum_d2, k)

    wc = inputs["jrc_waterclass"]
    obs = inputs["jrc_valid_obs"]

    known = wc.eq(1).Or(wc.eq(2)).Or(wc.eq(3)).unmask(0)
    known = known.Or(wc.mask().Not().And(obs.gt(0)).unmask(0))
    permanent = wc.eq(3).unmask(0)

    if status == "OK":
        valid_domain = d.mask().And(known)
        flood_bool = d.lt(float(threshold)).And(permanent.Not())
        flood = flood_bool.updateMask(valid_domain).rename("flood")
    else:
        flood = d.multiply(0).updateMask(ee.Image(0)).rename("flood")

    outputs = {"flood": rio.save_raster(flood, "flood")}

    result = {
        "status": status,
        "n": n,
        "sum_d": sum_d if n > 0 else 0,
        "sum_d2": sum_d2 if n > 0 else 0,
        "mean": mean,
        "std": std,
        "threshold": threshold,
        "outputs": outputs,
    }

    Path("result.json").write_text(
        json.dumps(result, allow_nan=False), encoding="utf-8"
    )
    print("DONE", status)


if __name__ == "__main__":
    main()
