import json
import math
from pathlib import Path

import ee

import runner_io_main as rio


# ---------------------------------------------------------------------------
# Pure function: change-detection threshold from raw sums (no GEE, no I/O).
# ---------------------------------------------------------------------------
def cd_threshold(n, sum_d, sum_d2, k):
    """Return status/mean/population-std/threshold for D = post - pre.

    n       : integer number of valid difference pixels (>= 0)
    sum_d   : finite sum of D
    sum_d2  : finite sum of D**2
    k       : finite non-negative multiplier on the population std
    """
    n_i = int(n)
    if n_i <= 0:
        return {
            "status": "NO_VALID_PIXELS",
            "mean": None,
            "std": None,
            "threshold": None,
        }
    s1 = 0.0 if sum_d is None else float(sum_d)
    s2 = 0.0 if sum_d2 is None else float(sum_d2)
    kk = 0.0 if k is None else float(k)
    mean = s1 / n_i
    var = s2 / n_i - mean * mean
    std = math.sqrt(max(var, 0.0))
    return {
        "status": "OK",
        "mean": mean,
        "std": std,
        "threshold": mean - kk * std,
    }


def _stat_lookup(stats, band, op):
    for key in (band + "_" + op, band):
        if key in stats:
            return stats[key]
    return None


def _window_rect(cfg):
    tr = [float(v) for v in cfg["window_transform"]]
    a, b, c, d, e, f = tr
    w = float(cfg["width"])
    h = float(cfg["height"])
    x0 = c
    y0 = f
    x1 = c + a * w + b * h
    y1 = f + d * w + e * h
    coords = [min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1)]
    return ee.Geometry.Rectangle(
        coords, proj=ee.Projection(cfg["crs"]), geodesic=False
    )


def main():
    cfg = json.loads(Path("task.json").read_text(encoding="utf-8"))

    # Initializes the project / verifies the county asset.
    inputs = rio.get_inputs()
    county = inputs["county_mask"]
    wc = inputs["jrc_waterclass"]
    obs = inputs["jrc_valid_obs"]

    crs = cfg["crs"]
    transform = [float(v) for v in cfg["window_transform"]]
    max_pixels = int(cfg.get("max_pixels", 100000000))
    tile_scale = int(cfg.get("tile_scale", 4))
    k = cfg["k"]

    # County membership on the frozen grid (1 inside, 0 outside, no mask).
    cmask = county.unmask(0).neq(0).rename("m")

    # VV already in dB; keep the native observation masks exactly.
    pre = ee.Image(cfg["pre_id"]).select("VV").toDouble()
    post = ee.Image(cfg["post_id"]).select("VV").toDouble()

    both_valid = pre.mask().rename("m").And(post.mask().rename("m"))
    domain = both_valid.And(cmask)

    diff = post.subtract(pre).toDouble().updateMask(domain)
    stats_img = diff.rename("d").addBands(diff.multiply(diff).rename("d2"))

    reducer = (
        ee.Reducer.count()
        .unweighted()
        .combine(ee.Reducer.sum().unweighted(), sharedInputs=True)
    )
    stats = (
        stats_img.reduceRegion(
            reducer=reducer,
            geometry=_window_rect(cfg),
            crs=crs,
            crsTransform=transform,
            maxPixels=max_pixels,
            tileScale=tile_scale,
            bestEffort=False,
        ).getInfo()
        or {}
    )

    n_raw = _stat_lookup(stats, "d", "count")
    n = int(n_raw) if n_raw else 0
    sum_d_raw = _stat_lookup(stats, "d", "sum")
    sum_d2_raw = _stat_lookup(stats, "d2", "sum")

    if n <= 0:
        n = 0
        sum_d = 0
        sum_d2 = 0
    else:
        sum_d = 0.0 if sum_d_raw is None else float(sum_d_raw)
        sum_d2 = 0.0 if sum_d2_raw is None else float(sum_d2_raw)

    res = cd_threshold(n, sum_d, sum_d2, k)

    # JRC masks: known = waterClass in {1,2,3} OR (masked waterClass & valid_obs>0)
    wc3 = wc.eq(3)
    known = wc.eq(1).Or(wc.eq(2)).Or(wc3).unmask(0).rename("m")
    masked_wc = wc.mask().Not().rename("m")
    has_obs = obs.gt(0).unmask(0).rename("m")
    known = known.Or(masked_wc.And(has_obs)).rename("m")
    permanent = wc3.unmask(0).rename("m")

    if res["status"] == "OK":
        threshold = float(res["threshold"])
        is_flood = diff.lt(threshold).And(permanent.eq(0))
        binary = ee.Image(0).where(is_flood.unmask(0).eq(1), 1)
        out_mask = both_valid.And(known.eq(1)).And(cmask)
        flood = binary.updateMask(out_mask)
    else:
        # NO_VALID_PIXELS: entirely masked image.
        flood = ee.Image(0).updateMask(ee.Image(0).eq(1))

    receipt = rio.save_raster(flood, "flood")

    result = {
        "status": res["status"],
        "n": int(n),
        "sum_d": sum_d,
        "sum_d2": sum_d2,
        "mean": res["mean"],
        "std": res["std"],
        "threshold": res["threshold"],
        "outputs": {"flood": receipt},
    }
    Path("result.json").write_text(
        json.dumps(result, allow_nan=False, default=str), encoding="utf-8"
    )
    print("DONE", cfg.get("task_id"), res["status"], n)


if __name__ == "__main__":
    main()
