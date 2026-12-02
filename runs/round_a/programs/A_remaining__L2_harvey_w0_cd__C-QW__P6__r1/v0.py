"""L2 change detection: flood = (VV_post - VV_pre) < mean - k * population std.

Pure threshold function `cd_threshold` is defined at module top level and performs
no GEE calls and no file/network I/O. The main flow (behind __main__) reads
task.json, obtains the verified inputs from runner_io_main.get_inputs(), runs one
reduceRegion over the full window for n / sum_d / sum_d2, feeds those actual GEE
results into cd_threshold, classifies the flood image with the returned threshold
and exports only `flood` via runner_io_main.save_raster.
"""
import json
import math
from pathlib import Path

import ee

import runner_io_main as rio


def cd_threshold(n, sum_d, sum_d2, k):
    """Pure change-detection threshold: mean minus k * population std of D.

    Accepts integer n >= 0, finite sums and finite k >= 0. For n > 0:
    mean = sum_d / n; var = sum_d2 / n - mean**2 (population, no sample
    correction); std = sqrt(max(var, 0)); threshold = mean - k * std.
    The threshold is not clipped to any histogram search interval.
    Returns exactly status, mean, std, threshold; NO_VALID_PIXELS carries nulls.
    """
    n = int(n)
    if n <= 0:
        return {"status": "NO_VALID_PIXELS", "mean": None, "std": None, "threshold": None}
    mean = float(sum_d) / float(n)
    var = float(sum_d2) / float(n) - mean * mean
    std = math.sqrt(max(var, 0.0))
    threshold = mean - float(k) * std
    return {"status": "OK", "mean": mean, "std": std, "threshold": threshold}


def window_region(cfg):
    """Axis-aligned window rectangle built from the frozen affine grid."""
    a, b, c, d, e, f = [float(v) for v in cfg["window_transform"]]
    w = int(cfg["width"])
    h = int(cfg["height"])
    xs = [c, c + a * w, c + b * h, c + a * w + b * h]
    ys = [f, f + d * w, f + e * h, f + d * w + e * h]
    return ee.Geometry.Rectangle([min(xs), min(ys), max(xs), max(ys)],
                                 proj=ee.Projection(cfg["crs"]), geodesic=False)


def reduction_args(cfg, geometry):
    """Prescribed reduction parameters (no scale)."""
    return {
        "geometry": geometry,
        "crs": cfg["crs"],
        "crsTransform": cfg["window_transform"],
        "maxPixels": int(cfg["max_pixels"]),
        "tileScale": int(cfg["tile_scale"]),
        "bestEffort": False,
    }


def main():
    cfg = json.loads(Path("task.json").read_text(encoding="utf-8"))

    # Must be the first Earth Engine related call: initializes the project and
    # verifies the county asset metadata.
    inputs = rio.get_inputs()
    county = inputs["county_mask"]          # b1: 1 inside county, masked outside
    wc = inputs["jrc_waterclass"]           # raw JRC/GSW1_4/YearlyHistory 2016 waterClass
    obs = inputs["jrc_valid_obs"]           # raw JRC/GSW1_4/Metadata valid_obs

    # Select only VV (already dB); preserve observation masks; double precision.
    pre = ee.Image(cfg["pre_id"]).select("VV").toDouble()
    post = ee.Image(cfg["post_id"]).select("VV").toDouble()
    diff = post.subtract(pre)  # D = post - pre, masked where either VV is masked

    # Statistics domain: county AND pre-valid AND post-valid (no JRC condition).
    region = window_region(cfg)
    stat_d = diff.updateMask(county).rename("d")
    stat_img = stat_d.addBands(stat_d.multiply(stat_d).rename("d2"))
    reducer = ee.Reducer.count().combine(ee.Reducer.sum(), sharedInputs=True).unweighted()
    raw = stat_img.reduceRegion(reducer=reducer, **reduction_args(cfg, region)).getInfo() or {}

    n_val = raw.get("d_count")
    n = int(n_val) if n_val is not None else 0
    sum_d_val = raw.get("d_sum")
    sum_d2_val = raw.get("d2_sum")
    if n > 0:
        sum_d = float(sum_d_val) if sum_d_val is not None else 0.0
        sum_d2 = float(sum_d2_val) if sum_d2_val is not None else 0.0
    else:
        n = 0
        sum_d = 0.0
        sum_d2 = 0.0

    # Pure function on the actual GEE reduction results.
    stats = cd_threshold(n, sum_d, sum_d2, cfg["k"])

    # JRC distinctions, all unmasked 0/1 helper images:
    # known = waterClass in {1,2,3} OR (waterClass masked AND valid_obs > 0)
    in123 = wc.eq(1).unmask(0).Or(wc.eq(2).unmask(0)).Or(wc.eq(3).unmask(0))
    wc_masked = wc.mask().Not().unmask(0)
    obs_pos = obs.gt(0).unmask(0)
    known = in123.Or(wc_masked.And(obs_pos)).unmask(0)
    # permanent water = waterClass == 3
    permanent = wc.eq(3).unmask(0)

    if stats["status"] == "OK":
        # 1 iff D < threshold (strict), permanent water forced to 0,
        # unknown (masked) where either VV missing, outside county or JRC unknown.
        cls = diff.lt(stats["threshold"]).And(permanent.Not())
        flood = cls.updateMask(county).updateMask(known)
    else:
        # n = 0: entirely masked county image.
        flood = ee.Image.constant(0).rename("flood").updateMask(ee.Image.constant(0))

    receipt = rio.save_raster(flood, "flood")

    ok = stats["status"] == "OK"
    result = {
        "status": stats["status"],
        "n": int(n),
        "sum_d": float(sum_d) if ok else 0,
        "sum_d2": float(sum_d2) if ok else 0,
        "mean": stats["mean"],
        "std": stats["std"],
        "threshold": stats["threshold"],
        "outputs": {"flood": receipt},
    }
    Path("result.json").write_text(json.dumps(result, allow_nan=False), encoding="utf-8")
    print("SOLUTION_DONE", result["status"], result["n"], result["threshold"])


if __name__ == "__main__":
    main()
