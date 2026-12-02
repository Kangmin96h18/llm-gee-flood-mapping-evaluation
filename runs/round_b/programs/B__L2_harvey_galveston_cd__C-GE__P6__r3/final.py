import json
import math
import numbers
from pathlib import Path
import ee
import runner_io_s24 as rio


def cd_threshold(n, sum_d, sum_d2, k):
    if isinstance(n, bool) or not isinstance(n, numbers.Integral) or n < 0:
        raise ValueError("n must be a non-negative integer")
    n_int = int(n)
    if isinstance(sum_d, bool) or isinstance(sum_d2, bool) or isinstance(k, bool):
        raise ValueError("sum_d, sum_d2, and k must be numbers")
    sum_d_f = float(sum_d)
    sum_d2_f = float(sum_d2)
    k_f = float(k)
    if not (math.isfinite(sum_d_f) and math.isfinite(sum_d2_f) and math.isfinite(k_f)) or k_f < 0.0:
        raise ValueError("sum_d, sum_d2, and k >= 0 must be finite")
    if n_int == 0:
        return {
            "status": "NO_VALID_PIXELS",
            "mean": None,
            "std": None,
            "threshold": None,
        }
    mean = sum_d_f / n_int
    var = sum_d2_f / n_int - mean ** 2
    std = math.sqrt(max(var, 0.0))
    threshold = mean - k_f * std
    return {
        "status": "OK",
        "mean": float(mean),
        "std": float(std),
        "threshold": float(threshold),
    }


def region(cfg):
    tr = cfg["window_transform"]
    width = cfg["width"]
    height = cfg["height"]
    left = tr[2]
    top = tr[5]
    right = left + width * tr[0]
    bottom = top + height * tr[4]
    return ee.Geometry.Rectangle(
        [left, bottom, right, top],
        proj=ee.Projection(cfg["crs"]),
        geodesic=False,
    )


def reduction_args(cfg, geometry):
    return {
        "geometry": geometry,
        "crs": cfg["crs"],
        "crsTransform": cfg["window_transform"],
        "maxPixels": int(cfg.get("max_pixels", 100000000)),
        "tileScale": int(cfg.get("tile_scale", 4)),
        "bestEffort": False,
    }


def main():
    cfg = json.loads(Path("task.json").read_text(encoding="utf-8"))
    inputs = rio.get_inputs()
    county = inputs["county_mask"]

    pre = ee.Image(cfg["pre_id"]).select("VV").toDouble().updateMask(county)
    post = ee.Image(cfg["post_id"]).select("VV").toDouble().updateMask(county)
    diff = post.subtract(pre).toDouble().rename("d")
    diff2 = diff.multiply(diff).toDouble().rename("d2")

    reducer = ee.Reducer.count().unweighted().combine(
        ee.Reducer.sum().unweighted(), sharedInputs=True
    )
    raw_stats = (
        ee.Image.cat(diff, diff2)
        .reduceRegion(reducer=reducer, **reduction_args(cfg, region(cfg)))
        .getInfo()
    )

    n = int(raw_stats.get("d_count") or 0)
    if n == 0:
        sum_d = 0
        sum_d2 = 0
    else:
        sum_d = float(raw_stats.get("d_sum") or 0.0)
        sum_d2 = float(raw_stats.get("d2_sum") or 0.0)

    k = float(cfg["k"])
    stats = cd_threshold(n, sum_d, sum_d2, k)

    wc, obs = inputs["jrc_waterclass"], inputs["jrc_valid_obs"]
    known = (
        wc.eq(1)
        .Or(wc.eq(2))
        .Or(wc.eq(3))
        .unmask(0)
        .Or(wc.mask().Not().And(obs.gt(0)).unmask(0))
    )
    permanent = wc.eq(3).unmask(0)

    if stats["status"] == "OK" and stats["threshold"] is not None:
        flood = (
            diff.lt(stats["threshold"])
            .And(permanent.Not())
            .updateMask(known)
            .updateMask(county)
        )
    else:
        flood = diff.multiply(0).updateMask(ee.Image(0))

    outputs = {"flood": rio.save_raster(flood, "flood")}
    result = {
        "status": stats["status"],
        "n": int(n),
        "sum_d": 0 if n == 0 else float(sum_d),
        "sum_d2": 0 if n == 0 else float(sum_d2),
        "mean": stats["mean"],
        "std": stats["std"],
        "threshold": stats["threshold"],
        "outputs": outputs,
    }
    Path("result.json").write_text(
        json.dumps(result, allow_nan=False, indent=2), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
