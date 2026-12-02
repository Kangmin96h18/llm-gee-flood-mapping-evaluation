import json
import math
from pathlib import Path
import ee
import runner_io_s24 as rio


def cd_threshold(n, sum_d, sum_d2, k):
    n = int(n)
    if n <= 0:
        return {
            "status": "NO_VALID_PIXELS",
            "mean": None,
            "std": None,
            "threshold": None,
        }
    sum_d = float(sum_d)
    sum_d2 = float(sum_d2)
    k = float(k)
    mean = sum_d / n
    var = sum_d2 / n - mean ** 2
    std = math.sqrt(max(var, 0.0))
    threshold = mean - k * std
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
        "maxPixels": cfg.get("max_pixels", 100000000),
        "tileScale": cfg.get("tile_scale", 4),
        "bestEffort": False,
    }


def main():
    cfg = json.loads(Path("task.json").read_text(encoding="utf-8"))
    inputs = rio.get_inputs()
    county = inputs["county_mask"]

    pre_vv = ee.Image(cfg["pre_id"]).select("VV").toDouble().updateMask(county)
    post_vv = ee.Image(cfg["post_id"]).select("VV").toDouble().updateMask(county)

    diff = post_vv.subtract(pre_vv).toDouble().rename("d")
    diff_sq = diff.multiply(diff).toDouble().rename("d2")

    reducer = ee.Reducer.count().combine(
        ee.Reducer.sum().unweighted(), sharedInputs=True
    )
    raw_stats = (
        ee.Image.cat(diff, diff_sq)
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

    wc = inputs["jrc_waterclass"]
    obs = inputs["jrc_valid_obs"]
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
            .rename("flood")
        )
    else:
        flood = ee.Image(0).updateMask(ee.Image(0)).rename("flood")

    flood_receipt = rio.save_raster(flood, "flood")
    outputs = {"flood": flood_receipt}

    result = {
        "status": stats["status"],
        "n": n,
        "sum_d": sum_d if n > 0 else 0,
        "sum_d2": sum_d2 if n > 0 else 0,
        "mean": stats["mean"],
        "std": stats["std"],
        "threshold": stats["threshold"],
        "outputs": outputs,
    }
    Path("result.json").write_text(
        json.dumps(result, allow_nan=False), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
