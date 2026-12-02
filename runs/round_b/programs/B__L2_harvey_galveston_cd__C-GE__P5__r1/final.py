import json
import math
from pathlib import Path
import ee
import runner_io_s24 as rio


def cd_threshold(n, sum_d, sum_d2, k):
    n = int(n)
    if n <= 0:
        return "NO_VALID_PIXELS", None, None, None
    sum_d = float(sum_d)
    sum_d2 = float(sum_d2)
    k = float(k)
    mean = sum_d / n
    var = sum_d2 / n - mean ** 2
    std = math.sqrt(max(var, 0.0))
    threshold = mean - k * std
    return "OK", float(mean), float(std), float(threshold)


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

    d = post.subtract(pre).toDouble().rename("d")
    d2 = d.multiply(d).toDouble().rename("d2")

    reducer = (
        ee.Reducer.count()
        .combine(ee.Reducer.sum(), sharedInputs=True)
        .unweighted()
    )
    stats = (
        ee.Image.cat([d, d2])
        .reduceRegion(reducer=reducer, **reduction_args(cfg, region(cfg)))
        .getInfo()
    )

    n = int(stats.get("d_count") or 0)
    if n == 0:
        sum_d = 0
        sum_d2 = 0
    else:
        sum_d = float(stats["d_sum"])
        sum_d2 = float(stats["d2_sum"])

    k = float(cfg.get("k", 1.5))
    status, mean, std, threshold = cd_threshold(n, sum_d, sum_d2, k)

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

    if status == "OK" and threshold is not None:
        flood = (
            d.lt(threshold)
            .And(permanent.Not())
            .updateMask(known)
            .updateMask(d.mask())
            .updateMask(county)
        )
    else:
        flood = ee.Image(0).updateMask(ee.Image(0))

    outputs = {"flood": rio.save_raster(flood, "flood")}

    result = {
        "status": status,
        "n": n,
        "sum_d": sum_d,
        "sum_d2": sum_d2,
        "mean": mean,
        "std": std,
        "threshold": threshold,
        "outputs": outputs,
    }
    Path("result.json").write_text(
        json.dumps(result, allow_nan=False), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
