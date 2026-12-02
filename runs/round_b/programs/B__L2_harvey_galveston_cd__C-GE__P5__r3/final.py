import json
import math
from pathlib import Path
import ee
import numpy as np
import runner_io_s24 as rio


def cd_threshold(n, sum_d, sum_d2, k=1.5):
    if isinstance(n, (bool, np.bool_)) or not isinstance(n, (int, np.integer)) or int(n) < 0:
        raise ValueError("n must be a non-negative integer")
    n_int = int(n)
    sum_d_f = float(sum_d)
    sum_d2_f = float(sum_d2)
    k_f = float(k)
    if not (math.isfinite(sum_d_f) and math.isfinite(sum_d2_f) and math.isfinite(k_f)) or k_f < 0.0:
        raise ValueError("sum_d, sum_d2, and k must be finite with k >= 0")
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
    x0 = tr[2]
    x1 = tr[2] + width * tr[0]
    y0 = tr[5]
    y1 = tr[5] + height * tr[4]
    coords = [min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1)]
    return ee.Geometry.Rectangle(coords, proj=ee.Projection(cfg["crs"]), geodesic=False)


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

    pre = ee.Image(cfg["pre_id"]).select("VV").toDouble()
    post = ee.Image(cfg["post_id"]).select("VV").toDouble()

    d = post.subtract(pre).updateMask(county).rename("d")
    d2 = d.multiply(d).toDouble().rename("d2")

    reducer = (
        ee.Reducer.count().unweighted()
        .combine(ee.Reducer.sum().unweighted(), sharedInputs=True)
    )
    raw_stats = (
        ee.Image.cat([d, d2])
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
    cd_res = cd_threshold(n, sum_d, sum_d2, k)

    wc = inputs["jrc_waterclass"]
    obs = inputs["jrc_valid_obs"]
    known = (
        wc.eq(1).Or(wc.eq(2)).Or(wc.eq(3)).unmask(0)
        .Or(wc.mask().Not().And(obs.gt(0)).unmask(0))
    )
    permanent = wc.eq(3).unmask(0)

    if cd_res["status"] == "OK" and cd_res["threshold"] is not None:
        flood = (
            d.lt(cd_res["threshold"])
            .And(permanent.Not())
            .updateMask(known)
            .rename("flood")
        )
    else:
        flood = ee.Image(0).updateMask(ee.Image(0)).rename("flood")

    outputs = {"flood": rio.save_raster(flood, "flood")}

    result = {
        "status": cd_res["status"],
        "n": int(n),
        "sum_d": 0 if n == 0 else float(sum_d),
        "sum_d2": 0 if n == 0 else float(sum_d2),
        "mean": cd_res["mean"],
        "std": cd_res["std"],
        "threshold": cd_res["threshold"],
        "outputs": outputs,
    }
    Path("result.json").write_text(json.dumps(result, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    main()
