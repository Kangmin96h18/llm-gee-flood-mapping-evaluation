import json
import math
from pathlib import Path
import ee
import runner_io_s24 as rio


def cd_threshold(n, sum_d, sum_d2, k):
    n = int(n)
    if n <= 0:
        return "NO_VALID_PIXELS", None, None, None
    mean = float(sum_d) / n
    var = float(sum_d2) / n - mean ** 2
    std = math.sqrt(max(var, 0.0))
    threshold = mean - float(k) * std
    return "OK", float(mean), float(std), float(threshold)


def region(cfg):
    tr = cfg["window_transform"]
    w = cfg["width"]
    h = cfg["height"]
    left = tr[2]
    top = tr[5]
    right = left + w * tr[0]
    bottom = top + h * tr[4]
    return ee.Geometry.Rectangle(
        [min(left, right), min(bottom, top), max(left, right), max(bottom, top)],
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

    pre = ee.Image(cfg["pre_id"]).select("VV").toDouble()
    post = ee.Image(cfg["post_id"]).select("VV").toDouble()

    d = post.subtract(pre).toDouble().updateMask(county)
    d2 = d.multiply(d).toDouble()

    stats_img = ee.Image.cat(d.rename("d"), d2.rename("d2"))
    reducer = ee.Reducer.count().combine(ee.Reducer.sum().unweighted(), sharedInputs=True)
    raw = stats_img.reduceRegion(reducer=reducer, **reduction_args(cfg, region(cfg))).getInfo()

    n = int(raw.get("d_count") or 0)
    if n > 0:
        sum_d = float(raw.get("d_sum") or 0.0)
        sum_d2 = float(raw.get("d2_sum") or 0.0)
    else:
        sum_d = 0
        sum_d2 = 0

    status, mean, std, threshold = cd_threshold(n, sum_d, sum_d2, float(cfg.get("k", 1.5)))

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
        flood = d.lt(threshold).And(permanent.Not()).updateMask(known)
    else:
        flood = county.multiply(0).updateMask(ee.Image(0))

    outputs = {"flood": rio.save_raster(flood, "flood")}

    result = {
        "status": status,
        "n": int(n),
        "sum_d": sum_d if n > 0 else 0,
        "sum_d2": sum_d2 if n > 0 else 0,
        "mean": mean,
        "std": std,
        "threshold": threshold,
        "outputs": outputs,
    }
    Path("result.json").write_text(json.dumps(result, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    main()
