import json
import math
from pathlib import Path
import ee
import runner_io_s24 as rio


def cd_threshold(n, sum_d, sum_d2, k=1.5):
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
    var = sum_d2 / n - (mean ** 2)
    std = math.sqrt(max(var, 0.0))
    threshold = mean - k * std
    return {
        "status": "OK",
        "mean": float(mean),
        "std": float(std),
        "threshold": float(threshold),
    }


def window_region(cfg):
    tr = cfg["window_transform"]
    width = cfg["width"]
    height = cfg["height"]
    x0 = tr[2]
    y0 = tr[5]
    x1 = x0 + width * tr[0]
    y1 = y0 + height * tr[4]
    xmin, xmax = min(x0, x1), max(x0, x1)
    ymin, ymax = min(y0, y1), max(y0, y1)
    return ee.Geometry.Rectangle(
        [xmin, ymin, xmax, ymax],
        proj=ee.Projection(cfg["crs"]),
        geodesic=False,
    )


def main():
    cfg = json.loads(Path("task.json").read_text(encoding="utf-8"))
    inputs = rio.get_inputs()
    county = inputs["county_mask"]

    pre_vv = ee.Image(cfg["pre_id"]).select("VV").toDouble().updateMask(county)
    post_vv = ee.Image(cfg["post_id"]).select("VV").toDouble().updateMask(county)

    d = post_vv.subtract(pre_vv).toDouble().rename("d")
    d2 = d.multiply(d).toDouble().rename("d2")

    reducer = (
        ee.Reducer.count().unweighted()
        .combine(ee.Reducer.sum().unweighted(), sharedInputs=True)
    )
    raw_stats = (
        ee.Image.cat(d, d2)
        .reduceRegion(
            reducer=reducer,
            geometry=window_region(cfg),
            crs=cfg["crs"],
            crsTransform=cfg["window_transform"],
            maxPixels=int(cfg.get("max_pixels", 100000000)),
            tileScale=int(cfg.get("tile_scale", 4)),
            bestEffort=False,
        )
        .getInfo()
    )

    n = int(raw_stats.get("d_count") or 0)
    if n > 0:
        sum_d = float(raw_stats.get("d_sum") or 0.0)
        sum_d2 = float(raw_stats.get("d2_sum") or 0.0)
    else:
        sum_d = 0
        sum_d2 = 0

    k = float(cfg.get("k", 1.5))
    cd_res = cd_threshold(n, sum_d, sum_d2, k)

    status = cd_res["status"]
    mean = cd_res["mean"]
    std = cd_res["std"]
    threshold = cd_res["threshold"]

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
            d.lt(float(threshold))
            .And(permanent.Not())
            .updateMask(known)
            .rename("flood")
        )
    else:
        flood = ee.Image(0).updateMask(ee.Image(0)).rename("flood")

    flood_receipt = rio.save_raster(flood, "flood")
    outputs = {"flood": flood_receipt}

    result = {
        "status": status,
        "n": int(n),
        "sum_d": sum_d,
        "sum_d2": sum_d2,
        "mean": mean,
        "std": std,
        "threshold": threshold,
        "outputs": outputs,
    }
    Path("result.json").write_text(
        json.dumps(result, allow_nan=False, indent=2),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
