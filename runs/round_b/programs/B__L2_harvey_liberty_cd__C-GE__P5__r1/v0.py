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
        [min(left, right), min(bottom, top), max(left, right), max(bottom, top)],
        proj=ee.Projection(cfg["crs"]),
        geodesic=False,
    )


def main():
    cfg = json.loads(Path("task.json").read_text(encoding="utf-8"))
    inputs = rio.get_inputs()
    county = inputs["county_mask"]

    pre = ee.Image(cfg["pre_id"]).select("VV").toDouble().updateMask(county)
    post = ee.Image(cfg["post_id"]).select("VV").toDouble().updateMask(county)

    diff = post.subtract(pre).toDouble().rename("d")
    diff2 = diff.multiply(diff).toDouble().rename("d2")

    reducer = ee.Reducer.count().combine(ee.Reducer.sum(), sharedInputs=True).unweighted()
    raw_stats = ee.Image.cat([diff, diff2]).reduceRegion(
        reducer=reducer,
        geometry=region(cfg),
        crs=cfg["crs"],
        crsTransform=cfg["window_transform"],
        maxPixels=int(cfg.get("max_pixels", 100000000)),
        tileScale=int(cfg.get("tile_scale", 4)),
        bestEffort=False,
    ).getInfo()

    raw_n = raw_stats.get("d_count") if raw_stats else None
    n = int(raw_n) if raw_n is not None else 0
    if n <= 0:
        n = 0
        sum_d = 0
        sum_d2 = 0
    else:
        sum_d = float(raw_stats["d_sum"])
        sum_d2 = float(raw_stats["d2_sum"])

    cd_res = cd_threshold(n, sum_d, sum_d2, float(cfg["k"]))

    wc, obs = inputs["jrc_waterclass"], inputs["jrc_valid_obs"]
    known = (
        wc.eq(1)
        .Or(wc.eq(2))
        .Or(wc.eq(3))
        .unmask(0)
        .Or(wc.mask().Not().And(obs.gt(0)).unmask(0))
    )
    permanent = wc.eq(3).unmask(0)

    if cd_res["status"] == "OK" and cd_res["threshold"] is not None:
        flood = (
            diff.lt(cd_res["threshold"])
            .And(permanent.Not())
            .updateMask(known)
            .rename("flood")
        )
    else:
        flood = diff.multiply(0).updateMask(ee.Image(0)).rename("flood")

    flood_receipt = rio.save_raster(flood, "flood")

    result = {
        "status": cd_res["status"],
        "n": int(n),
        "sum_d": 0 if n == 0 else float(sum_d),
        "sum_d2": 0 if n == 0 else float(sum_d2),
        "mean": cd_res["mean"],
        "std": cd_res["std"],
        "threshold": cd_res["threshold"],
        "outputs": {
            "flood": flood_receipt,
        },
    }
    Path("result.json").write_text(
        json.dumps(result, allow_nan=False, indent=2), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
