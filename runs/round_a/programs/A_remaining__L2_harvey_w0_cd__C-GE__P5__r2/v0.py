import json
import math
from pathlib import Path
import ee
import runner_io_main as rio


def cd_threshold(n, sum_d, sum_d2, k):
    if (
        isinstance(n, bool)
        or not isinstance(n, int)
        or n < 0
        or isinstance(sum_d, bool)
        or not isinstance(sum_d, (int, float))
        or not math.isfinite(sum_d)
        or isinstance(sum_d2, bool)
        or not isinstance(sum_d2, (int, float))
        or not math.isfinite(sum_d2)
        or isinstance(k, bool)
        or not isinstance(k, (int, float))
        or not math.isfinite(k)
        or k < 0
    ):
        raise ValueError("Invalid statistics inputs")
    if n == 0:
        return {
            "status": "NO_VALID_PIXELS",
            "mean": None,
            "std": None,
            "threshold": None,
        }
    mean = float(sum_d) / n
    var = float(sum_d2) / n - mean ** 2
    std = math.sqrt(max(var, 0.0))
    threshold = mean - float(k) * std
    return {
        "status": "OK",
        "mean": mean,
        "std": std,
        "threshold": threshold,
    }


def window_rectangle(cfg):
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


def main():
    cfg = json.loads(Path("task.json").read_text(encoding="utf-8"))
    inputs = rio.get_inputs()
    county = inputs["county_mask"]

    pre = ee.Image(cfg["pre_id"]).select("VV").toDouble()
    post = ee.Image(cfg["post_id"]).select("VV").toDouble()
    both_valid = pre.mask().And(post.mask())
    valid_domain = county.mask().And(both_valid)

    d = post.subtract(pre).rename("D").updateMask(valid_domain)
    d2 = d.multiply(d).rename("D2")

    reducer = (
        ee.Reducer.count()
        .combine(ee.Reducer.sum(), sharedInputs=True)
        .unweighted()
    )
    raw_stats = (
        d.addBands(d2)
        .reduceRegion(
            reducer=reducer,
            geometry=window_rectangle(cfg),
            crs=cfg["crs"],
            crsTransform=cfg["window_transform"],
            maxPixels=cfg["max_pixels"],
            tileScale=cfg["tile_scale"],
            bestEffort=False,
        )
        .getInfo()
    )

    raw_n = raw_stats.get("D_count")
    n = int(raw_n) if raw_n is not None else 0
    if n == 0:
        sum_d = 0
        sum_d2 = 0
    else:
        raw_sum_d = raw_stats.get("D_sum")
        raw_sum_d2 = raw_stats.get("D2_sum")
        sum_d = float(raw_sum_d) if raw_sum_d is not None else 0.0
        sum_d2 = float(raw_sum_d2) if raw_sum_d2 is not None else 0.0

    stats_res = cd_threshold(n, sum_d, sum_d2, float(cfg["k"]))
    threshold = stats_res["threshold"]

    wc = inputs["jrc_waterclass"]
    obs = inputs["jrc_valid_obs"]
    jrc_known = (
        wc.eq(1)
        .Or(wc.eq(2))
        .Or(wc.eq(3))
        .unmask(0)
        .Or(wc.mask().Not().And(obs.gt(0).unmask(0)))
    )
    permanent = wc.eq(3).unmask(0)

    if stats_res["status"] == "OK" and threshold is not None:
        flood = (
            d.lt(threshold)
            .And(permanent.Not())
            .updateMask(valid_domain.And(jrc_known))
        )
    else:
        flood = ee.Image(0).updateMask(ee.Image(0))

    flood_receipt = rio.save_raster(flood, "flood")
    status = stats_res["status"]
    if status == "OK" and flood_receipt.get("status") != "completed":
        raise RuntimeError("Flood export did not complete")

    result = {
        "status": status,
        "n": int(n),
        "sum_d": 0 if n == 0 else sum_d,
        "sum_d2": 0 if n == 0 else sum_d2,
        "mean": stats_res["mean"],
        "std": stats_res["std"],
        "threshold": threshold,
        "outputs": {
            "flood": flood_receipt,
        },
    }
    Path("result.json").write_text(
        json.dumps(result, allow_nan=False, indent=2),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
