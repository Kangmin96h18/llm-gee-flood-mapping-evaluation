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

    pre_vv = ee.Image(cfg["pre_id"]).select("VV").toDouble()
    post_vv = ee.Image(cfg["post_id"]).select("VV").toDouble()

    both_valid = county.mask().gt(0).And(pre_vv.mask().gt(0)).And(post_vv.mask().gt(0))
    d_img = post_vv.subtract(pre_vv).toDouble().updateMask(both_valid).rename("d")
    d2_img = d_img.multiply(d_img).toDouble().rename("d2")

    stats_img = ee.Image.cat([
        d_img.rename("n"),
        d_img.rename("sum_d"),
        d2_img.rename("sum_d2"),
    ])

    reducer = (
        ee.Reducer.count().unweighted()
        .combine(ee.Reducer.sum().unweighted(), sharedInputs=False)
        .combine(ee.Reducer.sum().unweighted(), sharedInputs=False)
    )

    raw_stats = stats_img.reduceRegion(
        reducer=reducer,
        **reduction_args(cfg, region(cfg)),
    ).getInfo()

    n_val = int(raw_stats.get("n_count") or 0)
    if n_val == 0:
        sum_d_val = 0
        sum_d2_val = 0
    else:
        sum_d_val = float(raw_stats.get("sum_d_sum") or 0.0)
        sum_d2_val = float(raw_stats.get("sum_d2_sum") or 0.0)

    k_val = float(cfg.get("k", 1.5))
    status, mean_val, std_val, threshold_val = cd_threshold(n_val, sum_d_val, sum_d2_val, k_val)

    wc = inputs["jrc_waterclass"]
    obs = inputs["jrc_valid_obs"]
    jrc_known = (
        wc.eq(1).Or(wc.eq(2)).Or(wc.eq(3)).unmask(0)
        .Or(wc.mask().Not().And(obs.gt(0)).unmask(0))
    )
    permanent = wc.eq(3).unmask(0)

    if status == "OK" and threshold_val is not None:
        valid_mask = both_valid.And(jrc_known)
        is_flood = d_img.lt(threshold_val).And(permanent.Not())
        flood_img = (
            ee.Image(0)
            .where(is_flood, 1)
            .updateMask(valid_mask)
            .toUint8()
        )
    else:
        flood_img = ee.Image(0).updateMask(ee.Image(0)).toUint8()

    flood_receipt = rio.save_raster(flood_img, "flood")

    result = {
        "status": status,
        "n": int(n_val),
        "sum_d": 0 if n_val == 0 else float(sum_d_val),
        "sum_d2": 0 if n_val == 0 else float(sum_d2_val),
        "mean": mean_val,
        "std": std_val,
        "threshold": threshold_val,
        "outputs": {
            "flood": flood_receipt,
        },
    }

    Path("result.json").write_text(json.dumps(result, allow_nan=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
