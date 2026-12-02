import json
import math
import numpy as np


def cd_threshold(n, sum_d, sum_d2, k):
    if isinstance(n, bool) or not isinstance(n, (int, np.integer)):
        raise ValueError("n must be an integer")
    n_int = int(n)
    if n_int < 0:
        raise ValueError("n must be non-negative")

    for name, val in (("sum_d", sum_d), ("sum_d2", sum_d2), ("k", k)):
        if isinstance(val, bool) or not isinstance(val, (int, float, np.number)):
            raise ValueError(f"{name} must be a finite number")
        if not math.isfinite(float(val)):
            raise ValueError(f"{name} must be finite")

    k_float = float(k)
    if k_float < 0.0:
        raise ValueError("k must be non-negative")

    if n_int == 0:
        return {
            "status": "NO_VALID_PIXELS",
            "mean": None,
            "std": None,
            "threshold": None,
        }

    sum_d_float = float(sum_d)
    sum_d2_float = float(sum_d2)

    mean = sum_d_float / n_int
    var = sum_d2_float / n_int - mean ** 2
    std = math.sqrt(max(var, 0.0))
    threshold = mean - k_float * std

    return {
        "status": "OK",
        "mean": float(mean),
        "std": float(std),
        "threshold": float(threshold),
    }


def main():
    with open("task.json", "r", encoding="utf-8") as f:
        task = json.load(f)

    crs = task["crs"]
    window_transform = task["window_transform"]
    width = int(task["width"])
    height = int(task["height"])
    _window_offsets = task.get("window_offsets_in_parent")
    pre_id = task["pre_id"]
    post_id = task["post_id"]
    _histogram_cfg = task.get("histogram")
    _threshold_range = task.get("threshold_range")
    max_pixels = int(task.get("max_pixels", 100000000))
    tile_scale = int(task.get("tile_scale", 4))
    _county_asset_id = task.get("county_asset_id")
    _county_asset_band = task.get("county_asset_band")
    k = float(task.get("k", 1.5))

    import runner_io_main
    import ee

    inputs = runner_io_main.get_inputs()
    if isinstance(inputs, dict):
        county_mask = inputs["county_mask"]
        jrc_waterclass = inputs["jrc_waterclass"]
        jrc_valid_obs = inputs["jrc_valid_obs"]
    else:
        county_mask, jrc_waterclass, jrc_valid_obs = inputs

    a, b, c, d_tr, e, f_tr = [float(x) for x in window_transform]
    x0 = c
    x1 = c + a * width
    y0 = f_tr
    y1 = f_tr + e * height
    coords = [min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1)]
    window_rect = ee.Geometry.Rectangle(
        coords, proj=ee.Projection(crs), geodesic=False
    )

    pre_vv = ee.Image(pre_id).select("VV")
    post_vv = ee.Image(post_id).select("VV")

    county_valid = county_mask.mask()
    both_valid = pre_vv.mask().And(post_vv.mask())
    stats_mask = county_valid.And(both_valid)

    d_img = post_vv.toDouble().subtract(pre_vv.toDouble())
    d_stats = d_img.updateMask(stats_mask)
    d2_stats = d_stats.multiply(d_stats)

    stats_image = ee.Image.cat([
        d_stats.rename("d"),
        d2_stats.rename("d2"),
    ])
    reducer = ee.Reducer.count().unweighted().combine(
        ee.Reducer.sum().unweighted(), sharedInputs=True
    )

    raw_stats = stats_image.reduceRegion(
        reducer=reducer,
        geometry=window_rect,
        crs=crs,
        crsTransform=window_transform,
        maxPixels=max_pixels,
        tileScale=tile_scale,
        bestEffort=False,
    ).getInfo()

    raw_n = raw_stats.get("d_count", 0)
    n = int(round(float(raw_n))) if raw_n is not None else 0

    if n == 0:
        sum_d_val = 0
        sum_d2_val = 0
    else:
        raw_sum_d = raw_stats.get("d_sum", 0.0)
        raw_sum_d2 = raw_stats.get("d2_sum", 0.0)
        sum_d_val = float(raw_sum_d) if raw_sum_d is not None else 0.0
        sum_d2_val = float(raw_sum_d2) if raw_sum_d2 is not None else 0.0

    cd_res = cd_threshold(n, sum_d_val, sum_d2_val, k)
    status = cd_res["status"]
    mean_val = cd_res["mean"]
    std_val = cd_res["std"]
    threshold_val = cd_res["threshold"]

    if status == "OK" and n > 0:
        wc_fill = jrc_waterclass.unmask(-1)
        vo_fill = jrc_valid_obs.unmask(0)
        wc_in_123 = wc_fill.eq(1).Or(wc_fill.eq(2)).Or(wc_fill.eq(3))
        wc_masked_and_vo = wc_fill.eq(-1).And(vo_fill.gt(0))
        jrc_known = wc_in_123.Or(wc_masked_and_vo)
        perm_water = wc_fill.eq(3)

        valid_class_mask = county_valid.And(both_valid).And(jrc_known)
        flood_img = (
            d_img.lt(float(threshold_val))
            .And(perm_water.Not())
            .updateMask(valid_class_mask)
            .rename("flood")
        )
    else:
        flood_img = ee.Image(0).updateMask(ee.Image(0)).rename("flood")

    flood_receipt = runner_io_main.save_raster(flood_img, "flood")

    result = {
        "status": status,
        "n": int(n),
        "sum_d": 0 if n == 0 else float(sum_d_val),
        "sum_d2": 0 if n == 0 else float(sum_d2_val),
        "mean": None if mean_val is None else float(mean_val),
        "std": None if std_val is None else float(std_val),
        "threshold": None if threshold_val is None else float(threshold_val),
        "outputs": {
            "flood": flood_receipt,
        },
    }

    with open("result.json", "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, allow_nan=False)


if __name__ == "__main__":
    main()
