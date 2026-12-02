import json
import math
import ee
import runner_io_main


def cd_threshold(n, sum_d, sum_d2, k=1.5):
    if isinstance(n, bool) or not isinstance(n, int):
        if isinstance(n, float) and n.is_integer():
            n = int(n)
        else:
            raise ValueError("n must be an integer")
    if n < 0:
        raise ValueError("n must be >= 0")

    sum_d_f = float(sum_d)
    sum_d2_f = float(sum_d2)
    k_f = float(k)
    if not (math.isfinite(sum_d_f) and math.isfinite(sum_d2_f) and math.isfinite(k_f)):
        raise ValueError("sums and k must be finite")
    if k_f < 0.0:
        raise ValueError("k must be >= 0")

    if n == 0:
        return {
            "status": "NO_VALID_PIXELS",
            "mean": None,
            "std": None,
            "threshold": None,
        }

    mean = sum_d_f / n
    var = (sum_d2_f / n) - (mean ** 2)
    std = math.sqrt(max(var, 0.0))
    threshold = mean - (k_f * std)
    return {
        "status": "OK",
        "mean": float(mean),
        "std": float(std),
        "threshold": float(threshold),
    }


def main():
    with open("task.json", "r", encoding="utf-8") as f:
        task = json.load(f)

    inputs = runner_io_main.get_inputs()
    if isinstance(inputs, dict):
        county_mask = inputs["county_mask"]
        jrc_waterclass = inputs["jrc_waterclass"]
        jrc_valid_obs = inputs["jrc_valid_obs"]
    else:
        county_mask, jrc_waterclass, jrc_valid_obs = inputs

    crs = task["crs"]
    window_transform = task["window_transform"]
    width = int(task["width"])
    height = int(task["height"])
    pre_id = task["pre_id"]
    post_id = task["post_id"]
    max_pixels = int(task.get("max_pixels", 100000000))
    tile_scale = int(task.get("tile_scale", 4))
    k = float(task.get("k", 1.5))

    x0 = float(window_transform[2])
    x1 = x0 + float(window_transform[0]) * width
    y0 = float(window_transform[5])
    y1 = y0 + float(window_transform[4]) * height
    xmin, xmax = min(x0, x1), max(x0, x1)
    ymin, ymax = min(y0, y1), max(y0, y1)

    window_geom = ee.Geometry.Rectangle(
        [xmin, ymin, xmax, ymax],
        proj=ee.Projection(crs),
        geodesic=False,
    )

    pre_vv = ee.Image(pre_id).select("VV").toDouble()
    post_vv = ee.Image(post_id).select("VV").toDouble()
    d = post_vv.subtract(pre_vv).toDouble()

    stats_mask = county_mask.mask().And(pre_vv.mask()).And(post_vv.mask())
    d_masked = d.updateMask(stats_mask).rename("d")
    d2_masked = d_masked.multiply(d_masked).toDouble().rename("d2")

    reducer = ee.Reducer.count().combine(
        ee.Reducer.sum().unweighted(), sharedInputs=True
    )
    stats = (
        ee.Image.cat([d_masked, d2_masked])
        .reduceRegion(
            reducer=reducer,
            geometry=window_geom,
            crs=crs,
            crsTransform=window_transform,
            maxPixels=max_pixels,
            tileScale=tile_scale,
            bestEffort=False,
        )
        .getInfo()
    )

    raw_n = stats.get("d_count")
    n = int(raw_n) if raw_n is not None else 0
    if n == 0:
        sum_d = 0
        sum_d2 = 0
    else:
        sum_d = float(stats.get("d_sum", 0.0))
        sum_d2 = float(stats.get("d2_sum", 0.0))

    cd_res = cd_threshold(n, sum_d, sum_d2, k)
    if isinstance(cd_res, dict):
        status = cd_res["status"]
        mean = cd_res["mean"]
        std = cd_res["std"]
        threshold = cd_res["threshold"]
    else:
        status, mean, std, threshold = cd_res

    wc_mask = jrc_waterclass.mask()
    wc_unmasked = jrc_waterclass.unmask(-1)
    vo_unmasked = jrc_valid_obs.unmask(0)

    wc_in_123 = wc_unmasked.eq(1).Or(wc_unmasked.eq(2)).Or(wc_unmasked.eq(3))
    jrc_known = wc_in_123.Or(wc_mask.Not().And(vo_unmasked.gt(0)))
    perm_water = wc_unmasked.eq(3)

    if status == "OK" and n > 0 and threshold is not None:
        classified_mask = stats_mask.And(jrc_known)
        flood_val = ee.Image(0).where(
            d.unmask(0).lt(float(threshold)).And(perm_water.Not()), 1
        )
        flood_img = flood_val.updateMask(classified_mask).rename("flood")
    else:
        flood_img = ee.Image(0).updateMask(ee.Image(0)).rename("flood")

    flood_receipt = runner_io_main.save_raster(flood_img, "flood")

    result = {
        "status": status,
        "n": int(n),
        "sum_d": 0 if n == 0 else float(sum_d),
        "sum_d2": 0 if n == 0 else float(sum_d2),
        "mean": None if mean is None else float(mean),
        "std": None if std is None else float(std),
        "threshold": None if threshold is None else float(threshold),
        "outputs": {
            "flood": flood_receipt,
        },
    }

    with open("result.json", "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, allow_nan=False)


if __name__ == "__main__":
    main()
