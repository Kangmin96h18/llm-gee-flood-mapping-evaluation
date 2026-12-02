import math


def cd_threshold(n, sum_d, sum_d2, k):
    """Pure CD threshold calculation.

    Returns exactly: status, mean, std, threshold.
    For n == 0: NO_VALID_PIXELS and None for the three numeric outputs.
    """
    n_int = int(n)
    if n_int == 0:
        return "NO_VALID_PIXELS", None, None, None

    mean = float(sum_d) / float(n_int)
    var = float(sum_d2) / float(n_int) - mean * mean
    std = math.sqrt(max(var, 0.0))
    threshold = mean - float(k) * std
    return "OK", mean, std, threshold


def _stat_from_dict(values, band, stat):
    """Extract a reducer output while tolerating common GEE key naming."""
    if not values:
        return None

    candidate_keys = [
        f"{band}_{stat}",
        f"{band}_{stat}_0",
        f"{band}_{stat}_1",
    ]

    for key in candidate_keys:
        if key in values and values[key] is not None:
            return values[key]

    band_lower = band.lower()
    stat_lower = stat.lower()
    for key, value in values.items():
        if value is None:
            continue
        key_lower = str(key).lower()
        if band_lower in key_lower and stat_lower in key_lower:
            # Avoid picking diff_sq when looking for plain diff sum.
            if band == "diff" and ("sq" in key_lower or "2" in key_lower):
                continue
            return value

    return None


def _get_inputs_robust():
    import runner_io_main

    inputs = runner_io_main.get_inputs()
    if isinstance(inputs, dict):
        county_mask = (
            inputs.get("county_mask")
            if "county_mask" in inputs
            else inputs.get("county_asset")
        )
        jrc_waterclass = (
            inputs.get("jrc_waterclass")
            if "jrc_waterclass" in inputs
            else inputs.get("waterclass")
        )
        jrc_valid_obs = (
            inputs.get("jrc_valid_obs")
            if "jrc_valid_obs" in inputs
            else inputs.get("valid_obs")
        )
        if county_mask is None or jrc_waterclass is None or jrc_valid_obs is None:
            vals = list(inputs.values())
            if len(vals) >= 3:
                county_mask, jrc_waterclass, jrc_valid_obs = vals[0], vals[1], vals[2]
        return county_mask, jrc_waterclass, jrc_valid_obs

    county_mask, jrc_waterclass, jrc_valid_obs = inputs
    return county_mask, jrc_waterclass, jrc_valid_obs


def main():
    import json

    with open("task.json", "r", encoding="utf-8") as f:
        task = json.load(f)

    # This must occur before any other Earth Engine call.
    county_mask, jrc_waterclass, jrc_valid_obs = _get_inputs_robust()

    import ee

    pre = ee.Image(task["pre_id"]).select("VV").toDouble()
    post = ee.Image(task["post_id"]).select("VV").toDouble()
    d = post.subtract(pre).rename("diff")

    county_bool = county_mask.eq(1).unmask(0).gt(0)
    both_valid = pre.mask().multiply(post.mask()).gt(0)
    stats_mask = county_bool.multiply(both_valid).gt(0)

    stats_img = d.addBands(d.multiply(d).rename("diff_sq")).updateMask(stats_mask)

    transform = task["window_transform"]
    width = float(task["width"])
    height = float(task["height"])

    x0 = float(transform[2])
    y0 = float(transform[5])
    x1 = x0 + float(transform[0]) * width + float(transform[1]) * height
    y1 = y0 + float(transform[3]) * width + float(transform[4]) * height

    window_rect = ee.Geometry.Rectangle(
        [min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1)],
        proj=ee.Projection(task["crs"]),
        geodesic=False,
    )

    stats_reducer = ee.Reducer.count().combine(ee.Reducer.sum(), sharedInputs=True)

    stats = stats_img.reduceRegion(
        reducer=stats_reducer,
        geometry=window_rect,
        crs=task["crs"],
        crsTransform=task["window_transform"],
        maxPixels=int(task.get("max_pixels", 100000000)),
        tileScale=task.get("tile_scale", 4),
        bestEffort=False,
    ).getInfo() or {}

    count_value = _stat_from_dict(stats, "diff", "count")
    if count_value is None:
        count_value = _stat_from_dict(stats, "diff_sq", "count")

    sum_d_value = _stat_from_dict(stats, "diff", "sum")
    sum_d2_value = _stat_from_dict(stats, "diff_sq", "sum")

    n = int(round(float(count_value))) if count_value is not None else 0
    sum_d = float(sum_d_value) if sum_d_value is not None else 0.0
    sum_d2 = float(sum_d2_value) if sum_d2_value is not None else 0.0

    if n == 0:
        sum_d = 0.0
        sum_d2 = 0.0

    k = float(task.get("k", 1.5))
    status, mean, std, threshold = cd_threshold(n, sum_d, sum_d2, k)

    # JRC known = waterClass in {1,2,3}
    #          OR (waterClass masked AND valid_obs > 0).
    wc = jrc_waterclass
    vo = jrc_valid_obs

    wc_known = (
        wc.eq(1).unmask(0)
        .max(wc.eq(2).unmask(0))
        .max(wc.eq(3).unmask(0))
    )
    wc_masked = wc.mask().eq(0)
    known_from_valid_obs = wc_masked.multiply(vo.gt(0).unmask(0))
    known_bool = wc_known.max(known_from_valid_obs).gt(0)

    permanent_bool = wc.eq(3).unmask(0).gt(0)

    if status == "OK" and n > 0:
        base = d.lt(threshold).unmask(0)
        classified = base.where(permanent_bool, 0)

        known_domain = (
            county_bool
            .multiply(both_valid)
            .multiply(known_bool)
            .gt(0)
        )
        flood = classified.updateMask(known_domain).rename("flood").toByte()
    else:
        # NO_VALID_PIXELS: every county pixel is unknown.
        flood = (
            ee.Image.constant(0)
            .updateMask(ee.Image.constant(0))
            .rename("flood")
            .toByte()
        )

    receipt = runner_io_main.save_raster(flood, "flood")

    result = {
        "status": status,
        "n": int(n),
        "sum_d": 0 if n == 0 else sum_d,
        "sum_d2": 0 if n == 0 else sum_d2,
        "mean": mean,
        "std": std,
        "threshold": threshold,
        "outputs": {"flood": receipt},
    }

    with open("result.json", "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, allow_nan=False)
        f.write("\n")


if __name__ == "__main__":
    main()
