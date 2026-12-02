import json
import math


def cd_threshold(n, sum_d, sum_d2, k):
    """
    Pure change-detection threshold function.

    Returns:
        (status, mean, std, threshold)

    For n == 0:
        ("NO_VALID_PIXELS", None, None, None)

    For n > 0:
        ("OK", mean, population_std, mean - k * population_std)
    """
    n = int(n)

    if n <= 0:
        return "NO_VALID_PIXELS", None, None, None

    mean = float(sum_d) / float(n)
    variance = float(sum_d2) / float(n) - mean * mean
    std = math.sqrt(max(variance, 0.0))
    threshold = mean - float(k) * std

    return "OK", mean, std, threshold


def _read_task():
    with open("task.json", "r", encoding="utf-8") as f:
        return json.load(f)


def _resolve_inputs(inputs):
    """
    The helper may return a dict, a namedtuple-like object, or a plain tuple.
    Resolve it robustly to (county_mask, jrc_waterclass, jrc_valid_obs).
    """
    if isinstance(inputs, dict):
        return (
            inputs["county_mask"],
            inputs["jrc_waterclass"],
            inputs["jrc_valid_obs"],
        )

    if hasattr(inputs, "county_mask"):
        return (
            inputs.county_mask,
            inputs.jrc_waterclass,
            inputs.jrc_valid_obs,
        )

    county_mask, jrc_waterclass, jrc_valid_obs = inputs
    return county_mask, jrc_waterclass, jrc_valid_obs


def _window_rectangle_coords(transform, width, height):
    a, b, c, d, e, f = [float(v) for v in transform]

    xs = []
    ys = []
    for col, row in ((0, 0), (width, 0), (0, height), (width, height)):
        xs.append(a * col + b * row + c)
        ys.append(d * col + e * row + f)

    return [min(xs), min(ys), max(xs), max(ys)]


def _get_stat(stats, exact_names, predicate):
    for name in exact_names:
        if name in stats:
            value = stats[name]
            if value is not None:
                return value

    for key, value in stats.items():
        if value is not None and predicate(key):
            return value

    return None


def main():
    import runner_io_main

    task = _read_task()

    # Must be the first Earth Engine operation.
    raw_inputs = runner_io_main.get_inputs()
    county_mask, jrc_waterclass, jrc_valid_obs = _resolve_inputs(raw_inputs)

    import ee

    crs = task["crs"]
    transform = task["window_transform"]
    width = int(task["width"])
    height = int(task["height"])
    max_pixels = int(task.get("max_pixels", 100000000))
    tile_scale = int(task.get("tile_scale", 4))
    k = float(task["k"])

    pre = ee.Image(task["pre_id"]).select("VV").toDouble()
    post = ee.Image(task["post_id"]).select("VV").toDouble()

    d = post.subtract(pre).rename("d")
    d2 = d.multiply(d).rename("d2")

    county_bool = county_mask.unmask(0).eq(1)

    # Statistics domain: county AND pre-valid AND post-valid.
    stats_domain = county_bool.And(pre.mask()).And(post.mask())

    stats_image = ee.Image.cat([d, d2]).updateMask(stats_domain)

    coords = _window_rectangle_coords(transform, width, height)
    window_geometry = ee.Geometry.Rectangle(
        coords,
        proj=ee.Projection(crs),
        geodesic=False,
    )

    reducer = ee.Reducer.count().combine(
        ee.Reducer.sum(),
        sharedInputs=True,
    )

    stats = stats_image.reduceRegion(
        reducer=reducer,
        geometry=window_geometry,
        crs=crs,
        crsTransform=transform,
        maxPixels=max_pixels,
        tileScale=tile_scale,
        bestEffort=False,
    ).getInfo()

    raw_n = _get_stat(
        stats,
        ["d_count", "d2_count", "count"],
        lambda key: "count" in key,
    )
    raw_sum_d = _get_stat(
        stats,
        ["d_sum", "sum_d"],
        lambda key: key.endswith("_sum") and "d2" not in key,
    )
    raw_sum_d2 = _get_stat(
        stats,
        ["d2_sum", "sum_d2"],
        lambda key: key.endswith("_sum") and "d2" in key,
    )

    n = 0 if raw_n is None else int(raw_n)

    if n == 0:
        sum_d = 0.0
        sum_d2 = 0.0
    else:
        sum_d = float(raw_sum_d)
        sum_d2 = float(raw_sum_d2)

    status, mean, std, threshold = cd_threshold(n, sum_d, sum_d2, k)

    # JRC interpretation.
    wc = jrc_waterclass
    vo = jrc_valid_obs

    wc_unmasked = wc.unmask(-1)
    wc_is_masked = wc.mask().eq(0)

    known_by_waterclass = (
        wc_unmasked.eq(1)
        .Or(wc_unmasked.eq(2))
        .Or(wc_unmasked.eq(3))
    )
    known_by_valid_obs = wc_is_masked.And(vo.unmask(0).gt(0))
    jrc_known = known_by_waterclass.Or(known_by_valid_obs)

    permanent_water = wc_unmasked.eq(3)

    if status == "OK":
        flood_value = d.lt(ee.Number(threshold)).And(permanent_water.Not())
        classified = (
            county_bool
            .And(pre.mask())
            .And(post.mask())
            .And(jrc_known)
        )
        flood_image = (
            flood_value
            .toUint8()
            .updateMask(classified)
            .rename("flood")
        )
    else:
        # NO_VALID_PIXELS: export an entirely masked image.
        flood_image = (
            ee.Image.constant(0)
            .toUint8()
            .updateMask(ee.Image.constant(0))
            .rename("flood")
        )

    receipt = runner_io_main.save_raster(flood_image, "flood")

    result = {
        "status": status,
        "n": int(n),
        "sum_d": float(sum_d) if n > 0 else 0,
        "sum_d2": float(sum_d2) if n > 0 else 0,
        "mean": mean,
        "std": std,
        "threshold": threshold,
        "outputs": {
            "flood": receipt,
        },
    }

    with open("result.json", "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, allow_nan=False)


if __name__ == "__main__":
    main()
