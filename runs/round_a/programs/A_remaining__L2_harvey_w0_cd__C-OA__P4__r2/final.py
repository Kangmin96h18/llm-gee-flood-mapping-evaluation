import json
import math


def cd_threshold(n, sum_d, sum_d2, k):
    if n == 0:
        return {"status": "NO_VALID_PIXELS", "mean": None, "std": None, "threshold": None}
    mean = sum_d / n
    var = sum_d2 / n - mean ** 2
    std = math.sqrt(max(var, 0.0))
    return {"status": "OK", "mean": mean, "std": std, "threshold": mean - k * std}


def main():
    import runner_io_main
    import ee

    with open("task.json", "r", encoding="utf-8") as f:
        task = json.load(f)
    inputs = runner_io_main.get_inputs()
    county = inputs["county_mask"]
    wc = inputs["jrc_waterclass"]
    obs = inputs["jrc_valid_obs"]

    transform = task["window_transform"]
    a, b, c, d, e, f = transform
    w, h = task["width"], task["height"]
    corners = [(c + a*x + b*y, f + d*x + e*y) for x, y in [(0, 0), (w, 0), (0, h), (w, h)]]
    rectangle = ee.Geometry.Rectangle(
        [min(x for x, y in corners), min(y for x, y in corners),
         max(x for x, y in corners), max(y for x, y in corners)],
        proj=ee.Projection(task["crs"]), geodesic=False)
    pre = ee.Image(task["pre_id"]).select("VV").toDouble()
    post = ee.Image(task["post_id"]).select("VV").toDouble()
    difference = post.subtract(pre).rename("d").updateMask(county)
    statistics_image = difference.addBands(difference.multiply(difference).rename("d2"))
    reducer = ee.Reducer.sum().unweighted().combine(ee.Reducer.count(), sharedInputs=True)
    stats = statistics_image.reduceRegion(
        reducer=reducer, geometry=rectangle, crs=task["crs"],
        crsTransform=transform, maxPixels=task["max_pixels"],
        tileScale=task["tile_scale"], bestEffort=False).getInfo()
    n = int(stats.get("d_count") or 0)
    sum_d = float(stats["d_sum"]) if n else 0
    sum_d2 = float(stats["d2_sum"]) if n else 0
    result = cd_threshold(n, sum_d, sum_d2, task["k"])

    if result["status"] == "OK":
        wc_filled = wc.unmask(0, False)
        wc_missing = wc.mask().unmask(0, False).eq(0)
        known = wc_filled.gte(1).And(wc_filled.lte(3)).Or(
            wc_missing.And(obs.unmask(0, False).gt(0)))
        permanent = wc_filled.eq(3)
        flood = difference.lt(result["threshold"]).where(permanent, 0).updateMask(known)
    else:
        flood = ee.Image.constant(0).updateMask(ee.Image.constant(0))
    flood = flood.updateMask(county).rename("flood").toUint8()
    receipt = runner_io_main.save_raster(flood, "flood")
    result.update({"n": n, "sum_d": sum_d, "sum_d2": sum_d2,
                   "outputs": {"flood": receipt}})
    with open("result.json", "w", encoding="utf-8") as output:
        json.dump(result, output, ensure_ascii=False, allow_nan=False, indent=2)


if __name__ == "__main__":
    main()
