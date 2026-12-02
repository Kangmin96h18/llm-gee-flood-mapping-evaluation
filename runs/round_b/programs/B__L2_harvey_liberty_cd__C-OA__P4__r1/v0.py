import json
import math
from pathlib import Path


def cd_threshold(n, sum_d, sum_d2, k):
    if n == 0:
        return {"status": "NO_VALID_PIXELS", "mean": None, "std": None, "threshold": None}
    mean = sum_d / n
    variance = sum_d2 / n - mean ** 2
    std = math.sqrt(max(variance, 0.0))
    return {"status": "OK", "mean": mean, "std": std, "threshold": mean - k * std}


def main():
    import runner_io_s24
    task = json.loads(Path("task.json").read_text(encoding="utf-8"))
    inputs = runner_io_s24.get_inputs()
    import ee

    crs = task["crs"]
    transform = task["window_transform"]
    width, height = task["width"], task["height"]
    # The transform is already window-relative; parent offsets are not added again.
    offsets = task["window_offsets_in_parent"]
    histogram = task["histogram"]
    threshold_range = task["threshold_range"]
    a, b, c, d, e, f = transform
    corners = [(a * x + b * y + c, d * x + e * y + f)
               for x, y in ((0, 0), (width, 0), (0, height), (width, height))]
    region = ee.Geometry.Rectangle(
        [min(x for x, y in corners), min(y for x, y in corners),
         max(x for x, y in corners), max(y for x, y in corners)],
        proj=ee.Projection(crs), geodesic=False)

    county = inputs["county_mask"]
    pre = ee.Image(task["pre_id"]).select("VV").toDouble()
    post = ee.Image(task["post_id"]).select("VV").toDouble()
    difference = post.subtract(pre).rename("d").updateMask(county)
    squared = difference.multiply(difference).rename("d2")
    reducer = ee.Reducer.count().unweighted().combine(
        reducer2=ee.Reducer.sum().unweighted(), sharedInputs=True)
    stats = difference.addBands(squared).reduceRegion(
        reducer=reducer, geometry=region, crs=crs, crsTransform=transform,
        maxPixels=task["max_pixels"], tileScale=task["tile_scale"],
        bestEffort=False).getInfo()
    n = int(stats.get("d_count") or 0)
    sum_d = float(stats.get("d_sum") or 0) if n else 0
    sum_d2 = float(stats.get("d2_sum") or 0) if n else 0
    answer = cd_threshold(n, sum_d, sum_d2, task["k"])

    if answer["status"] == "NO_VALID_PIXELS":
        flood = ee.Image.constant(0).updateMask(ee.Image.constant(0)).rename("flood")
    else:
        waterclass = inputs["jrc_waterclass"]
        wc = waterclass.unmask(0, sameFootprint=False)
        missing_class = waterclass.mask().unmask(0, sameFootprint=False).eq(0)
        observed = inputs["jrc_valid_obs"].unmask(0, sameFootprint=False).gt(0)
        known = (wc.eq(1).Or(wc.eq(2)).Or(wc.eq(3)).Or(missing_class.And(observed))
        flood = (difference.lt(answer["threshold"]).And(wc.neq(3))
                 .updateMask(known).updateMask(county).rename("flood"))

    receipt = runner_io_s24.save_raster(flood, "flood")
    result = {"status": answer["status"], "n": n, "sum_d": sum_d, "sum_d2": sum_d2,
              "mean": answer["mean"], "std": answer["std"],
              "threshold": answer["threshold"], "outputs": {"flood": receipt}}
    Path("result.json").write_text(json.dumps(result, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    main()
