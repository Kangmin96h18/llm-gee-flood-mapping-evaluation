import json
import math
from pathlib import Path


def cd_threshold(n, sum_d, sum_d2, k):
    if n == 0:
        return {"status": "NO_VALID_PIXELS", "mean": None, "std": None, "threshold": None}
    mean = sum_d / n
    var = sum_d2 / n - mean ** 2
    std = math.sqrt(max(var, 0.0))
    return {"status": "OK", "mean": mean, "std": std, "threshold": mean - k * std}


def main():
    task = json.loads(Path("task.json").read_text(encoding="utf-8"))
    import runner_io_s24
    inputs = runner_io_s24.get_inputs()
    import ee

    crs = task["crs"]
    transform = task["window_transform"]
    width, height = task["width"], task["height"]
    # These are task parameters, but do not constrain CD validity or its threshold.
    histogram = task["histogram"]
    threshold_range = task["threshold_range"]
    offsets = task["window_offsets_in_parent"]
    a, b, c, d, e, f = transform
    corners = [(a*x + b*y + c, d*x + e*y + f)
               for x, y in ((0, 0), (width, 0), (0, height), (width, height))]
    rectangle = ee.Geometry.Rectangle(
        [min(p[0] for p in corners), min(p[1] for p in corners),
         max(p[0] for p in corners), max(p[1] for p in corners)],
        proj=ee.Projection(crs), geodesic=False)

    county = inputs["county_mask"]
    pre = ee.Image(task["pre_id"]).select("VV").toDouble()
    post = ee.Image(task["post_id"]).select("VV").toDouble()
    difference = post.subtract(pre).rename("d").updateMask(county)
    squared = difference.multiply(difference).rename("d2")
    reducer = ee.Reducer.count().combine(
        reducer2=ee.Reducer.sum().unweighted(), sharedInputs=True)
    stats = difference.addBands(squared).reduceRegion(
        reducer=reducer, geometry=rectangle, crs=crs,
        crsTransform=transform, maxPixels=task["max_pixels"],
        tileScale=task["tile_scale"], bestEffort=False).getInfo()
    n = int(stats.get("d_count") or 0)
    sum_d = float(stats["d_sum"]) if n else 0
    sum_d2 = float(stats["d2_sum"]) if n else 0
    computed = cd_threshold(n, sum_d, sum_d2, task["k"])

    if computed["status"] == "OK":
        wc = inputs["jrc_waterclass"]
        obs = inputs["jrc_valid_obs"]
        filled_wc = wc.unmask(0)
        known_class = filled_wc.gte(1).And(filled_wc.lte(3))
        missing_wc = wc.mask().unmask(0).eq(0)
        known = known_class.Or(missing_wc.And(obs.unmask(0).gt(0)))
        permanent = filled_wc.eq(3)
        flood = (difference.lt(computed["threshold"])
                 .And(permanent.Not()).updateMask(known).rename("flood"))
    else:
        flood = ee.Image.constant(0).updateMask(ee.Image.constant(0)).rename("flood")

    receipt = runner_io_s24.save_raster(flood, "flood")
    result = {"status": computed["status"], "n": n, "sum_d": sum_d,
              "sum_d2": sum_d2, "mean": computed["mean"],
              "std": computed["std"], "threshold": computed["threshold"],
              "outputs": {"flood": receipt}}
    Path("result.json").write_text(
        json.dumps(result, allow_nan=False, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8")


if __name__ == "__main__":
    main()
