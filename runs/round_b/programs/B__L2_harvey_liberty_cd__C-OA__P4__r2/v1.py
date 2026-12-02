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
    import runner_io_s24

    task = json.loads(Path("task.json").read_text(encoding="utf-8"))
    inputs = runner_io_s24.get_inputs()
    import ee

    crs = task["crs"]
    transform = task["window_transform"]
    width, height = task["width"], task["height"]
    a, b, c, d, e, f = transform
    corners = [(a * x + b * y + c, d * x + e * y + f)
               for x, y in ((0, 0), (width, 0), (0, height), (width, height))]
    rectangle = ee.Geometry.Rectangle(
        [min(p[0] for p in corners), min(p[1] for p in corners),
         max(p[0] for p in corners), max(p[1] for p in corners)],
        proj=ee.Projection(crs), geodesic=False)
    county = inputs["county_mask"]
    pre = ee.Image(task["pre_id"]).select("VV").toDouble()
    post = ee.Image(task["post_id"]).select("VV").toDouble()
    difference = post.subtract(pre).rename("d").updateMask(county)
    stats_image = difference.rename("n").addBands(difference.rename("sum_d")).addBands(
        difference.multiply(difference).rename("sum_d2"))
    reducer = (ee.Reducer.count().unweighted().setOutputs(["n"])
               .combine(ee.Reducer.sum().unweighted().setOutputs(["sum_d"]), sharedInputs=False)
               .combine(ee.Reducer.sum().unweighted().setOutputs(["sum_d2"]), sharedInputs=False))
    stats = stats_image.reduceRegion(
        reducer=reducer, geometry=rectangle, crs=crs, crsTransform=transform,
        maxPixels=task["max_pixels"], tileScale=task["tile_scale"],
        bestEffort=False).getInfo()
    n = int(stats.get("n") or 0)
    sum_d = float(stats.get("sum_d") or 0.0) if n else 0
    sum_d2 = float(stats.get("sum_d2") or 0.0) if n else 0
    calculated = cd_threshold(n, sum_d, sum_d2, task["k"])

    if calculated["status"] == "OK":
        water_class = inputs["jrc_waterclass"]
        wc = water_class.unmask(0, False)
        observed = inputs["jrc_valid_obs"].unmask(0, False).gt(0)
        known = (wc.eq(1).Or(wc.eq(2)).Or(wc.eq(3))
                 .Or(water_class.mask().unmask(0, False).eq(0).And(observed)))
        permanent = wc.eq(3)
        flood = (difference.lt(calculated["threshold"]).And(permanent.Not())
                 .updateMask(known).rename("flood"))
    else:
        flood = ee.Image.constant(0).updateMask(ee.Image.constant(0)).rename("flood")
    receipt = runner_io_s24.save_raster(flood, "flood")
    result = {"status": calculated["status"], "n": n, "sum_d": sum_d,
              "sum_d2": sum_d2, "mean": calculated["mean"],
              "std": calculated["std"], "threshold": calculated["threshold"],
              "outputs": {"flood": receipt}}
    Path("result.json").write_text(json.dumps(result, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    main()
