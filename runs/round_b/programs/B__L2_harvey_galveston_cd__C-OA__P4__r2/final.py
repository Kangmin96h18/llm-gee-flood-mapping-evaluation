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
    import ee

    task = json.loads(Path("task.json").read_text(encoding="utf-8"))
    inputs = runner_io_s24.get_inputs()
    county = inputs["county_mask"]
    waterclass = inputs["jrc_waterclass"]
    valid_obs = inputs["jrc_valid_obs"]
    crs = task["crs"]
    transform = task["window_transform"]
    width, height = task["width"], task["height"]
    offsets = task["window_offsets_in_parent"]
    histogram = task["histogram"]
    threshold_range = task["threshold_range"]
    a, b, c, d, e, f = transform
    corners = [(c + a*x + b*y, f + d*x + e*y)
               for x, y in ((0, 0), (width, 0), (0, height), (width, height))]
    rectangle = ee.Geometry.Rectangle(
        [min(p[0] for p in corners), min(p[1] for p in corners),
         max(p[0] for p in corners), max(p[1] for p in corners)],
        proj=ee.Projection(crs), geodesic=False)
    pre = ee.Image(task["pre_id"]).select("VV").toDouble()
    post = ee.Image(task["post_id"]).select("VV").toDouble()
    difference = post.subtract(pre).rename("d").updateMask(county)
    moments = difference.addBands(difference.multiply(difference).rename("d2"))
    reducer = ee.Reducer.count().unweighted().combine(
        reducer2=ee.Reducer.sum().unweighted(), sharedInputs=True)
    stats = moments.reduceRegion(
        reducer=reducer, geometry=rectangle, crs=crs,
        crsTransform=transform, maxPixels=task["max_pixels"],
        tileScale=task["tile_scale"], bestEffort=False).getInfo()
    n = int(stats.get("d_count") or 0)
    sum_d = float(stats["d_sum"]) if n else 0
    sum_d2 = float(stats["d2_sum"]) if n else 0
    calculated = cd_threshold(n, sum_d, sum_d2, task["k"])
    if calculated["status"] == "OK":
        wc = waterclass.unmask(0, sameFootprint=False)
        wc_missing = waterclass.mask().unmask(0, sameFootprint=False).eq(0)
        observations = valid_obs.unmask(0, sameFootprint=False).gt(0)
        known = wc.gte(1).And(wc.lte(3)).Or(wc_missing.And(observations))
        permanent = wc.eq(3)
        flood = (difference.lt(calculated["threshold"]).And(permanent.Not())
                 .updateMask(known).updateMask(county).rename("flood"))
    else:
        flood = ee.Image.constant(0).updateMask(ee.Image.constant(0)).rename("flood")
    receipt = runner_io_s24.save_raster(flood, "flood")
    result = {"status": calculated["status"], "n": n, "sum_d": sum_d,
              "sum_d2": sum_d2, "mean": calculated["mean"],
              "std": calculated["std"], "threshold": calculated["threshold"],
              "outputs": {"flood": receipt}}
    Path("result.json").write_text(json.dumps(result, allow_nan=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
