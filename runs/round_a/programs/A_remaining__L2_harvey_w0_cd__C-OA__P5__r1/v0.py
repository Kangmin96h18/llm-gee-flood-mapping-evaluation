import json
import math
from pathlib import Path

import ee
import runner_io_main as rio


def cd_threshold(n, sum_d, sum_d2, k):
    if n == 0:
        return {"status": "NO_VALID_PIXELS", "mean": None, "std": None, "threshold": None}
    mean = sum_d / n
    var = sum_d2 / n - mean ** 2
    std = math.sqrt(max(var, 0))
    return {"status": "OK", "mean": mean, "std": std, "threshold": mean - k * std}


def main():
    cfg = json.loads(Path("task.json").read_text(encoding="utf-8"))
    inputs = rio.get_inputs()
    county = inputs["county_mask"]
    pre = ee.Image(cfg["pre_id"]).select("VV").toDouble()
    post = ee.Image(cfg["post_id"]).select("VV").toDouble()
    difference = post.subtract(pre).rename("d").updateMask(county)
    statistics_image = difference.addBands(difference.multiply(difference).rename("d2"))

    a, b, c, d, e, f = cfg["window_transform"]
    width, height = cfg["width"], cfg["height"]
    corners = [(c + a * col + b * row, f + d * col + e * row)
               for col, row in ((0, 0), (width, 0), (0, height), (width, height))]
    rectangle = ee.Geometry.Rectangle(
        [min(x for x, y in corners), min(y for x, y in corners),
         max(x for x, y in corners), max(y for x, y in corners)],
        proj=ee.Projection(cfg["crs"]), geodesic=False)
    reducer = ee.Reducer.count().combine(
        reducer2=ee.Reducer.sum().unweighted(), sharedInputs=True)
    raw = statistics_image.reduceRegion(
        reducer=reducer, geometry=rectangle, crs=cfg["crs"],
        crsTransform=cfg["window_transform"], maxPixels=cfg["max_pixels"],
        tileScale=cfg["tile_scale"], bestEffort=False).getInfo()
    n = int(raw.get("d_count") or 0)
    sum_d = float(raw.get("d_sum") or 0) if n else 0
    sum_d2 = float(raw.get("d2_sum") or 0) if n else 0
    stats = cd_threshold(n, sum_d, sum_d2, cfg["k"])

    if stats["status"] == "OK":
        wc = inputs["jrc_waterclass"]
        obs = inputs["jrc_valid_obs"]
        explicit_known = wc.eq(1).Or(wc.eq(2)).Or(wc.eq(3)).unmask(0, False)
        missing_wc = wc.mask().unmask(0, False).Not()
        observed = obs.gt(0).unmask(0, False)
        known = explicit_known.Or(missing_wc.And(observed))
        permanent = wc.eq(3).unmask(0, False)
        flood = (difference.lt(stats["threshold"]).And(permanent.Not())
                 .updateMask(known).rename("flood"))
    else:
        flood = difference.multiply(0).updateMask(ee.Image.constant(0)).rename("flood")

    receipt = rio.save_raster(flood, "flood")
    if receipt.get("status") != "completed":
        raise RuntimeError("Flood export did not complete")
    result = {"status": stats["status"], "n": n, "sum_d": sum_d,
              "sum_d2": sum_d2, "mean": stats["mean"], "std": stats["std"],
              "threshold": stats["threshold"], "outputs": {"flood": receipt}}
    Path("result.json").write_text(json.dumps(result, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    main()
