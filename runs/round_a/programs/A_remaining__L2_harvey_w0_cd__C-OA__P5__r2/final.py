import json
import math
from pathlib import Path

import ee
import runner_io_main as rio


def cd_threshold(n, sum_d, sum_d2, k):
    if n == 0:
        return {"status": "NO_VALID_PIXELS", "mean": None, "std": None,
                "threshold": None}
    mean = float(sum_d) / n
    variance = float(sum_d2) / n - mean ** 2
    std = math.sqrt(max(variance, 0.0))
    return {"status": "OK", "mean": mean, "std": std,
            "threshold": mean - float(k) * std}


def main():
    cfg = json.loads(Path("task.json").read_text(encoding="utf-8"))
    inputs = rio.get_inputs()
    county = inputs["county_mask"]
    pre = ee.Image(cfg["pre_id"]).select("VV").toDouble()
    post = ee.Image(cfg["post_id"]).select("VV").toDouble()
    difference = post.subtract(pre).rename("d").updateMask(county)
    square = difference.multiply(difference).rename("d2")

    a, b, c, d, e, f = cfg["window_transform"]
    corners = [(c + a * col + b * row, f + d * col + e * row)
               for col, row in ((0, 0), (cfg["width"], 0),
                                (0, cfg["height"]),
                                (cfg["width"], cfg["height"]))]
    geometry = ee.Geometry.Rectangle(
        [min(x for x, y in corners), min(y for x, y in corners),
         max(x for x, y in corners), max(y for x, y in corners)],
        proj=ee.Projection(cfg["crs"]), geodesic=False)
    reducer = (ee.Reducer.count().setOutputs(["n"])
               .combine(ee.Reducer.sum().unweighted().setOutputs(["sum_d"]),
                        sharedInputs=False)
               .combine(ee.Reducer.sum().unweighted().setOutputs(["sum_d2"]),
                        sharedInputs=False))
    statistics_image = difference.rename("count_input").addBands(
        difference.rename("sum_input")).addBands(square)
    raw = statistics_image.reduceRegion(
        reducer=reducer, geometry=geometry, crs=cfg["crs"],
        crsTransform=cfg["window_transform"],
        maxPixels=cfg["max_pixels"], tileScale=cfg["tile_scale"],
        bestEffort=False).getInfo()
    n = int(raw.get("n") or 0)
    sum_d = float(raw.get("sum_d") or 0) if n else 0
    sum_d2 = float(raw.get("sum_d2") or 0) if n else 0
    calculated = cd_threshold(n, sum_d, sum_d2, cfg["k"])

    if calculated["status"] == "OK":
        wc = inputs["jrc_waterclass"]
        obs = inputs["jrc_valid_obs"]
        known_class = wc.eq(1).Or(wc.eq(2)).Or(wc.eq(3)).unmask(0)
        absent_with_obs = wc.mask().Not().And(obs.gt(0)).unmask(0)
        known = known_class.Or(absent_with_obs)
        permanent = wc.eq(3).unmask(0)
        flood = (difference.lt(calculated["threshold"])
                 .And(permanent.Not()).updateMask(known).rename("flood"))
    else:
        flood = difference.multiply(0).updateMask(ee.Image.constant(0)).rename("flood")
    receipt = rio.save_raster(flood, "flood")
    result = {"status": calculated["status"], "n": n,
              "sum_d": sum_d, "sum_d2": sum_d2,
              "mean": calculated["mean"], "std": calculated["std"],
              "threshold": calculated["threshold"],
              "outputs": {"flood": receipt}}
    Path("result.json").write_text(
        json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2),
        encoding="utf-8")


if __name__ == "__main__":
    main()
