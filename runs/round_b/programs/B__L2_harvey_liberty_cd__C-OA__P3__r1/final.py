import json
import math
from pathlib import Path


def cd_threshold(n, sum_d, sum_d2, k):
    """Calculate the mean-minus-k-population-standard-deviations threshold."""
    if n == 0:
        return {
            "status": "NO_VALID_PIXELS",
            "mean": None,
            "std": None,
            "threshold": None,
        }

    mean = float(sum_d) / int(n)
    variance = float(sum_d2) / int(n) - mean ** 2
    std = math.sqrt(max(variance, 0.0))
    return {
        "status": "OK",
        "mean": mean,
        "std": std,
        "threshold": mean - float(k) * std,
    }


def main():
    import ee
    import runner_io_s24 as rio

    cfg = json.loads(Path("task.json").read_text(encoding="utf-8"))
    inputs = rio.get_inputs()

    county = inputs["county_mask"]
    pre = ee.Image(cfg["pre_id"]).select("VV").toDouble()
    post = ee.Image(cfg["post_id"]).select("VV").toDouble()
    difference = post.subtract(pre).rename("d").updateMask(county)
    squared_difference = difference.multiply(difference).rename("d2")

    a, b, c, d, e, f = cfg["window_transform"]
    width, height = cfg["width"], cfg["height"]
    corners = [
        (a * col + b * row + c, d * col + e * row + f)
        for col, row in (
            (0, 0),
            (width, 0),
            (0, height),
            (width, height),
        )
    ]
    xs, ys = zip(*corners)
    geometry = ee.Geometry.Rectangle(
        [min(xs), min(ys), max(xs), max(ys)],
        proj=ee.Projection(cfg["crs"]),
        geodesic=False,
    )

    reducer = ee.Reducer.count().combine(
        reducer2=ee.Reducer.sum().unweighted(),
        sharedInputs=True,
    )
    statistics = difference.addBands(squared_difference).reduceRegion(
        reducer=reducer,
        geometry=geometry,
        crs=cfg["crs"],
        crsTransform=cfg["window_transform"],
        maxPixels=cfg["max_pixels"],
        tileScale=cfg["tile_scale"],
        bestEffort=False,
    ).getInfo()

    n = int(statistics.get("d_count") or 0)
    if n == 0:
        sum_d = 0
        sum_d2 = 0
    else:
        sum_d = float(statistics["d_sum"])
        sum_d2 = float(statistics["d2_sum"])

    calculated = cd_threshold(n, sum_d, sum_d2, cfg["k"])

    if calculated["status"] == "NO_VALID_PIXELS":
        flood = ee.Image.constant(0).updateMask(ee.Image.constant(0)).rename("flood")
    else:
        wc = inputs["jrc_waterclass"]
        obs = inputs["jrc_valid_obs"]

        explicit_known = (
            wc.eq(1).Or(wc.eq(2)).Or(wc.eq(3)).unmask(0, False)
        )
        absent_class = wc.mask().unmask(0, False).eq(0)
        observed = obs.gt(0).unmask(0, False)
        known = explicit_known.Or(absent_class.And(observed))
        permanent = wc.eq(3).unmask(0, False)

        flood = (
            difference.lt(calculated["threshold"])
            .And(permanent.Not())
            .updateMask(known)
            .rename("flood")
        )

    receipt = rio.save_raster(flood, "flood")
    result = {
        "status": calculated["status"],
        "n": n,
        "sum_d": sum_d,
        "sum_d2": sum_d2,
        "mean": calculated["mean"],
        "std": calculated["std"],
        "threshold": calculated["threshold"],
        "outputs": {"flood": receipt},
    }
    Path("result.json").write_text(
        json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
