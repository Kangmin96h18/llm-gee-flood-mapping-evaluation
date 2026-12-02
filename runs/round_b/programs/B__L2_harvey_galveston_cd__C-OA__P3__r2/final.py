import json
import math
from pathlib import Path


def cd_threshold(n, sum_d, sum_d2, k):
    """Compute the threshold from population difference statistics."""
    if n == 0:
        return {
            "status": "NO_VALID_PIXELS",
            "mean": None,
            "std": None,
            "threshold": None,
        }

    mean = float(sum_d) / n
    variance = float(sum_d2) / n - mean ** 2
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
        for col, row in ((0, 0), (width, 0), (0, height), (width, height))
    ]
    geometry = ee.Geometry.Rectangle(
        [
            min(x for x, y in corners),
            min(y for x, y in corners),
            max(x for x, y in corners),
            max(y for x, y in corners),
        ],
        proj=ee.Projection(cfg["crs"]),
        geodesic=False,
    )

    statistics_image = ee.Image.cat(
        difference.rename("count_input"),
        difference.rename("sum_input"),
        squared_difference,
    )

    # Name outputs before combining so that no intermediate reducer
    # has duplicate output names.
    count_reducer = ee.Reducer.count().unweighted().setOutputs(["n"])
    sum_reducer = ee.Reducer.sum().unweighted().setOutputs(["sum_d"])
    squared_sum_reducer = (
        ee.Reducer.sum().unweighted().setOutputs(["sum_d2"])
    )
    reducer = count_reducer.combine(
        sum_reducer, sharedInputs=False
    ).combine(
        squared_sum_reducer, sharedInputs=False
    )

    raw = statistics_image.reduceRegion(
        reducer=reducer,
        geometry=geometry,
        crs=cfg["crs"],
        crsTransform=cfg["window_transform"],
        maxPixels=cfg["max_pixels"],
        tileScale=cfg["tile_scale"],
        bestEffort=False,
    ).getInfo()

    n = int(raw.get("n") or 0)
    sum_d = float(raw["sum_d"]) if n else 0
    sum_d2 = float(raw["sum_d2"]) if n else 0
    analysis = cd_threshold(n, sum_d, sum_d2, cfg["k"])

    if analysis["status"] == "NO_VALID_PIXELS":
        flood = difference.multiply(0).updateMask(ee.Image(0)).rename("flood")
    else:
        wc = inputs["jrc_waterclass"]
        obs = inputs["jrc_valid_obs"]

        explicit_known = (
            wc.eq(1).Or(wc.eq(2)).Or(wc.eq(3)).unmask(0, False)
        )
        missing_class = wc.mask().unmask(0, False).eq(0)
        observed = obs.gt(0).unmask(0, False)
        known = explicit_known.Or(missing_class.And(observed))
        permanent = wc.eq(3).unmask(0, False)

        flood = (
            difference.lt(analysis["threshold"])
            .And(permanent.Not())
            .updateMask(known)
            .rename("flood")
        )

    receipt = rio.save_raster(flood, "flood")
    if receipt.get("status") != "completed":
        raise RuntimeError("Flood export did not complete")

    result = {
        "status": analysis["status"],
        "n": n,
        "sum_d": sum_d,
        "sum_d2": sum_d2,
        "mean": analysis["mean"],
        "std": analysis["std"],
        "threshold": analysis["threshold"],
        "outputs": {"flood": receipt},
    }
    Path("result.json").write_text(
        json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
