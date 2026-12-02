import json
import math
from pathlib import Path


def cd_threshold(n, sum_d, sum_d2, k):
    """Return the mean-minus-k-population-standard-deviations threshold."""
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
    import runner_io_s24 as rio

    cfg = json.loads(Path("task.json").read_text(encoding="utf-8"))
    inputs = rio.get_inputs()

    import ee

    county = inputs["county_mask"]
    pre = ee.Image(cfg["pre_id"]).select("VV").toDouble()
    post = ee.Image(cfg["post_id"]).select("VV").toDouble()
    difference = post.subtract(pre).rename("d").updateMask(county)

    a, b, c, d, e, f = cfg["window_transform"]
    width, height = cfg["width"], cfg["height"]
    corners = [
        (c + a * col + b * row, f + d * col + e * row)
        for col, row in ((0, 0), (width, 0), (0, height), (width, height))
    ]
    rectangle = ee.Geometry.Rectangle(
        [
            min(x for x, y in corners),
            min(y for x, y in corners),
            max(x for x, y in corners),
            max(y for x, y in corners),
        ],
        proj=ee.Projection(cfg["crs"]),
        geodesic=False,
    )

    statistics_image = (
        difference.rename("count_input")
        .addBands(difference.rename("sum_input"))
        .addBands(difference.multiply(difference).rename("squared_input"))
    )

    # Assign unique output names before combining reducers.
    count_reducer = ee.Reducer.count().unweighted().setOutputs(["n"])
    sum_reducer = ee.Reducer.sum().unweighted().setOutputs(["sum_d"])
    squared_sum_reducer = (
        ee.Reducer.sum().unweighted().setOutputs(["sum_d2"])
    )
    reducer = count_reducer.combine(
        reducer2=sum_reducer, sharedInputs=False
    ).combine(
        reducer2=squared_sum_reducer, sharedInputs=False
    )

    raw = statistics_image.reduceRegion(
        reducer=reducer,
        geometry=rectangle,
        crs=cfg["crs"],
        crsTransform=cfg["window_transform"],
        maxPixels=cfg["max_pixels"],
        tileScale=cfg["tile_scale"],
        bestEffort=False,
    ).getInfo()

    n = int(raw.get("n") or 0)
    sum_d = float(raw["sum_d"]) if n else 0
    sum_d2 = float(raw["sum_d2"]) if n else 0
    summary = cd_threshold(n, sum_d, sum_d2, cfg["k"])

    if summary["status"] == "NO_VALID_PIXELS":
        flood = difference.multiply(0).updateMask(ee.Image.constant(0))
    else:
        waterclass = inputs["jrc_waterclass"]
        observations = inputs["jrc_valid_obs"]

        explicit_known = (
            waterclass.eq(1)
            .Or(waterclass.eq(2))
            .Or(waterclass.eq(3))
            .unmask(0, sameFootprint=False)
        )
        missing_waterclass = (
            waterclass.mask().unmask(0, sameFootprint=False).eq(0)
        )
        observed = observations.gt(0).unmask(0, sameFootprint=False)
        known = explicit_known.Or(missing_waterclass.And(observed))
        permanent = waterclass.eq(3).unmask(0, sameFootprint=False)

        flood = (
            difference.lt(summary["threshold"])
            .And(permanent.Not())
            .updateMask(known)
        )

    receipt = rio.save_raster(flood.rename("flood"), "flood")
    result = {
        "status": summary["status"],
        "n": n,
        "sum_d": sum_d,
        "sum_d2": sum_d2,
        "mean": summary["mean"],
        "std": summary["std"],
        "threshold": summary["threshold"],
        "outputs": {"flood": receipt},
    }
    Path("result.json").write_text(
        json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
