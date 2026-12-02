import json
import math
from collections.abc import Mapping


def cd_threshold(n, sum_d, sum_d2, k):
    """Calculate the change-detection threshold from population moments."""
    if n == 0:
        return {
            "status": "NO_VALID_PIXELS",
            "mean": None,
            "std": None,
            "threshold": None,
        }

    mean = sum_d / n
    variance = sum_d2 / n - mean ** 2
    std = math.sqrt(max(variance, 0.0))
    return {
        "status": "OK",
        "mean": mean,
        "std": std,
        "threshold": mean - k * std,
    }


def main():
    import ee
    import runner_io_main

    with open("task.json", "r", encoding="utf-8") as stream:
        task = json.load(stream)

    # This must precede every Earth Engine operation.
    inputs = runner_io_main.get_inputs()
    if isinstance(inputs, Mapping):
        county_mask = inputs["county_mask"]
        waterclass = inputs["jrc_waterclass"]
        valid_obs = inputs["jrc_valid_obs"]
    else:
        county_mask, waterclass, valid_obs = inputs

    crs = task["crs"]
    transform = task["window_transform"]
    width = int(task["width"])
    height = int(task["height"])

    a, b, c, d, e, f = transform
    corners = [
        (a * col + b * row + c, d * col + e * row + f)
        for col, row in (
            (0, 0),
            (width, 0),
            (0, height),
            (width, height),
        )
    ]
    region = ee.Geometry.Rectangle(
        [
            min(point[0] for point in corners),
            min(point[1] for point in corners),
            max(point[0] for point in corners),
            max(point[1] for point in corners),
        ],
        proj=ee.Projection(crs),
        geodesic=False,
    )

    pre = ee.Image(task["pre_id"]).select("VV").toDouble()
    post = ee.Image(task["post_id"]).select("VV").toDouble()

    difference = post.subtract(pre).rename("d").updateMask(county_mask)
    squared = difference.multiply(difference).rename("d2")

    reducer = ee.Reducer.count().unweighted().combine(
        reducer2=ee.Reducer.sum().unweighted(),
        sharedInputs=True,
    )
    statistics = difference.addBands(squared).reduceRegion(
        reducer=reducer,
        geometry=region,
        crs=crs,
        crsTransform=transform,
        maxPixels=int(task["max_pixels"]),
        tileScale=task["tile_scale"],
        bestEffort=False,
    ).getInfo()

    n = int(statistics.get("d_count") or 0)
    if n == 0:
        sum_d = 0
        sum_d2 = 0
    else:
        sum_d = float(statistics["d_sum"])
        sum_d2 = float(statistics["d2_sum"])

    calculated = cd_threshold(n, sum_d, sum_d2, float(task["k"]))

    if calculated["status"] == "NO_VALID_PIXELS":
        flood = (
            ee.Image.constant(0)
            .rename("flood")
            .updateMask(ee.Image.constant(0))
            .updateMask(county_mask)
        )
    else:
        # Fill values and observation-presence masks separately so that
        # explicit waterClass zero remains distinct from missing waterClass.
        wc_values = waterclass.unmask(0, sameFootprint=False)
        wc_present = (
            waterclass.mask()
            .unmask(0, sameFootprint=False)
            .gt(0)
        )
        observations = valid_obs.unmask(0, sameFootprint=False)

        explicit_known = (
            wc_values.eq(1)
            .Or(wc_values.eq(2))
            .Or(wc_values.eq(3))
        )
        known = explicit_known.Or(
            wc_present.Not().And(observations.gt(0))
        )
        permanent = wc_values.eq(3)

        flood = (
            difference.lt(calculated["threshold"])
            .where(permanent, 0)
            .updateMask(known)
            .updateMask(county_mask)
            .rename("flood")
        )

    receipt = runner_io_main.save_raster(flood, "flood")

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
    with open("result.json", "w", encoding="utf-8") as stream:
        json.dump(result, stream, ensure_ascii=False, allow_nan=False, indent=2)
        stream.write("\n")


if __name__ == "__main__":
    main()
