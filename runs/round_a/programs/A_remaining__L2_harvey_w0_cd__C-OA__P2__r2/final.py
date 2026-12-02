import json
import math
from pathlib import Path

import ee
import runner_io_main as rio


def cd_threshold(n, sum_d, sum_d2, k):
    """Compute the population-statistics change-detection threshold."""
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


def window_rectangle(cfg):
    a, b, c, d, e, f = cfg["window_transform"]
    width, height = cfg["width"], cfg["height"]
    corners = [
        (c, f),
        (c + a * width, f + d * width),
        (c + b * height, f + e * height),
        (c + a * width + b * height,
         f + d * width + e * height),
    ]
    xs, ys = zip(*corners)
    return ee.Geometry.Rectangle(
        [min(xs), min(ys), max(xs), max(ys)],
        proj=ee.Projection(cfg["crs"]),
        geodesic=False,
    )


def main():
    cfg = json.loads(Path("task.json").read_text(encoding="utf-8"))

    # This initializes Earth Engine and verifies the supplied county asset.
    inputs = rio.get_inputs()

    county = inputs["county_mask"]
    pre = ee.Image(cfg["pre_id"]).select("VV").toDouble()
    post = ee.Image(cfg["post_id"]).select("VV").toDouble()

    difference = post.subtract(pre).rename("d").updateMask(county)
    squared_difference = difference.multiply(difference).rename("d2")

    reducer = ee.Reducer.count().unweighted().combine(
        reducer2=ee.Reducer.sum().unweighted(),
        sharedInputs=True,
    )
    statistics = difference.addBands(squared_difference).reduceRegion(
        reducer=reducer,
        geometry=window_rectangle(cfg),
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
        flood = difference.multiply(0).updateMask(ee.Image.constant(0))
    else:
        water_class = inputs["jrc_waterclass"]
        valid_obs = inputs["jrc_valid_obs"]

        # Fill values and masks separately so explicit class 0 remains unknown,
        # while masked waterClass with observations is known.
        classes = water_class.unmask(-1, sameFootprint=False)
        class_observed = (
            water_class.mask().unmask(0, sameFootprint=False).gt(0)
        )
        observations = valid_obs.unmask(0, sameFootprint=False)

        known = (
            classes.eq(1)
            .Or(classes.eq(2))
            .Or(classes.eq(3))
            .Or(class_observed.Not().And(observations.gt(0)))
        )
        permanent = classes.eq(3)

        flood = (
            difference.lt(calculated["threshold"])
            .And(permanent.Not())
            .updateMask(known)
            .updateMask(county)
        )

    receipt = rio.save_raster(flood.rename("flood").toUint8(), "flood")
    if not isinstance(receipt, dict) or receipt.get("status") != "completed":
        raise RuntimeError("Flood export did not complete successfully.")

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
