import json
import math
from pathlib import Path

import ee
import runner_io_main as rio


def cd_threshold(n, sum_d, sum_d2, k):
    """Compute a population-standard-deviation change threshold."""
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
    threshold = mean - float(k) * std
    return {
        "status": "OK",
        "mean": mean,
        "std": std,
        "threshold": threshold,
    }


def window_region(cfg):
    a, b, c, d, e, f = cfg["window_transform"]
    width, height = cfg["width"], cfg["height"]
    corners = [
        (c, f),
        (a * width + c, d * width + f),
        (b * height + c, e * height + f),
        (a * width + b * height + c,
         d * width + e * height + f),
    ]
    xs, ys = zip(*corners)
    return ee.Geometry.Rectangle(
        [min(xs), min(ys), max(xs), max(ys)],
        proj=ee.Projection(cfg["crs"]),
        geodesic=False,
    )


def main():
    cfg = json.loads(Path("task.json").read_text(encoding="utf-8"))

    # The helper initializes Earth Engine and verifies the supplied county asset.
    inputs = rio.get_inputs()

    county = inputs["county_mask"]
    pre = (
        ee.Image(cfg["pre_id"])
        .select("VV")
        .toDouble()
        .updateMask(county)
    )
    post = (
        ee.Image(cfg["post_id"])
        .select("VV")
        .toDouble()
        .updateMask(county)
    )

    difference = post.subtract(pre).rename("d")
    squared = difference.multiply(difference).rename("d2")

    # Both bands have precisely the county / both-observations-valid mask.
    reducer = ee.Reducer.count().combine(
        reducer2=ee.Reducer.sum().unweighted(),
        sharedInputs=True,
    )
    raw = difference.addBands(squared).reduceRegion(
        reducer=reducer,
        geometry=window_region(cfg),
        crs=cfg["crs"],
        crsTransform=cfg["window_transform"],
        maxPixels=cfg["max_pixels"],
        tileScale=cfg["tile_scale"],
        bestEffort=False,
    ).getInfo()

    n = int(raw.get("d_count") or 0)
    if n == 0:
        sum_d = 0
        sum_d2 = 0
    else:
        sum_d = float(raw["d_sum"])
        sum_d2 = float(raw["d2_sum"])

    statistics = cd_threshold(n, sum_d, sum_d2, cfg["k"])

    if statistics["status"] == "NO_VALID_PIXELS":
        flood = difference.multiply(0).updateMask(ee.Image.constant(0))
    else:
        waterclass = inputs["jrc_waterclass"]
        observations = inputs["jrc_valid_obs"]

        explicit_known = (
            waterclass.eq(1)
            .Or(waterclass.eq(2))
            .Or(waterclass.eq(3))
            .unmask(0, False)
        )
        class_missing = waterclass.mask().unmask(0, False).Not()
        observed = observations.gt(0).unmask(0, False)
        known = explicit_known.Or(class_missing.And(observed))
        permanent = waterclass.eq(3).unmask(0, False)

        flood = (
            difference.lt(statistics["threshold"])
            .And(permanent.Not())
            .updateMask(known)
        )

    flood = flood.rename("flood").toUint8()
    receipt = rio.save_raster(flood, "flood")
    if not isinstance(receipt, dict) or receipt.get("status") != "completed":
        raise RuntimeError("Flood export did not complete successfully.")

    result = {
        "status": statistics["status"],
        "n": n,
        "sum_d": sum_d,
        "sum_d2": sum_d2,
        "mean": statistics["mean"],
        "std": statistics["std"],
        "threshold": statistics["threshold"],
        "outputs": {"flood": receipt},
    }
    Path("result.json").write_text(
        json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
