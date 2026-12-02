import json
import math
from pathlib import Path


def cd_threshold(n, sum_d, sum_d2, k):
    """Compute a population-standard-deviation change threshold."""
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
    import runner_io_s24 as rio

    cfg = json.loads(Path("task.json").read_text(encoding="utf-8"))
    inputs = rio.get_inputs()

    county = inputs["county_mask"]
    transform = cfg["window_transform"]
    width = int(cfg["width"])
    height = int(cfg["height"])

    a, b, c, d, e, f = transform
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

    pre = ee.Image(cfg["pre_id"]).select("VV").toDouble()
    post = ee.Image(cfg["post_id"]).select("VV").toDouble()
    difference = post.subtract(pre).rename("d").updateMask(county)
    squared = difference.multiply(difference).rename("d2")

    reducer = ee.Reducer.count().unweighted().combine(
        reducer2=ee.Reducer.sum().unweighted(),
        sharedInputs=True,
    )
    statistics = difference.addBands(squared).reduceRegion(
        reducer=reducer,
        geometry=geometry,
        crs=cfg["crs"],
        crsTransform=transform,
        maxPixels=int(cfg["max_pixels"]),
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

    calculation = cd_threshold(n, sum_d, sum_d2, cfg["k"])

    if calculation["status"] == "NO_VALID_PIXELS":
        flood = difference.multiply(0).updateMask(ee.Image.constant(0))
    else:
        wc = inputs["jrc_waterclass"]
        obs = inputs["jrc_valid_obs"]

        explicit_known = (
            wc.eq(1).Or(wc.eq(2)).Or(wc.eq(3)).unmask(0, False)
        )
        wc_missing = wc.mask().unmask(0, False).eq(0)
        observed = obs.gt(0).unmask(0, False)
        known = explicit_known.Or(wc_missing.And(observed))
        permanent = wc.eq(3).unmask(0, False)

        flood = (
            difference.lt(calculation["threshold"])
            .And(permanent.Not())
            .updateMask(known)
        )

    receipt = rio.save_raster(flood.rename("flood"), "flood")
    if receipt.get("status") != "completed":
        raise RuntimeError("Flood export did not complete")

    result = {
        "status": calculation["status"],
        "n": n,
        "sum_d": sum_d,
        "sum_d2": sum_d2,
        "mean": calculation["mean"],
        "std": calculation["std"],
        "threshold": calculation["threshold"],
        "outputs": {"flood": receipt},
    }
    Path("result.json").write_text(
        json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2) + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
