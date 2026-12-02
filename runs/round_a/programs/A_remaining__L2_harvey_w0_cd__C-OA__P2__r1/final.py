import json
import math
from pathlib import Path

import ee
import runner_io_main as rio


def cd_threshold(n, sum_d, sum_d2, k):
    """Compute the mean-minus-k-population-standard-deviations threshold."""
    if n == 0:
        return {
            "status": "NO_VALID_PIXELS",
            "mean": None,
            "std": None,
            "threshold": None,
        }

    mean = float(sum_d) / n
    var = float(sum_d2) / n - mean ** 2
    std = math.sqrt(max(var, 0.0))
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

    # This helper initializes Earth Engine and verifies the supplied county asset.
    inputs = rio.get_inputs()

    county = inputs["county_mask"]
    pre = ee.Image(cfg["pre_id"]).select("VV").toDouble()
    post = ee.Image(cfg["post_id"]).select("VV").toDouble()

    # Arithmetic preserves the intersection of the two observation masks.
    difference = post.subtract(pre).updateMask(county).rename("d")
    squared = difference.multiply(difference).rename("d2")

    reducer = ee.Reducer.count().unweighted().combine(
        reducer2=ee.Reducer.sum().unweighted(),
        sharedInputs=True,
    )
    raw = difference.addBands(squared).reduceRegion(
        reducer=reducer,
        geometry=window_rectangle(cfg),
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
        wc = inputs["jrc_waterclass"]
        obs = inputs["jrc_valid_obs"]

        explicit_known = (
            wc.eq(1).Or(wc.eq(2)).Or(wc.eq(3))
            .unmask(0, sameFootprint=False)
        )
        wc_missing = wc.mask().unmask(0, sameFootprint=False).Not()
        observed = obs.gt(0).unmask(0, sameFootprint=False)
        known = explicit_known.Or(wc_missing.And(observed))
        permanent = wc.eq(3).unmask(0, sameFootprint=False)

        flood = (
            difference.lt(statistics["threshold"])
            .And(permanent.Not())
            .updateMask(known)
        )

    flood = flood.rename("flood").toUint8()
    receipt = rio.save_raster(flood, "flood")
    if not isinstance(receipt, dict) or receipt.get("status") != "completed":
        raise RuntimeError("Flood export did not return a completed receipt.")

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
