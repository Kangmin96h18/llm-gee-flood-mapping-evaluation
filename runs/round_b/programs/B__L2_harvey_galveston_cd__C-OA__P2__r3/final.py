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


def main():
    import ee
    import runner_io_s24 as rio

    cfg = json.loads(Path("task.json").read_text(encoding="utf-8"))
    inputs = rio.get_inputs()

    crs = cfg["crs"]
    transform = cfg["window_transform"]
    width = int(cfg["width"])
    height = int(cfg["height"])

    # The supplied transform already locates this window in its parent grid.
    # Parent offsets therefore must not be added to its origin again.
    a, b, c, d, e, f = transform
    corners = [
        (c, f),
        (c + a * width, f + d * width),
        (c + b * height, f + e * height),
        (c + a * width + b * height, f + d * width + e * height),
    ]
    xs, ys = zip(*corners)
    geometry = ee.Geometry.Rectangle(
        [min(xs), min(ys), max(xs), max(ys)],
        proj=ee.Projection(crs),
        geodesic=False,
    )

    county = inputs["county_mask"]
    pre = ee.Image(cfg["pre_id"]).select("VV").toDouble()
    post = ee.Image(cfg["post_id"]).select("VV").toDouble()

    # Subtraction retains the intersection of both observation masks.
    difference = post.subtract(pre).rename("d").updateMask(county)
    squared = difference.multiply(difference).rename("d2")

    reducer = ee.Reducer.count().unweighted().combine(
        reducer2=ee.Reducer.sum().unweighted(),
        sharedInputs=True,
    )
    statistics = difference.addBands(squared).reduceRegion(
        reducer=reducer,
        geometry=geometry,
        crs=crs,
        crsTransform=transform,
        maxPixels=int(cfg["max_pixels"]),
        tileScale=cfg["tile_scale"],
        bestEffort=False,
    ).getInfo()

    raw_n = statistics.get("d_count")
    n = int(raw_n) if raw_n is not None else 0
    if n == 0:
        sum_d = 0
        sum_d2 = 0
    else:
        sum_d = float(statistics["d_sum"])
        sum_d2 = float(statistics["d2_sum"])

    computed = cd_threshold(n, sum_d, sum_d2, cfg["k"])

    if computed["status"] == "NO_VALID_PIXELS":
        flood = difference.multiply(0).updateMask(ee.Image.constant(0))
    else:
        wc = inputs["jrc_waterclass"]
        obs = inputs["jrc_valid_obs"]

        wc_present = wc.mask().unmask(0, False).gt(0)
        wc_filled = wc.unmask(-1, False)
        explicit_known = (
            wc_filled.eq(1)
            .Or(wc_filled.eq(2))
            .Or(wc_filled.eq(3))
        )
        observed_missing_class = wc_present.Not().And(
            obs.gt(0).unmask(0, False)
        )
        known = explicit_known.Or(observed_missing_class)
        permanent = wc_filled.eq(3)

        flood = (
            difference.lt(computed["threshold"])
            .And(permanent.Not())
            .updateMask(known)
        )

    receipt = rio.save_raster(flood.rename("flood"), "flood")
    if receipt.get("status") != "completed":
        raise RuntimeError("Flood export did not complete")

    result = {
        "status": computed["status"],
        "n": n,
        "sum_d": sum_d,
        "sum_d2": sum_d2,
        "mean": computed["mean"],
        "std": computed["std"],
        "threshold": computed["threshold"],
        "outputs": {"flood": receipt},
    }
    Path("result.json").write_text(
        json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2) + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
