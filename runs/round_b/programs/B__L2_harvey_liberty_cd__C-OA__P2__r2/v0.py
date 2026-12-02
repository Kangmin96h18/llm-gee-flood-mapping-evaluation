import json
import math
from pathlib import Path


def cd_threshold(n, sum_d, sum_d2, k):
    """Compute the mean-minus-k-population-standard-deviations threshold."""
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
    width = cfg["width"]
    height = cfg["height"]
    offsets_in_parent = cfg["window_offsets_in_parent"]
    histogram = cfg["histogram"]
    threshold_range = cfg["threshold_range"]
    max_pixels = cfg["max_pixels"]
    tile_scale = cfg["tile_scale"]

    # The supplied transform is already window-local; parent offsets are not
    # applied a second time. CD does not use histogram/search-range parameters.
    a, b, c, d, e, f = transform
    corners = [
        (c + a * col + b * row, f + d * col + e * row)
        for col, row in ((0, 0), (width, 0), (0, height), (width, height))
    ]
    region = ee.Geometry.Rectangle(
        [
            min(x for x, y in corners),
            min(y for x, y in corners),
            max(x for x, y in corners),
            max(y for x, y in corners),
        ],
        proj=ee.Projection(crs),
        geodesic=False,
    )

    county = inputs["county_mask"]
    pre = ee.Image(cfg["pre_id"]).select("VV").toDouble()
    post = ee.Image(cfg["post_id"]).select("VV").toDouble()

    # Arithmetic retains the intersection of both observation masks.
    difference = post.subtract(pre).rename("difference").updateMask(county)
    squared_difference = difference.multiply(difference).toDouble()

    statistics_image = (
        difference.rename("count_input")
        .addBands(difference.rename("sum_input"))
        .addBands(squared_difference.rename("square_sum_input"))
    )
    reducer = (
        ee.Reducer.count()
        .unweighted()
        .combine(
            reducer2=ee.Reducer.sum().unweighted(),
            sharedInputs=False,
        )
        .combine(
            reducer2=ee.Reducer.sum().unweighted(),
            sharedInputs=False,
        )
        .setOutputs(["n", "sum_d", "sum_d2"])
    )

    raw = statistics_image.reduceRegion(
        reducer=reducer,
        geometry=region,
        crs=crs,
        crsTransform=transform,
        maxPixels=max_pixels,
        tileScale=tile_scale,
        bestEffort=False,
    ).getInfo()

    n = int(raw["n"] or 0)
    if n == 0:
        sum_d = 0
        sum_d2 = 0
    else:
        sum_d = float(raw["sum_d"])
        sum_d2 = float(raw["sum_d2"])

    computed = cd_threshold(n, sum_d, sum_d2, cfg["k"])

    if computed["status"] == "NO_VALID_PIXELS":
        flood = difference.multiply(0).updateMask(ee.Image.constant(0))
    else:
        wc = inputs["jrc_waterclass"]
        obs = inputs["jrc_valid_obs"]

        explicit_known = (
            wc.eq(1).Or(wc.eq(2)).Or(wc.eq(3)).unmask(0, False)
        )
        wc_missing = wc.mask().unmask(0, False).eq(0)
        observations_present = obs.gt(0).unmask(0, False)
        known = explicit_known.Or(wc_missing.And(observations_present))
        permanent = wc.eq(3).unmask(0, False)

        flood = (
            difference.lt(computed["threshold"])
            .And(permanent.Not())
            .updateMask(known)
        )

    flood = flood.rename("flood").toUint8()
    receipt = rio.save_raster(flood, "flood")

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
        json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
