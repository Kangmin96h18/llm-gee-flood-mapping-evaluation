import json
import math
from pathlib import Path

import ee
import runner_io_main as rio


def cd_threshold(n, sum_d, sum_d2, k):
    """Pure change-detection threshold calculation."""
    n = int(n)
    if n <= 0:
        return {
            "status": "NO_VALID_PIXELS",
            "mean": None,
            "std": None,
            "threshold": None,
        }

    mean = float(sum_d) / n
    var = float(sum_d2) / n - mean * mean
    std = math.sqrt(max(var, 0.0))
    threshold = mean - float(k) * std

    return {
        "status": "OK",
        "mean": mean,
        "std": std,
        "threshold": threshold,
    }


def window_region(cfg):
    """Axis-aligned full-window rectangle on the frozen affine grid."""
    a, b, c, d, e, f = cfg["window_transform"]
    width = cfg["width"]
    height = cfg["height"]

    corners = [
        (c, f),
        (c + width * a, f + width * b),
        (c + height * d, f + height * e),
        (c + width * a + height * d, f + width * b + height * e),
    ]
    xs = [p[0] for p in corners]
    ys = [p[1] for p in corners]

    return ee.Geometry.Rectangle(
        [min(xs), min(ys), max(xs), max(ys)],
        proj=ee.Projection(cfg["crs"]),
        geodesic=False,
    )


def reduction_args(cfg, geometry):
    return {
        "geometry": geometry,
        "crs": cfg["crs"],
        "crsTransform": cfg["window_transform"],
        "maxPixels": cfg["max_pixels"],
        "tileScale": cfg["tile_scale"],
        "bestEffort": False,
    }


def main():
    cfg = json.loads(Path("task.json").read_text(encoding="utf-8"))

    # Must happen before any other Earth Engine call.
    inputs = rio.get_inputs()
    county = inputs["county_mask"]

    pre = ee.Image(cfg["pre_id"]).select("VV").toDouble().updateMask(county)
    post = ee.Image(cfg["post_id"]).select("VV").toDouble().updateMask(county)

    diff = post.subtract(pre)

    # Sum of this band is the valid-pixel count n.
    valid = diff.multiply(0).add(1).rename("valid")
    stats_image = ee.Image.cat([
        valid,
        diff.rename("d"),
        diff.multiply(diff).rename("d2"),
    ])

    stats = stats_image.reduceRegion(
        reducer=ee.Reducer.sum().unweighted(),
        **reduction_args(cfg, window_region(cfg))
    ).getInfo() or {}

    n = int(stats.get("valid") or 0)
    if n > 0:
        sum_d = float(stats.get("d") or 0.0)
        sum_d2 = float(stats.get("d2") or 0.0)
    else:
        sum_d = 0
        sum_d2 = 0

    cd = cd_threshold(n, sum_d, sum_d2, cfg["k"])

    if cd["status"] == "OK":
        wc = inputs["jrc_waterclass"]
        obs = inputs["jrc_valid_obs"]

        wc_known = (
            wc.eq(1).Or(wc.eq(2)).Or(wc.eq(3)).unmask(0)
        )
        masked_known = wc.mask().Not().And(obs.gt(0).unmask(0))
        known = wc_known.Or(masked_known).unmask(0)

        permanent = wc.eq(3).unmask(0)

        flood_value = (
            diff.lt(cd["threshold"])
            .And(permanent.Not())
            .rename("flood")
        )
        flood_mask = diff.mask().And(known)
        flood = flood_value.updateMask(flood_mask)
    else:
        # Entire county is unknown when there are no valid difference pixels.
        flood = (
            ee.Image.constant(0)
            .rename("flood")
            .updateMask(ee.Image.constant(0))
        )

    receipt = rio.save_raster(flood, "flood")
    if not isinstance(receipt, dict) or receipt.get("status") != "completed":
        raise RuntimeError("flood export did not complete")

    result = {
        "status": cd["status"],
        "n": int(n),
        "sum_d": sum_d,
        "sum_d2": sum_d2,
        "mean": cd["mean"],
        "std": cd["std"],
        "threshold": cd["threshold"],
        "outputs": {"flood": receipt},
    }

    Path("result.json").write_text(
        json.dumps(result, allow_nan=False),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
