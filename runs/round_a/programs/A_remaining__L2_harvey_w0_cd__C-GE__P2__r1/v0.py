import json
import math
from pathlib import Path
import ee
import runner_io_main as rio


def cd_threshold(n, sum_d, sum_d2, k):
    n = int(n)
    k = float(k)
    if n <= 0:
        return "NO_VALID_PIXELS", None, None, None
    sum_d = float(sum_d)
    sum_d2 = float(sum_d2)
    mean = sum_d / n
    var = sum_d2 / n - mean ** 2
    std = math.sqrt(max(var, 0.0))
    threshold = mean - k * std
    return "OK", float(mean), float(std), float(threshold)


def region(cfg):
    tr = cfg["window_transform"]
    w = cfg["width"]
    h = cfg["height"]
    left = tr[2]
    top = tr[5]
    right = left + w * tr[0]
    bottom = top + h * tr[4]
    return ee.Geometry.Rectangle(
        [left, bottom, right, top],
        proj=ee.Projection(cfg["crs"]),
        geodesic=False,
    )


def reduction_args(cfg, geometry):
    return {
        "geometry": geometry,
        "crs": cfg["crs"],
        "crsTransform": cfg["window_transform"],
        "maxPixels": int(cfg.get("max_pixels", 100000000)),
        "tileScale": int(cfg.get("tile_scale", 4)),
        "bestEffort": False,
    }


def main():
    cfg = json.loads(Path("task.json").read_text(encoding="utf-8"))
    inputs = rio.get_inputs()
    county = inputs["county_mask"]

    pre_vv = ee.Image(cfg["pre_id"]).select("VV").toDouble()
    post_vv = ee.Image(cfg["post_id"]).select("VV").toDouble()

    # Difference D = post - pre in dB over county AND pre-valid AND post-valid
    d_img = post_vv.subtract(pre_vv).updateMask(county).rename("d")
    d2_img = d_img.multiply(d_img).rename("d2")

    stats_img = ee.Image.cat([
        d_img.rename("n"),
        d_img.rename("sum_d"),
        d2_img.rename("sum_d2"),
    ])

    reducer = (
        ee.Reducer.count().unweighted()
        .combine(ee.Reducer.sum().unweighted(), sharedInputs=False)
        .combine(ee.Reducer.sum().unweighted(), sharedInputs=False)
    )

    raw_stats = stats_img.reduceRegion(
        reducer=reducer,
        **reduction_args(cfg, region(cfg))
    ).getInfo()

    n_raw = raw_stats.get("n_count", raw_stats.get("n"))
    n = int(n_raw) if n_raw is not None else 0

    if n > 0:
        sum_d_val = raw_stats.get("sum_d_sum", raw_stats.get("sum_d"))
        sum_d2_val = raw_stats.get("sum_d2_sum", raw_stats.get("sum_d2"))
        sum_d = float(sum_d_val) if sum_d_val is not None else 0.0
        sum_d2 = float(sum_d2_val) if sum_d2_val is not None else 0.0
    else:
        sum_d = 0
        sum_d2 = 0

    k = float(cfg.get("k", 1.5))
    status, mean, std, threshold = cd_threshold(n, sum_d, sum_d2, k)

    wc, obs = inputs["jrc_waterclass"], inputs["jrc_valid_obs"]
    known = (
        wc.eq(1).Or(wc.eq(2)).Or(wc.eq(3)).unmask(0)
        .Or(wc.mask().Not().And(obs.gt(0)).unmask(0))
    )
    permanent = wc.eq(3).unmask(0)

    if status == "OK" and threshold is not None:
        # Valid observation mask (both pre and post VV unmasked, JRC known, inside county)
        valid_mask = county.mask().And(d_img.mask()).And(known)
        flood = (
            d_img.lt(threshold)
            .And(permanent.Not())
            .updateMask(valid_mask)
        )
    else:
        flood = ee.Image.constant(0).updateMask(ee.Image.constant(0))

    flood_receipt = rio.save_raster(flood, "flood")

    result = {
        "status": status,
        "n": int(n),
        "sum_d": float(sum_d) if n > 0 else 0,
        "sum_d2": float(sum_d2) if n > 0 else 0,
        "mean": float(mean) if mean is not None else None,
        "std": float(std) if std is not None else None,
        "threshold": float(threshold) if threshold is not None else None,
        "outputs": {
            "flood": flood_receipt,
        },
    }

    Path("result.json").write_text(
        json.dumps(result, allow_nan=False, indent=2),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
