"""L2 change detection: threshold = mean(D) - k * population std(D).

Reads task.json, obtains verified inputs via runner_io_main.get_inputs(),
computes D = post VV - pre VV (dB, double), reduces county-and-both-valid
statistics in a single reduceRegion, derives the CD threshold through the
pure function cd_threshold, classifies the county pixels and exports the
flood raster via the helper. Writes result.json.
"""

import json
import math
from pathlib import Path

import ee

import runner_io_main as rio


def cd_threshold(n, sum_d, sum_d2, k):
    """Pure function: population mean/std based change-detection threshold.

    For n > 0:
        mean = sum_d / n
        var = sum_d2 / n - mean**2   (population variance, no sample correction)
        std = sqrt(max(var, 0))
        threshold = mean - k * std
    Returns dict with exactly: status, mean, std, threshold.
    NO_VALID_PIXELS (three nulls) when n == 0.
    """
    n = int(n)
    sum_d = float(sum_d)
    sum_d2 = float(sum_d2)
    k = float(k)
    if n <= 0:
        return {
            "status": "NO_VALID_PIXELS",
            "mean": None,
            "std": None,
            "threshold": None,
        }
    mean = sum_d / n
    var = sum_d2 / n - mean * mean
    std = math.sqrt(max(var, 0.0))
    threshold = mean - k * std
    return {
        "status": "OK",
        "mean": float(mean),
        "std": float(std),
        "threshold": float(threshold),
    }


def window_geometry(cfg):
    """Axis-aligned window rectangle built from the frozen affine grid."""
    tr = cfg["window_transform"]
    left = float(tr[2])
    top = float(tr[5])
    right = left + float(tr[0]) * int(cfg["width"])
    bottom = top + float(tr[4]) * int(cfg["height"])
    return ee.Geometry.Rectangle(
        [left, bottom, right, top],
        proj=ee.Projection(cfg["crs"]),
        geodesic=False,
    )


def reduction_kwargs(cfg):
    return {
        "geometry": window_geometry(cfg),
        "crs": cfg["crs"],
        "crsTransform": cfg["window_transform"],
        "maxPixels": int(cfg["max_pixels"]),
        "tileScale": int(cfg["tile_scale"]),
        "bestEffort": False,
    }


def main():
    cfg = json.loads(Path("task.json").read_text(encoding="utf-8"))

    inputs = rio.get_inputs()
    county = inputs["county_mask"]
    wc = inputs["jrc_waterclass"]
    obs = inputs["jrc_valid_obs"]

    # Sentinel-1 VV, already dB; keep observation masks; double precision.
    pre = ee.Image(cfg["pre_id"]).select("VV").toDouble()
    post = ee.Image(cfg["post_id"]).select("VV").toDouble()
    diff = post.subtract(pre)

    # ---- statistics domain: county AND pre-valid AND post-valid (no JRC) ----
    diff_county = diff.updateMask(county)
    stats_img = diff_county.rename("d").addBands(
        diff_county.multiply(diff_county).rename("d2")
    )
    reducer = ee.Reducer.count().combine(ee.Reducer.sum(), sharedInputs=True)
    res = stats_img.reduceRegion(reducer=reducer, **reduction_kwargs(cfg)).getInfo()

    n = int(res.get("d_count") or 0)
    sum_d = float(res.get("d_sum") or 0.0)
    sum_d2 = float(res.get("d2_sum") or 0.0)

    # ---- pure function ----
    k = float(cfg["k"])
    cd = cd_threshold(n, sum_d, sum_d2, k)
    status = cd["status"]
    threshold = cd["threshold"]

    # ---- JRC known / permanent water ----
    wc_filled = wc.unmask(-1)
    in123 = wc_filled.eq(1).Or(wc_filled.eq(2)).Or(wc_filled.eq(3))
    wc_missing = wc.mask().Not().unmask(1)
    obs_pos = obs.gt(0).unmask(0)
    known = in123.Or(wc_missing.And(obs_pos))
    permanent = wc_filled.eq(3)

    # ---- classification over county pixels ----
    if status == "OK":
        classified = (
            ee.Image.constant(0)
            .where(diff.lt(threshold), 1)
            .where(permanent, 0)
        )
        valid = county.And(pre.mask()).And(post.mask()).And(known)
        flood = classified.updateMask(valid)
    else:
        # n = 0: entirely masked county image
        flood = ee.Image.constant(0).updateMask(ee.Image.constant(0))

    receipt = rio.save_raster(flood, "flood")

    result = {
        "status": status,
        "n": int(n),
        "sum_d": float(sum_d),
        "sum_d2": float(sum_d2),
        "mean": None if cd["mean"] is None else float(cd["mean"]),
        "std": None if cd["std"] is None else float(cd["std"]),
        "threshold": None if threshold is None else float(threshold),
        "outputs": {"flood": receipt},
    }
    Path("result.json").write_text(
        json.dumps(result, allow_nan=False), encoding="utf-8"
    )
    print("DONE", status, "n=", n, "threshold=", threshold)


if __name__ == "__main__":
    main()
