"""L2 change detection: flood = D < mean(D) - k * population std(D).

Pure threshold function at module top level; main flow behind __main__.
"""

import json
import math
from pathlib import Path


def cd_threshold(n, sum_d, sum_d2, k):
    """Pure function (no GEE, no I/O).

    n: integer count of statistics-domain pixels (>= 0)
    sum_d: sum of D over the domain (finite)
    sum_d2: sum of D*D over the domain (finite)
    k: non-negative multiplier (finite)

    For n > 0:
        mean = sum_d / n
        var  = sum_d2 / n - mean**2   (population variance, no sample correction)
        std  = sqrt(max(var, 0))
        threshold = mean - k * std    (not clipped to any search interval)
      -> {'status': 'OK', 'mean': ..., 'std': ..., 'threshold': ...}
    For n == 0:
      -> {'status': 'NO_VALID_PIXELS', 'mean': None, 'std': None, 'threshold': None}
    """
    n = int(n)
    if n <= 0:
        return {"status": "NO_VALID_PIXELS", "mean": None, "std": None, "threshold": None}
    mean = float(sum_d) / n
    var = float(sum_d2) / n - mean * mean
    std = math.sqrt(max(var, 0.0))
    threshold = mean - float(k) * std
    return {"status": "OK", "mean": float(mean), "std": float(std), "threshold": float(threshold)}


def main():
    import ee
    import runner_io_s24 as rio

    cfg = json.loads(Path("task.json").read_text(encoding="utf-8"))

    # Initialise GEE through the supplied helper (must be the first EE call).
    inputs = rio.get_inputs()
    county = inputs["county_mask"]          # 1 inside, masked outside
    wc = inputs["jrc_waterclass"]           # raw 2016 waterClass
    obs = inputs["jrc_valid_obs"]           # raw valid_obs

    tr = cfg["window_transform"]
    left = tr[2]
    top = tr[5]
    right = left + cfg["width"] * tr[0]
    bottom = top + cfg["height"] * tr[4]
    region = ee.Geometry.Rectangle([left, bottom, right, top],
                                   proj=ee.Projection(cfg["crs"]), geodesic=False)

    # Sentinel-1 scenes: select VV only (already dB), preserve observation masks,
    # convert to double before differencing.
    pre = ee.Image(cfg["pre_id"]).select("VV").toDouble()
    post = ee.Image(cfg["post_id"]).select("VV").toDouble()

    # A valid VV pixel is unmasked regardless of value.
    both_valid = pre.mask().And(post.mask())

    # D = post - pre on county AND pre-valid AND post-valid (no JRC condition).
    d = post.subtract(pre).updateMask(county)

    # One reduceRegion call: n, sum_d, sum_d2 (nonweighted count/sum statistics).
    stats_img = ee.Image.cat([
        d.rename("sum_d"),
        d.multiply(d).rename("sum_d2"),
        d.multiply(0).add(1).rename("n"),
    ])
    raw = stats_img.reduceRegion(
        reducer=ee.Reducer.sum().unweighted(),
        geometry=region,
        crs=cfg["crs"],
        crsTransform=tr,
        maxPixels=cfg.get("max_pixels", 100000000),
        tileScale=cfg.get("tile_scale", 4),
        bestEffort=False,
    ).getInfo()
    raw = raw or {}
    n = int(raw.get("n") or 0)
    sum_d = float(raw.get("sum_d") or 0.0)
    sum_d2 = float(raw.get("sum_d2") or 0.0)

    # Pure function on the actual GEE reduction results.
    thr = cd_threshold(n, sum_d, sum_d2, cfg["k"])
    status = thr["status"]

    # JRC distinctions:
    # known = waterClass in {1,2,3} OR (waterClass masked AND valid_obs > 0)
    # permanent water = waterClass == 3; explicit 0 and masked-without-obs are unknown.
    known = (wc.eq(1).Or(wc.eq(2)).Or(wc.eq(3)).unmask(0)
             .Or(wc.mask().Not().And(obs.gt(0)))).unmask(0)
    permanent = wc.eq(3).unmask(0)

    # Classification domain: county pixels, both VVs unmasked, JRC known.
    domain = county.mask().And(both_valid).And(known)

    if status == "OK":
        t = thr["threshold"]
        # 1 iff D < T strictly; permanent water forced to 0; masked outside domain.
        value = d.lt(t).unmask(0).where(permanent.eq(1), 0)
        flood = value.updateMask(domain)
    else:
        # n = 0: entirely masked county image.
        flood = ee.Image.constant(0).updateMask(ee.Image.constant(0))

    receipt = rio.save_raster(flood, "flood")

    if status == "OK":
        result = {
            "status": status,
            "n": int(n),
            "sum_d": float(sum_d),
            "sum_d2": float(sum_d2),
            "mean": float(thr["mean"]),
            "std": float(thr["std"]),
            "threshold": float(thr["threshold"]),
            "outputs": {"flood": receipt},
        }
    else:
        result = {
            "status": status,
            "n": 0,
            "sum_d": 0,
            "sum_d2": 0,
            "mean": None,
            "std": None,
            "threshold": None,
            "outputs": {"flood": receipt},
        }

    Path("result.json").write_text(json.dumps(result, allow_nan=False), encoding="utf-8")
    print("DONE", status, "n=", n, "threshold=", thr["threshold"])


if __name__ == "__main__":
    main()
