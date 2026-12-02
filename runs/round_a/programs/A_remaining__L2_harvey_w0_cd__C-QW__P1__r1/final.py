import json
import math


def cd_threshold(n, sum_d, sum_d2, k):
    """Pure function: compute change detection threshold from statistics.

    Parameters
    ----------
    n : int – number of valid pixels (>= 0)
    sum_d : float – sum of D values
    sum_d2 : float – sum of D^2 values
    k : float – multiplier for std (>= 0)

    Returns
    -------
    tuple (status, mean, std, threshold)
    """
    if n <= 0:
        return ("NO_VALID_PIXELS", None, None, None)
    mean = sum_d / n
    var = sum_d2 / n - mean ** 2
    std = math.sqrt(max(var, 0.0))
    threshold = mean - k * std
    return ("OK", mean, std, threshold)


if __name__ == "__main__":
    import runner_io_main
    import ee

    # Load task parameters
    with open("task.json", "r") as f:
        task = json.load(f)

    # Initialize GEE via helper (must be before any other EE call)
    county_mask, jrc_waterclass, jrc_valid_obs = runner_io_main.get_inputs()

    crs = task["crs"]
    wt = task["window_transform"]
    width = task["width"]
    height = task["height"]

    # Window geometry from affine transform
    xmin = wt[2]
    ymax = wt[5]
    xmax = wt[2] + wt[0] * width
    ymin = wt[5] + wt[4] * height

    window_geom = ee.Geometry.Rectangle(
        [[xmin, ymin], [xmax, ymax]],
        proj=ee.Projection(crs),
        geodesic=False,
    )

    # Load Sentinel-1 scenes, select VV (already dB), convert to double
    pre_vv = ee.Image(task["pre_id"]).select("VV").toDouble()
    post_vv = ee.Image(task["post_id"]).select("VV").toDouble()

    # D = post - pre (preserves observation masks)
    D = post_vv.subtract(pre_vv)

    # --- Statistics reduction ---
    # Stats domain: county AND pre-valid AND post-valid (no JRC restriction)
    # D already carries mask = pre_mask AND post_mask
    # Use sum of constant-1 band as count, sum of D, sum of D^2
    ones_band = ee.Image.constant(1.0).rename("ones")
    d_band = D.rename("d")
    d2_band = D.pow(2).rename("d2")
    stats_img = ee.Image.cat([ones_band, d_band, d2_band]).updateMask(county_mask)

    reducer = ee.Reducer.sum()

    stats_result = stats_img.reduceRegion(
        reducer=reducer,
        geometry=window_geom,
        crs=crs,
        crsTransform=wt,
        maxPixels=task["max_pixels"],
        tileScale=task["tile_scale"],
        bestEffort=False,
    )

    stats_info = stats_result.getInfo()

    # Handle possible key formats: "band" or "band_sum"
    def _get(d, key):
        v = d.get(key + "_sum", d.get(key, None))
        return v

    n = int(_get(stats_info, "ones") or 0)
    sum_d = float(_get(stats_info, "d") or 0.0)
    sum_d2 = float(_get(stats_info, "d2") or 0.0)

    k = task["k"]
    status, mean_val, std_val, threshold_val = cd_threshold(n, sum_d, sum_d2, k)

    # --- Classification ---
    # JRC rules
    wc = jrc_waterclass
    vo = jrc_valid_obs

    # Unmask with sentinel for masked pixels
    wc_unmasked = wc.unmask(-999)
    vo_unmasked = vo.unmask(0)

    # JRC known: waterClass in {1,2,3} OR (waterClass masked AND valid_obs > 0)
    jrc_known = wc_unmasked.gte(1).And(wc_unmasked.lte(3)).Or(
        wc_unmasked.eq(-999).And(vo_unmasked.gt(0))
    )

    # Permanent water: waterClass == 3
    permanent_water = wc_unmasked.eq(3)

    # Both VV valid (mask intersection already in D, but be explicit for output mask)
    both_valid = pre_vv.mask().And(post_vv.mask())

    if status == "OK":
        # flood = 1 iff D < threshold AND NOT permanent water; else 0
        flood_val = (
            D.lt(threshold_val)
            .And(permanent_water.Not())
            .toInt8()
            .rename("flood")
        )
        # Output mask: both VV valid AND JRC known AND inside county
        output_mask = both_valid.And(jrc_known).And(county_mask)
        flood = flood_val.updateMask(output_mask)
    else:
        # n=0: entirely masked county image
        flood = (
            ee.Image.constant(0)
            .toInt8()
            .rename("flood")
            .updateMask(ee.Image.constant(0))
        )

    # Export flood raster via helper
    receipt = runner_io_main.save_raster(flood, "flood")

    # --- Write result.json ---
    if status == "OK":
        result = {
            "status": "OK",
            "n": n,
            "sum_d": sum_d,
            "sum_d2": sum_d2,
            "mean": mean_val,
            "std": std_val,
            "threshold": threshold_val,
            "outputs": {"flood": receipt},
        }
    else:
        result = {
            "status": "NO_VALID_PIXELS",
            "n": 0,
            "sum_d": 0,
            "sum_d2": 0,
            "mean": None,
            "std": None,
            "threshold": None,
            "outputs": {"flood": receipt},
        }

    with open("result.json", "w") as f:
        json.dump(result, f)
