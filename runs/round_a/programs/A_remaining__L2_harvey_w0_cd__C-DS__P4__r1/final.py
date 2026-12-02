"""L2 change detection: threshold = mean(D) - k * population_std(D).

D = post-event VV (dB) - pre-event VV (dB), evaluated over county pixels where
both VV observations are unmasked.  Output is a single flood raster plus
result.json with the statistics and export receipt.
"""

import json
import math
import os


def cd_threshold(n, sum_d, sum_d2, k):
    """Pure statistics helper (no GEE, no I/O).

    Returns (status, mean, std, threshold).  For n == 0 the status is
    'NO_VALID_PIXELS' and mean/std/threshold are None.
    """
    n = int(n)
    if n <= 0:
        return ("NO_VALID_PIXELS", None, None, None)
    mean = float(sum_d) / float(n)
    var = float(sum_d2) / float(n) - mean * mean
    if var < 0.0:
        var = 0.0
    std = math.sqrt(var)
    threshold = mean - float(k) * std
    return ("OK", mean, std, threshold)


def _load_config():
    here = os.path.dirname(os.path.abspath(__file__))
    for path in ("task.json", os.path.join(here, "task.json")):
        if os.path.isfile(path):
            with open(path, "r", encoding="utf-8") as f:
                return json.load(f)
    raise FileNotFoundError("task.json")


def _stat_value(stats, band, reducer_name):
    key = band + "_" + reducer_name
    if key in stats:
        return stats[key]
    suffix = "_" + reducer_name
    for k, v in stats.items():
        if isinstance(k, str) and k.endswith(suffix) and k[: -len(suffix)] == band:
            return v
    return None


def _select_if_present(img, name):
    import ee

    try:
        names = img.bandNames().getInfo()
    except Exception:
        names = None
    if isinstance(names, list):
        if name in names:
            return img.select(name)
        if len(names) == 1:
            return img.select([names[0]])
    return img


def _as_image(val, cfg, kind):
    """Normalise a helper-returned value into an ee.Image."""
    import ee

    if val is None:
        return None
    if isinstance(val, dict):
        for kk in ("image", "img", "ee_image", "asset", "asset_id", "id", "path"):
            if kk in val:
                return _as_image(val[kk], cfg, kind)
        for v in val.values():
            if hasattr(v, "mask") or isinstance(v, str):
                return _as_image(v, cfg, kind)
        return None
    if hasattr(val, "select") and hasattr(val, "mask"):
        return val
    if isinstance(val, str):
        jrc = cfg.get("jrc", {}) if isinstance(cfg.get("jrc"), dict) else {}
        if kind == "waterclass":
            year = int(jrc.get("year", 2016))
            coll = jrc.get("collection", "JRC/GSW1_4/YearlyHistory")
            band = jrc.get("band", "waterClass")
            if ("YearlyHistory" in val) or (val == coll):
                return (
                    ee.ImageCollection(coll)
                    .filter(ee.Filter.calendarRange(year, year, "year"))
                    .first()
                    .select(band)
                )
        return ee.Image(val)
    return val


def _resolve_inputs(raw, cfg):
    imports = None  # placeholder to avoid unused warnings

    entries = []
    if isinstance(raw, dict):
        entries = list(raw.items())
    elif isinstance(raw, (list, tuple)):
        fields = getattr(raw, "_fields", None)
        for i, v in enumerate(raw):
            key = fields[i] if isinstance(fields, (list, tuple)) and i < len(fields) else None
            entries.append((key, v))
    else:
        names = ("county_mask", "jrc_waterclass", "jrc_valid_obs")
        if all(hasattr(raw, n) for n in names):
            entries = [(n, getattr(raw, n)) for n in names]
        else:
            entries = [(None, raw)]

    county_val = None
    wc_val = None
    vo_val = None

    for key, val in entries:
        lk = key.lower() if isinstance(key, str) else ""
        if "county" in lk and county_val is None:
            county_val = val
        elif "valid" in lk and vo_val is None:
            vo_val = val
        elif "water" in lk and wc_val is None:
            wc_val = val

    if county_val is None or wc_val is None or vo_val is None:
        positional = []
        for key, val in entries:
            unwrapped = val
            if isinstance(unwrapped, dict):
                for kk in ("image", "img", "ee_image", "asset", "asset_id", "id", "path"):
                    if kk in unwrapped:
                        unwrapped = unwrapped[kk]
                        break
            positional.append(unwrapped)
        if county_val is None and len(positional) >= 1:
            county_val = positional[0]
        if wc_val is None and len(positional) >= 2:
            wc_val = positional[1]
        if vo_val is None and len(positional) >= 3:
            vo_val = positional[2]

    county = _as_image(county_val, cfg, "county")
    waterclass = _as_image(wc_val, cfg, "waterclass")
    valid_obs = _as_image(vo_val, cfg, "valid_obs")

    if county is not None:
        county = _select_if_present(county, cfg.get("county_asset_band", "b1"))
    if waterclass is not None:
        waterclass = _select_if_present(waterclass, "waterClass")
    if valid_obs is not None:
        valid_obs = _select_if_present(valid_obs, "valid_obs")

    return county, waterclass, valid_obs


def main():
    import ee
    import runner_io_main

    cfg = _load_config()

    # Initializes the project and returns the supplied county / JRC inputs.
    raw = runner_io_main.get_inputs()
    county_mask, jrc_waterclass, jrc_valid_obs = _resolve_inputs(raw, cfg)

    crs = cfg["crs"]
    tf = [float(v) for v in cfg["window_transform"]]
    width = int(cfg["width"])
    height = int(cfg["height"])
    max_pixels = int(cfg["max_pixels"])
    tile_scale = 4
    k = float(cfg["k"])

    xmin = tf[2]
    ymax = tf[5]
    xmax = xmin + tf[0] * width
    ymin = ymax + tf[4] * height
    rect = ee.Geometry.Rectangle(
        [[xmin, ymin], [xmax, ymax]],
        proj=ee.Projection(crs),
        geodesic=False,
    )

    pre = ee.Image(cfg["pre_id"]).select("VV").toDouble()
    post = ee.Image(cfg["post_id"]).select("VV").toDouble()
    diff = post.subtract(pre)

    county_inside = county_mask.mask()
    valid_both = pre.mask().And(post.mask())

    # ---- statistics over county AND both-valid (no JRC restriction) ----
    stats_mask = county_inside.And(valid_both)
    d_stats = diff.updateMask(stats_mask)
    stats_img = ee.Image.cat(
        [d_stats.rename("d"), d_stats.multiply(d_stats).rename("d2")]
    )
    reducer = ee.Reducer.count().combine(ee.Reducer.sum(), sharedInputs=True)
    stats = stats_img.reduceRegion(
        reducer=reducer,
        geometry=rect,
        crs=crs,
        crsTransform=tf,
        maxPixels=max_pixels,
        tileScale=tile_scale,
        bestEffort=False,
    ).getInfo()

    n_raw = _stat_value(stats, "d", "count")
    sum_d_raw = _stat_value(stats, "d", "sum")
    sum_d2_raw = _stat_value(stats, "d2", "sum")

    n = int(round(float(n_raw))) if n_raw is not None else 0
    if n <= 0:
        n = 0
        sum_d = 0.0
        sum_d2 = 0.0
    else:
        sum_d = float(sum_d_raw) if sum_d_raw is not None else 0.0
        sum_d2 = float(sum_d2_raw) if sum_d2_raw is not None else 0.0
        if not math.isfinite(sum_d):
            sum_d = 0.0
        if not math.isfinite(sum_d2):
            sum_d2 = 0.0

    status, mean, std, threshold = cd_threshold(n, sum_d, sum_d2, k)

    # ---- pixel classification ----
    if status == "OK":
        wc = jrc_waterclass
        vo = jrc_valid_obs
        wc_u = wc.unmask(0)
        wc_masked = wc.mask().Not()
        vo_u = vo.unmask(0)
        in_123 = wc_u.gte(1).And(wc_u.lte(3))
        known = in_123.Or(wc_masked.And(vo_u.gt(0)))
        permanent = wc_u.eq(3)

        diff_u = diff.unmask(0)
        is_flood = diff_u.lt(float(threshold))

        cond = is_flood.And(valid_both).And(known).And(permanent.Not())
        flood = ee.Image(0).where(cond, 1)
        out_mask = county_inside.And(valid_both).And(known)
        flood = flood.updateMask(out_mask)
    else:
        flood = ee.Image(0).updateMask(ee.Image(0))

    flood = flood.rename("flood")
    receipt = runner_io_main.save_raster(flood, "flood")

    result = {
        "status": status,
        "n": int(n),
        "sum_d": float(sum_d),
        "sum_d2": float(sum_d2),
        "mean": None if mean is None else float(mean),
        "std": None if std is None else float(std),
        "threshold": None if threshold is None else float(threshold),
        "outputs": {"flood": receipt},
    }

    with open("result.json", "w", encoding="utf-8") as f:
        json.dump(result, f, allow_nan=False)


if __name__ == "__main__":
    main()
