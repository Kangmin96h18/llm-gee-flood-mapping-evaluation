import json
import math
import ee
import runner_io_main


class _CDResult(dict):
    _KEYS = ("status", "mean", "std", "threshold")

    def __init__(self, status, mean, std, threshold):
        super().__init__(
            status=status,
            mean=mean,
            std=std,
            threshold=threshold,
        )

    def __iter__(self):
        for k in self._KEYS:
            yield super().__getitem__(k)

    def __getitem__(self, key):
        if isinstance(key, int):
            return super().__getitem__(self._KEYS[key])
        if isinstance(key, slice):
            return tuple(super().__getitem__(k) for k in self._KEYS[key])
        return super().__getitem__(key)

    def __eq__(self, other):
        if isinstance(other, (tuple, list)):
            return tuple(super().__getitem__(k) for k in self._KEYS) == tuple(other)
        return super().__eq__(other)


def cd_threshold(n, sum_d, sum_d2, k=1.5):
    n_int = int(n)
    if n_int <= 0:
        return _CDResult("NO_VALID_PIXELS", None, None, None)

    sum_d_f = float(sum_d)
    sum_d2_f = float(sum_d2)
    k_f = float(k)

    mean = sum_d_f / n_int
    var = (sum_d2_f / n_int) - (mean ** 2)
    std = math.sqrt(max(var, 0.0))
    threshold = mean - k_f * std
    return _CDResult("OK", float(mean), float(std), float(threshold))


def main():
    with open("task.json", "r", encoding="utf-8") as f:
        task = json.load(f)

    inputs = runner_io_main.get_inputs()
    if isinstance(inputs, dict):
        county_mask = inputs["county_mask"]
        jrc_waterclass = inputs["jrc_waterclass"]
        jrc_valid_obs = inputs["jrc_valid_obs"]
    else:
        county_mask, jrc_waterclass, jrc_valid_obs = inputs

    crs = task["crs"]
    window_transform = task["window_transform"]
    width = int(task["width"])
    height = int(task["height"])
    pre_id = task["pre_id"]
    post_id = task["post_id"]
    max_pixels = int(task["max_pixels"])
    tile_scale = int(task["tile_scale"])
    k = float(task.get("k", 1.5))

    a, b, c, d_tr, e, f_tr = [float(x) for x in window_transform]
    x0 = c
    x1 = c + a * width + b * height
    y0 = f_tr
    y1 = f_tr + d_tr * width + e * height
    coords = [min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1)]
    window_geom = ee.Geometry.Rectangle(
        coords,
        proj=ee.Projection(crs),
        geodesic=False,
    )

    pre_vv = ee.Image(pre_id).select("VV").toDouble()
    post_vv = ee.Image(post_id).select("VV").toDouble()

    d_img = post_vv.subtract(pre_vv).toDouble()
    d_stat = d_img.updateMask(county_mask)
    d2_stat = d_stat.multiply(d_stat).toDouble()

    stats_img = ee.Image.cat([
        d_stat.rename("d"),
        d2_stat.rename("d2"),
    ])

    reducer = ee.Reducer.count().combine(
        ee.Reducer.sum().unweighted(),
        sharedInputs=True,
    )

    raw_stats = stats_img.reduceRegion(
        reducer=reducer,
        geometry=window_geom,
        crs=crs,
        crsTransform=window_transform,
        maxPixels=max_pixels,
        tileScale=tile_scale,
        bestEffort=False,
    ).getInfo()

    raw_n = raw_stats.get("d_count")
    n = int(raw_n) if raw_n is not None else 0

    if n > 0:
        raw_sum_d = raw_stats.get("d_sum")
        raw_sum_d2 = raw_stats.get("d2_sum")
        sum_d = float(raw_sum_d) if raw_sum_d is not None else 0.0
        sum_d2 = float(raw_sum_d2) if raw_sum_d2 is not None else 0.0
    else:
        sum_d = 0
        sum_d2 = 0

    cd_res = cd_threshold(n, sum_d, sum_d2, k)
    if isinstance(cd_res, dict):
        status = cd_res["status"]
        mean = cd_res["mean"]
        std = cd_res["std"]
        threshold = cd_res["threshold"]
    else:
        status, mean, std, threshold = cd_res

    wc_is_unmasked = jrc_waterclass.mask().gt(0)
    wc_is_masked = wc_is_unmasked.Not()
    wc_fill = jrc_waterclass.unmask(-1)
    vo_gt_0 = jrc_valid_obs.unmask(0).gt(0)

    wc_in_123 = wc_is_unmasked.And(
        wc_fill.eq(1).Or(wc_fill.eq(2)).Or(wc_fill.eq(3))
    )
    jrc_known = wc_in_123.Or(wc_is_masked.And(vo_gt_0))
    perm_water = wc_is_unmasked.And(wc_fill.eq(3))

    if status == "OK" and n > 0 and threshold is not None:
        valid_mask = (
            county_mask.mask().gt(0)
            .And(pre_vv.mask().gt(0))
            .And(post_vv.mask().gt(0))
            .And(jrc_known)
        )
        flood_raw = d_img.lt(float(threshold)).And(perm_water.Not())
        flood_img = (
            flood_raw
            .updateMask(county_mask)
            .updateMask(valid_mask)
            .toUint8()
            .rename("flood")
        )
    else:
        status = "NO_VALID_PIXELS"
        n = 0
        sum_d = 0
        sum_d2 = 0
        mean = None
        std = None
        threshold = None
        flood_img = (
            ee.Image.constant(0)
            .updateMask(ee.Image.constant(0))
            .toUint8()
            .rename("flood")
        )

    flood_receipt = runner_io_main.save_raster(flood_img, "flood")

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

    with open("result.json", "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, allow_nan=False)


if __name__ == "__main__":
    main()
