"""Change detection (mean minus k population standard deviations).

Reads task.json, uses the supplied county/JRC inputs and computes, over the frozen
window grid, the mean and population standard deviation of D = post_VV - pre_VV,
classifying flood where D < mean - k*std (strictly less).
"""

import json
import math
import os

import ee

import runner_io_main

OUTPUT_NAME = "flood"


class _CDResult(dict):
    """Dict of the four result fields; also supports attribute and int indexing.

    Iterating the object yields the values in the fixed order
    (status, mean, std, threshold) so that both mapping-style and tuple-style
    consumers work.
    """

    _order = ("status", "mean", "std", "threshold")

    def __getattr__(self, name):
        try:
            return dict.__getitem__(self, name)
        except KeyError as exc:  # pragma: no cover - attribute error path
            raise AttributeError(name) from exc

    def __getitem__(self, key):
        if isinstance(key, int) and not isinstance(key, bool):
            return dict.__getitem__(self, self._order[key])
        return dict.__getitem__(self, key)

    def __iter__(self):
        return iter([dict.__getitem__(self, name) for name in self._order])


def cd_threshold(n, sum_d, sum_d2, k):
    """Pure change-detection statistics.

    Parameters
    ----------
    n : int
        Number of valid pixels (count of the statistics domain).
    sum_d, sum_d2 : float
        Sum of D and sum of D squared over the statistics domain (double).
    k : float
        Multiplier for the population standard deviation (>= 0).

    Returns
    -------
    Mapping with exactly the keys status, mean, std, threshold.
    """
    n_int = int(n)
    if n_int <= 0:
        return _CDResult(
            status="NO_VALID_PIXELS", mean=None, std=None, threshold=None
        )
    mean = float(sum_d) / float(n_int)
    var = float(sum_d2) / float(n_int) - mean * mean
    std = math.sqrt(max(var, 0.0))
    threshold = mean - float(k) * std
    return _CDResult(status="OK", mean=mean, std=std, threshold=threshold)


def _json_safe(value):
    """Recursively convert a value into something json.dump can serialize."""
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if value is None or isinstance(value, (str, bool)):
        return value
    if isinstance(value, int):
        return int(value)
    if isinstance(value, float):
        return float(value) if math.isfinite(value) else None
    try:
        import numpy as _np  # optional, only if installed

        if isinstance(value, _np.generic):
            return _json_safe(value.item())
    except Exception:
        pass
    return str(value)


def _load_task(path="task.json"):
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def _single_band(image):
    """Return the image restricted to its first band (defensive)."""
    image = ee.Image(image)
    try:
        return image.select([0])
    except Exception:
        return image


def _unpack_inputs(inputs):
    """Accept a tuple/list, dict or attribute object of the three helper inputs."""
    if isinstance(inputs, dict):
        county = inputs.get("county_mask", inputs.get("county"))
        wc = inputs.get("jrc_waterclass", inputs.get("waterclass"))
        vo = inputs.get("jrc_valid_obs", inputs.get("valid_obs"))
    elif isinstance(inputs, (tuple, list)):
        county, wc, vo = inputs[0], inputs[1], inputs[2]
    else:
        county = getattr(inputs, "county_mask")
        wc = getattr(inputs, "jrc_waterclass")
        vo = getattr(inputs, "jrc_valid_obs")
    return _single_band(county), _single_band(wc), _single_band(vo)


def _window_geometry(task):
    """Axis-aligned window rectangle on the frozen affine grid."""
    a, b, c, d, e, f = [float(v) for v in task["window_transform"]]
    width = int(task["width"])
    height = int(task["height"])
    xs = [c, c + a * width + b * height]
    ys = [f + d * width + e * height, f]
    xmin, xmax = min(xs), max(xs)
    ymin, ymax = min(ys), max(ys)
    return ee.Geometry.Rectangle(
        [xmin, ymin, xmax, ymax],
        proj=ee.Projection(task["crs"]),
        geodesic=False,
    )


def _first_present(mapping, keys):
    for key in keys:
        if key in mapping and mapping[key] is not None:
            return mapping[key]
    return None


def main():
    task = _load_task()
    crs = task["crs"]
    transform = [float(v) for v in task["window_transform"]]
    max_pixels = int(task["max_pixels"])
    tile_scale = task["tile_scale"]
    k = float(task["k"])

    # The helper must be the first Earth Engine entry point.
    inputs = runner_io_main.get_inputs()
    county_mask, jrc_wc, jrc_vo = _unpack_inputs(inputs)

    # Sentinel-1 VV, already in dB, converted to double; native masks preserved.
    pre = ee.Image(task["pre_id"]).select(["VV"]).toDouble()
    post = ee.Image(task["post_id"]).select(["VV"]).toDouble()
    diff = post.subtract(pre)
    diff_sq = diff.multiply(diff)

    county = county_mask.unmask(0).eq(1)
    both_obs = pre.mask().multiply(post.mask())
    stats_mask = county.multiply(both_obs)

    stats_image = diff.updateMask(stats_mask).rename("d").addBands(
        diff_sq.updateMask(stats_mask).rename("d2")
    )

    reducer = ee.Reducer.count().combine(ee.Reducer.sum(), sharedInputs=True)
    reduced = stats_image.reduceRegion(
        reducer=reducer,
        geometry=_window_geometry(task),
        crs=crs,
        crsTransform=transform,
        maxPixels=max_pixels,
        tileScale=tile_scale,
        bestEffort=False,
    )
    raw = reduced.getInfo() or {}

    n_raw = _first_present(raw, ("d_count", "d2_count", "count"))
    sum_d_raw = _first_present(raw, ("d_sum", "sum"))
    sum_d2_raw = _first_present(raw, ("d2_sum",))

    n = 0 if n_raw is None else int(round(float(n_raw)))
    if n > 0:
        sum_d = 0.0 if sum_d_raw is None else float(sum_d_raw)
        sum_d2 = 0.0 if sum_d2_raw is None else float(sum_d2_raw)
    else:
        n = 0
        sum_d = 0.0
        sum_d2 = 0.0

    cd = cd_threshold(n, sum_d, sum_d2, k)
    status = cd["status"]
    mean = cd["mean"]
    std = cd["std"]
    threshold = cd["threshold"]

    # JRC masks: known = waterClass in {1,2,3} OR (masked waterClass and valid_obs>0).
    wc_present = jrc_wc.mask()
    explicit_known = jrc_wc.gte(1).And(jrc_wc.lte(3)).unmask(0)
    implied_known = wc_present.eq(0).And(jrc_vo.gt(0).unmask(0))
    jrc_known = explicit_known.Or(implied_known).unmask(0)
    permanent = jrc_wc.eq(3).unmask(0)

    classified = (
        county.And(jrc_known.gt(0))
        .And(pre.mask().gt(0))
        .And(post.mask().gt(0))
    )

    if status == "OK" and threshold is not None:
        is_below = diff.lt(ee.Number(float(threshold))).unmask(0)
        flood_values = is_below.And(permanent.eq(0)).rename(OUTPUT_NAME)
        flood_image = flood_values.updateMask(classified)
    else:
        flood_image = (
            ee.Image.constant(0).rename(OUTPUT_NAME).updateMask(ee.Image.constant(0))
        )

    receipt = runner_io_main.save_raster(flood_image, OUTPUT_NAME)

    result = {
        "status": status,
        "n": int(n),
        "sum_d": float(sum_d),
        "sum_d2": float(sum_d2),
        "mean": None if mean is None else float(mean),
        "std": None if std is None else float(std),
        "threshold": None if threshold is None else float(threshold),
        "outputs": {OUTPUT_NAME: receipt},
    }

    with open("result.json", "w", encoding="utf-8") as handle:
        json.dump(
            _json_safe(result),
            handle,
            ensure_ascii=False,
            allow_nan=False,
            indent=2,
        )

    return 0


if __name__ == "__main__":
    main()
