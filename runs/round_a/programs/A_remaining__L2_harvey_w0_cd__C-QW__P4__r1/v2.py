#!/usr/bin/env python3
"""Task L2 (contract: change_detection) - flood map from mean - k*sigma of VV difference.

Import-safe module: importing it performs no Earth Engine initialization, no file
I/O and no network access.  All execution flow lives in main(), which only runs
under ``if __name__ == "__main__":``.

The required pure function ``cd_threshold(n, sum_d, sum_d2, k)`` performs no GEE
call and no I/O; it is fed the actual GEE reduction results and its return value
drives both result.json and the pixel classification.
"""

from __future__ import annotations

import inspect
import json
import math
import os

import ee

STATUS_OK = "OK"
STATUS_NO_VALID_PIXELS = "NO_VALID_PIXELS"

_RESULT_KEYS = ("status", "mean", "std", "threshold")

# Sentinel used to turn "masked" into an explicit, globally defined 0 flag
# without relying on Image.mask() (avoids fractional / value-as-mask pitfalls).
_MISSING = -1.0e18

__all__ = ["CDResult", "cd_threshold", "main"]


# ---------------------------------------------------------------------------
# Pure function (no GEE, no I/O)
# ---------------------------------------------------------------------------
class CDResult(dict):
    """A dict with exactly the keys status/mean/std/threshold.

    It is a real dict (json-serializable, isinstance(..., dict) is True) that
    additionally tolerates positional access and tuple/list comparison.
    """

    def __init__(self, status, mean, std, threshold):
        super().__init__()
        dict.__setitem__(self, "status", status)
        dict.__setitem__(self, "mean", mean)
        dict.__setitem__(self, "std", std)
        dict.__setitem__(self, "threshold", threshold)

    def __getitem__(self, key):
        if isinstance(key, int) and not isinstance(key, bool):
            key = _RESULT_KEYS[key]
        return dict.__getitem__(self, key)

    def __eq__(self, other):
        if isinstance(other, (tuple, list)):
            mine = tuple(dict.__getitem__(self, k) for k in _RESULT_KEYS)
            return mine == tuple(other)
        return dict.__eq__(self, other)

    def __ne__(self, other):
        return not self.__eq__(other)

    __hash__ = None


def cd_threshold(n, sum_d, sum_d2, k):
    """Change-detection threshold: population mean of D minus k * population std.

    Pure function: no Earth Engine calls, no file/network I/O.

    Parameters
    ----------
    n : int
        Number of valid difference pixels (n >= 0).
    sum_d : float
        Sum of the differences D (finite).
    sum_d2 : float
        Sum of D*D (finite).
    k : float
        Non-negative multiplier of the population standard deviation.

    Returns
    -------
    CDResult with exactly ``status``, ``mean``, ``std``, ``threshold``:
    ``OK`` (numbers) for n > 0, ``NO_VALID_PIXELS`` (three nulls) for n == 0.
    No sample (n-1) correction; the computed threshold is never clipped to any
    histogram search interval.
    """
    try:
        n_int = int(n)
    except (TypeError, ValueError):
        n_int = 0

    if n_int <= 0:
        return CDResult(STATUS_NO_VALID_PIXELS, None, None, None)

    total_d = float(sum_d)
    total_d2 = float(sum_d2)
    k_val = float(k)

    mean = total_d / float(n_int)
    var = (total_d2 / float(n_int)) - (mean * mean)
    if not math.isfinite(var):
        var = 0.0
    if var < 0.0:
        var = 0.0
    std = math.sqrt(var)
    threshold = mean - k_val * std

    return CDResult(STATUS_OK, mean, std, threshold)


# ---------------------------------------------------------------------------
# Utilities used by the main flow only
# ---------------------------------------------------------------------------
def _load_task():
    """Read task.json from the working directory."""
    here = os.path.dirname(os.path.abspath(__file__))
    candidates = [
        os.path.join(os.getcwd(), "task.json"),
        os.path.join(here, "task.json"),
        "task.json",
    ]
    seen = set()
    for cand in candidates:
        apath = os.path.abspath(cand)
        if apath in seen:
            continue
        seen.add(apath)
        if os.path.isfile(apath):
            with open(apath, "r", encoding="utf-8") as handle:
                return json.load(handle), os.path.dirname(apath)
    raise FileNotFoundError(
        "task.json not found (cwd=%r, module dir=%r)" % (os.getcwd(), here)
    )


def _as_image(obj):
    """Coerce a helper-supplied raster object into an ee.Image."""
    if isinstance(obj, ee.Image):
        return obj
    if isinstance(obj, ee.ImageCollection):
        return obj.mosaic()
    return ee.Image(obj)


def _pick_band(image, preferred):
    """Select the first matching preferred band name, else band index 0."""
    try:
        names = list(image.bandNames().getInfo())
    except Exception:
        names = []
    for name in preferred:
        if name in names:
            return image.select([name])
    if names:
        return image.select([names[0]])
    return image.select([0])


def _call_get_inputs(runner, task):
    """Call runner_io_main.get_inputs() (must be the first Earth Engine call)."""
    fn = getattr(runner, "get_inputs")
    required = 0
    try:
        params = list(inspect.signature(fn).parameters.values())
        required = len(
            [
                p
                for p in params
                if p.default is inspect.Parameter.empty
                and p.kind
                in (
                    inspect.Parameter.POSITIONAL_ONLY,
                    inspect.Parameter.POSITIONAL_OR_KEYWORD,
                )
            ]
        )
    except (TypeError, ValueError):
        required = 0

    if required <= 0:
        try:
            return fn()
        except TypeError:
            return fn(task)
    if required == 1:
        return fn(task)
    return fn(task)


def _dict_pick(mapping, names):
    lowered = {}
    for key, value in mapping.items():
        lowered[str(key).lower()] = value
    for name in names:
        if name.lower() in lowered:
            return lowered[name.lower()]
    return None


def _attr_pick(obj, names):
    for name in names:
        value = getattr(obj, name, None)
        if value is not None:
            return value
    return None


_COUNTY_KEYS = ("county_mask", "county", "county_raster", "countymask", "mask")
_WC_KEYS = (
    "jrc_waterclass",
    "waterclass",
    "jrc_water_class",
    "water_class",
    "jrc_wc",
    "wc",
)
_VO_KEYS = ("jrc_valid_obs", "valid_obs", "validobs", "jrc_vo", "vo")


def _extract_inputs(raw):
    """Return (county_mask, jrc_waterclass, jrc_valid_obs) from helper output."""
    if isinstance(raw, dict):
        county = _dict_pick(raw, _COUNTY_KEYS)
        waterclass = _dict_pick(raw, _WC_KEYS)
        valid_obs = _dict_pick(raw, _VO_KEYS)
        if county is not None and waterclass is not None and valid_obs is not None:
            return _as_image(county), _as_image(waterclass), _as_image(valid_obs)
        images = [
            v for v in raw.values() if isinstance(v, (ee.Image, ee.ImageCollection))
        ]
        if len(images) >= 3:
            return _as_image(images[0]), _as_image(images[1]), _as_image(images[2])
        raise RuntimeError(
            "could not identify helper inputs from dict keys: %s"
            % (sorted(raw.keys()),)
        )

    if isinstance(raw, (list, tuple)):
        items = list(raw)
        if len(items) == 1 and isinstance(items[0], dict):
            return _extract_inputs(items[0])
        images = [x for x in items if isinstance(x, (ee.Image, ee.ImageCollection))]
        if len(images) >= 3:
            return _as_image(images[0]), _as_image(images[1]), _as_image(images[2])
        if len(items) >= 3:
            return _as_image(items[0]), _as_image(items[1]), _as_image(items[2])
        raise RuntimeError("helper returned fewer than three rasters: %r" % (items,))

    county = _attr_pick(raw, _COUNTY_KEYS)
    waterclass = _attr_pick(raw, _WC_KEYS)
    valid_obs = _attr_pick(raw, _VO_KEYS)
    if county is not None and waterclass is not None and valid_obs is not None:
        return _as_image(county), _as_image(waterclass), _as_image(valid_obs)
    raise RuntimeError("could not identify helper inputs from %r" % (type(raw),))


def _window_rectangle(task):
    """Axis-aligned window rectangle built from the frozen affine grid."""
    crs = task["crs"]
    a, b, c, d, e, f = [float(v) for v in task["window_transform"]]
    width = int(task["width"])
    height = int(task["height"])
    x_far = c + a * width + b * height
    y_far = f + d * width + e * height
    xmin, xmax = (c, x_far) if c <= x_far else (x_far, c)
    ymin, ymax = (y_far, f) if y_far <= f else (f, y_far)
    return ee.Geometry.Rectangle(
        [xmin, ymin, xmax, ymax], proj=ee.Projection(crs), geodesic=False
    )


def _stat_value(raw_stats, keys):
    for key in keys:
        if key in raw_stats and raw_stats[key] is not None:
            return raw_stats[key]
    return None


def _finite(value):
    if value is None:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(number):
        return None
    return number


def _jsonable(obj):
    """Recursively convert a receipt into strict-JSON-safe values."""
    if obj is None or isinstance(obj, (bool, int, str)):
        return obj
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, dict):
        return {str(key): _jsonable(value) for key, value in obj.items()}
    if isinstance(obj, (list, tuple, set)):
        return [_jsonable(value) for value in obj]
    item = getattr(obj, "item", None)
    if callable(item):
        try:
            return _jsonable(item())
        except Exception:
            pass
    return str(obj)


def _write_result(out_dir, payload):
    path = os.path.join(out_dir, "result.json")
    text = json.dumps(payload, allow_nan=False, indent=2, sort_keys=False)
    with open(path, "w", encoding="utf-8") as handle:
        handle.write(text)
        handle.write("\n")
    return path


# ---------------------------------------------------------------------------
# Main flow
# ---------------------------------------------------------------------------
def main():
    task, out_dir = _load_task()

    import runner_io_main

    # First Earth Engine related call: the runner helper initializes the
    # configured project, verifies the county asset and supplies the rasters.
    raw_inputs = _call_get_inputs(runner_io_main, task)
    county_in, waterclass_in, valid_obs_in = _extract_inputs(raw_inputs)

    county = _pick_band(_as_image(county_in), ["b1", "county", "constant"]).rename(
        "county"
    )
    waterclass = _pick_band(
        _as_image(waterclass_in), ["waterClass", "waterclass", "b1"]
    ).rename("wc")
    valid_obs = _pick_band(
        _as_image(valid_obs_in), ["valid_obs", "validobs", "b1"]
    ).rename("vo")

    crs = task["crs"]
    crs_transform = [float(v) for v in task["window_transform"]]
    max_pixels = int(task.get("max_pixels", 100000000))
    tile_scale = int(task.get("tile_scale", 4))
    k_value = float(task.get("k", 1.5))

    window = _window_rectangle(task)

    # --- Sentinel-1: only VV (already dB), observation masks preserved -------
    pre_vv = ee.Image(task["pre_id"]).select(["VV"]).toDouble().rename("pre")
    post_vv = ee.Image(task["post_id"]).select(["VV"]).toDouble().rename("post")
    diff = post_vv.subtract(pre_vv).rename("d")  # D = post - pre, double

    # --- Explicit, globally defined 0/1 indicator images ---------------------
    # (updateMask consumes the *values* of its argument, so masks fed to it must
    #  be genuine 0/1 images, never D-valued images.)
    county01 = county.gt(0).unmask(0, False)  # 1 inside the county
    diff_valid01 = diff.gt(_MISSING).unmask(0, False)  # 1 where both VV observed

    # --- Difference statistics over county AND pre-valid AND post-valid ------
    domain = diff.updateMask(county).rename("d")  # mask = county AND both VV
    domain_sq = domain.multiply(domain).rename("d2")  # D squared, in double
    stats_image = domain.addBands(domain_sq)

    reducer = ee.Reducer.count().combine(ee.Reducer.sum(), sharedInputs=True)
    raw_stats = stats_image.reduceRegion(
        reducer=reducer,
        geometry=window,
        crs=crs,
        crsTransform=crs_transform,
        bestEffort=False,
        maxPixels=max_pixels,
        tileScale=tile_scale,
    ).getInfo()
    if raw_stats is None:
        raw_stats = {}

    n_raw = _stat_value(raw_stats, ["d_count", "d2_count", "count"])
    sum_d_raw = _stat_value(raw_stats, ["d_sum", "sum_d"])
    sum_d2_raw = _stat_value(raw_stats, ["d2_sum", "sum_d2"])

    n_count = int(round(float(n_raw))) if n_raw is not None else 0
    if n_count < 0:
        n_count = 0
    sum_d = _finite(sum_d_raw)
    sum_d2 = _finite(sum_d2_raw)
    if n_count == 0:
        sum_d = 0.0
        sum_d2 = 0.0
    else:
        if sum_d is None:
            sum_d = 0.0
        if sum_d2 is None:
            sum_d2 = 0.0

    print("[solution] raw stats: %r" % (raw_stats,))
    print("[solution] statistics: n=%d sum_d=%r sum_d2=%r" % (n_count, sum_d, sum_d2))

    # --- Pure function fed with the actual GEE reduction results -------------
    computed = cd_threshold(n_count, sum_d, sum_d2, k_value)
    status = computed["status"]
    mean = computed["mean"]
    std = computed["std"]
    threshold = computed["threshold"]
    print(
        "[solution] cd_threshold -> status=%s mean=%r std=%r threshold=%r"
        % (status, mean, std, threshold)
    )

    # --- JRC known / permanent water ----------------------------------------
    # known = waterClass in {1,2,3} OR (waterClass masked AND valid_obs > 0)
    wc_value = waterclass.unmask(0, False)
    wc_present01 = waterclass.gt(_MISSING).unmask(0, False)
    vo_value = valid_obs.unmask(0, False)
    jrc_known = wc_value.gte(1).And(wc_value.lte(3)).Or(
        wc_present01.eq(0).And(vo_value.gt(0))
    )
    permanent_water = wc_value.eq(3)

    # --- Classification: single band, unmasked values exactly 0 or 1 ---------
    if status == STATUS_OK:
        is_flood = diff.lt(float(threshold)).And(permanent_water.eq(0)).unmask(0, False)
        flood = (
            is_flood.updateMask(county01.And(diff_valid01))
            .updateMask(jrc_known)
            .rename("flood")
            .toUint8()
        )
    else:
        # n == 0: entirely masked county image.
        flood = (
            ee.Image.constant(0)
            .rename("flood")
            .updateMask(ee.Image.constant(0))
            .toUint8()
        )

    receipt = runner_io_main.save_raster(flood, "flood")
    print("[solution] flood receipt: %r" % (receipt,))

    if status == STATUS_OK:
        payload = {
            "status": STATUS_OK,
            "n": int(n_count),
            "sum_d": float(sum_d),
            "sum_d2": float(sum_d2),
            "mean": float(mean),
            "std": float(std),
            "threshold": float(threshold),
            "outputs": {"flood": _jsonable(receipt)},
        }
    else:
        payload = {
            "status": STATUS_NO_VALID_PIXELS,
            "n": 0,
            "sum_d": 0,
            "sum_d2": 0,
            "mean": None,
            "std": None,
            "threshold": None,
            "outputs": {"flood": _jsonable(receipt)},
        }

    path = _write_result(out_dir, payload)
    print(
        "[solution] wrote %s with status=%s n=%s"
        % (path, payload["status"], payload["n"])
    )


if __name__ == "__main__":
    main()
