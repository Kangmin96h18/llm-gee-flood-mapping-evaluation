"""
Task L2 (harvey window 0, change detection): mean minus k*sigma of the
Sentinel-1 VV difference (post - pre), classified on the frozen 10 m
EPSG:5070 window grid supplied in task.json.

The module-level pure function ``cd_threshold`` performs the statistics ->
threshold conversion without touching Earth Engine or the filesystem.  All
Earth Engine work happens inside ``main()`` behind ``if __name__ == "__main__"``.
"""

from __future__ import annotations

import json
import math
import os
import sys


RESULT_NAME = "result.json"
OUTPUT_KEY = "flood"
_COUNTY_BAND = "b1"


# ---------------------------------------------------------------------------
# small pure helpers (no GEE, no I/O)
# ---------------------------------------------------------------------------
def _as_int(value, default=0):
    """Convert *value* to a plain Python int (NumPy scalars included)."""
    if value is None:
        return int(default)
    if isinstance(value, bool):
        return int(value)
    try:
        return int(value)
    except (TypeError, ValueError):
        try:
            f = float(value)
        except (TypeError, ValueError):
            return int(default)
        if math.isnan(f):
            return int(default)
        return int(f)


def _as_float(value, default=0.0):
    """Convert *value* to a plain Python float (NumPy scalars included)."""
    if value is None:
        return float(default)
    try:
        f = float(value)
    except (TypeError, ValueError):
        return float(default)
    if math.isnan(f) or math.isinf(f):
        return float(default)
    return f


def cd_threshold(n, sum_d, sum_d2, k):
    """Pure change-detection threshold from nonweighted count/sum statistics.

    Parameters
    ----------
    n : int
        Number of valid difference pixels (n >= 0).
    sum_d : float
        Sum of D = post - pre over those pixels (finite).
    sum_d2 : float
        Sum of D*D over those pixels (finite, double precision).
    k : float
        Number of population standard deviations below the mean (finite, >= 0).

    Returns
    -------
    dict with exactly the keys ``status``, ``mean``, ``std``, ``threshold``.
    ``OK`` carries numbers (n > 0); ``NO_VALID_PIXELS`` carries three nulls.
    Population variance (divide by n), no sample correction, no clipping of
    the resulting threshold to any histogram search interval.
    """
    n_int = _as_int(n, 0)
    if n_int <= 0:
        return {"status": "NO_VALID_PIXELS", "mean": None, "std": None, "threshold": None}

    s1 = _as_float(sum_d, 0.0)
    s2 = _as_float(sum_d2, 0.0)
    kk = _as_float(k, 0.0)

    mean = s1 / n_int
    var = (s2 / n_int) - (mean * mean)
    std = math.sqrt(var) if var > 0.0 else 0.0
    threshold = mean - kk * std
    return {
        "status": "OK",
        "mean": float(mean),
        "std": float(std),
        "threshold": float(threshold),
    }


def _rect_coords(transform, width, height):
    """Axis-aligned [xmin, ymin, xmax, ymax] of the window on the frozen grid."""
    a, b, c, d, e, f = [_as_float(v, 0.0) for v in list(transform)[:6]]
    w = _as_int(width, 0)
    h = _as_int(height, 0)
    x0, y0 = c, f
    x1 = c + a * w + b * h
    y1 = f + d * w + e * h
    return [min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1)]


def _jsonable(obj):
    """Recursively convert a helper receipt into strict-JSON-safe objects."""
    if obj is None or isinstance(obj, (bool, str)):
        return obj
    if isinstance(obj, int):
        return int(obj)
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, dict):
        return {str(kk): _jsonable(vv) for kk, vv in obj.items()}
    if isinstance(obj, (list, tuple, set)):
        return [_jsonable(vv) for vv in obj]
    try:
        import numpy as _np  # local import; numpy is allowed

        if isinstance(obj, _np.generic):
            return _jsonable(obj.item())
        if isinstance(obj, _np.ndarray):
            return _jsonable(obj.tolist())
    except Exception:
        pass
    try:
        return str(obj)
    except Exception:
        return None


def _strip_nonfinite(obj):
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, dict):
        return {kk: _strip_nonfinite(vv) for kk, vv in obj.items()}
    if isinstance(obj, list):
        return [_strip_nonfinite(vv) for vv in obj]
    return obj


# ---------------------------------------------------------------------------
# task / result file handling
# ---------------------------------------------------------------------------
def _task_path():
    here = os.path.dirname(os.path.abspath(__file__))
    for cand in (
        os.path.join(os.getcwd(), "task.json"),
        os.path.join(here, "task.json"),
        "task.json",
    ):
        try:
            if os.path.isfile(cand):
                return os.path.abspath(cand)
        except Exception:
            continue
    return os.path.join(os.getcwd(), "task.json")


def _load_task(path):
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def _write_result(path, payload):
    try:
        text = json.dumps(payload, indent=2, allow_nan=False)
    except ValueError:
        text = json.dumps(_strip_nonfinite(payload), indent=2, allow_nan=False)
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(text)
        fh.write("\n")


def _base_payload(status="FAILED", n=0, sum_d=0, sum_d2=0, mean=None, std=None,
                  threshold=None, outputs=None):
    return {
        "status": status,
        "n": _as_int(n, 0),
        "sum_d": sum_d,
        "sum_d2": sum_d2,
        "mean": mean,
        "std": std,
        "threshold": threshold,
        "outputs": outputs if outputs is not None else {},
    }


# ---------------------------------------------------------------------------
# helper (runner_io_main) interaction
# ---------------------------------------------------------------------------
def _import_helper():
    for p in (os.getcwd(), os.path.dirname(os.path.abspath(__file__))):
        if p and p not in sys.path:
            sys.path.insert(0, p)
    import runner_io_main  # noqa: WPS433  (imported lazily on purpose)

    return runner_io_main


def _call_get_inputs(helper, task, path):
    """Call runner_io_main.get_inputs() before any other Earth Engine call."""
    fn = helper.get_inputs
    required = []
    try:
        import inspect

        params = list(inspect.signature(fn).parameters.values())
        required = [
            p
            for p in params
            if p.default is inspect.Parameter.empty
            and p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
        ]
    except (TypeError, ValueError):
        required = []

    if not required:
        return fn()

    name = str(required[0].name).lower()
    arg = path if ("path" in name or "file" in name) else task
    try:
        return fn(arg)
    except TypeError:
        return fn()


def _unpack_inputs(res):
    """Return (county_mask, jrc_waterclass, jrc_valid_obs) from get_inputs()."""
    county = wc = vo = None
    if isinstance(res, dict):
        lower = {str(kk).lower(): kk for kk in res.keys()}

        def pick(*names):
            for nm in names:
                if nm in lower:
                    return res[lower[nm]]
            return None

        county = pick("county_mask", "county", "county_image", "mask")
        wc = pick("jrc_waterclass", "waterclass", "jrc_water_class", "water_class", "wc")
        vo = pick("jrc_valid_obs", "valid_obs", "jrc_validobs", "validobs", "vo")
    elif isinstance(res, (tuple, list)):
        vals = list(res) + [None, None, None]
        county, wc, vo = vals[0], vals[1], vals[2]
    else:
        county = getattr(res, "county_mask", None)
        wc = getattr(res, "jrc_waterclass", None)
        vo = getattr(res, "jrc_valid_obs", None)
    if county is None or wc is None or vo is None:
        raise RuntimeError("unexpected get_inputs() result type: %s" % type(res).__name__)
    return county, wc, vo


def _extract_stats(stats):
    """Pull (n, sum_d, sum_d2) out of the reduceRegion dictionary."""
    if not isinstance(stats, dict):
        stats = {}

    def first(names):
        for nm in names:
            if nm in stats:
                return stats[nm]
        return None

    n = first(("count", "n", "count_1"))
    s1 = first(("sum", "sum_d", "d_sum", "VV_sum"))
    s2 = first(("sum_squares", "sumSquares", "sum_d2", "d2_sum", "VV_sum_squares"))
    if n is None or s1 is None or s2 is None:
        vals = list(stats.values())
        if n is None and len(vals) > 0:
            n = vals[0]
        if s1 is None and len(vals) > 1:
            s1 = vals[1]
        if s2 is None and len(vals) > 2:
            s2 = vals[2]
    return n, s1, s2


def _to_double(image):
    if hasattr(image, "toDouble"):
        return image.toDouble()
    return image.double()


def _receipt_is_failure(receipt):
    if isinstance(receipt, dict):
        for key in ("state", "status"):
            val = receipt.get(key)
            if isinstance(val, str) and val.upper() in ("FAILED", "CANCELLED", "ERROR"):
                return True
    return False


# ---------------------------------------------------------------------------
# main flow (Earth Engine)
# ---------------------------------------------------------------------------
def _run(task, helper):
    import ee  # imported here so that module import never touches GEE

    inputs = _call_get_inputs(helper, task, _task_path())
    county_mask, jrc_wc, jrc_vo = _unpack_inputs(inputs)

    crs = task["crs"]
    transform = [float(v) for v in task["window_transform"]]
    width = int(task["width"])
    height = int(task["height"])
    max_pixels = int(task.get("max_pixels", 100000000))
    tile_scale = int(task.get("tile_scale", 4))
    k = float(task.get("k", 1.5))

    region = ee.Geometry.Rectangle(
        _rect_coords(transform, width, height),
        proj=ee.Projection(crs),
        geodesic=False,
    )

    # --- scenes: VV only, already dB, observation masks preserved -----------
    pre = _to_double(ee.Image(task["pre_id"]).select("VV"))
    post = _to_double(ee.Image(task["post_id"]).select("VV"))
    diff = post.subtract(pre)  # D = post - pre, double precision

    # --- statistics domain: county AND pre-valid AND post-valid ------------
    both_valid = county_mask.mask().And(pre.mask()).And(post.mask())
    reducer = ee.Reducer.count().combine(
        ee.Reducer.sum().combine(ee.Reducer.sumSquares(), "", True), "", True
    )
    stats = diff.updateMask(both_valid).reduceRegion(
        reducer=reducer,
        geometry=region,
        crs=crs,
        crsTransform=transform,
        maxPixels=max_pixels,
        tileScale=tile_scale,
        bestEffort=False,
    ).getInfo()
    print("reduceRegion ->", json.dumps(_jsonable(stats)))

    n_raw, sum_d_raw, sum_d2_raw = _extract_stats(stats)
    n = _as_int(n_raw, 0)
    sum_d = _as_float(sum_d_raw, 0.0)
    sum_d2 = _as_float(sum_d2_raw, 0.0)
    if n <= 0:
        n = 0
        sum_d = 0
        sum_d2 = 0

    # --- pure threshold computation ----------------------------------------
    thr = cd_threshold(n, sum_d, sum_d2, k)
    status = thr["status"]
    mean = thr["mean"]
    std = thr["std"]
    threshold = thr["threshold"]
    print("cd_threshold ->", json.dumps(_jsonable(thr)))

    # --- JRC knowledge / permanent water -----------------------------------
    wc_filled = jrc_wc.unmask(0)
    jrc_known = wc_filled.gte(1).And(wc_filled.lte(3)).Or(
        jrc_wc.mask().Not().And(jrc_vo.unmask(0).gt(0))
    )
    permanent = wc_filled.eq(3)

    valid = both_valid.And(jrc_known)

    if status == "OK":
        classified = diff.lt(threshold).Where(permanent, 0)
        out_mask = valid
    else:
        # n = 0: an entirely masked county image
        classified = diff.multiply(0)
        out_mask = valid.multiply(0)

    flood = classified.updateMask(out_mask).clip(region).rename(_COUNTY_BAND).toUint8()

    receipt = helper.save_raster(flood, OUTPUT_KEY)
    print("save_raster(%s) -> %s" % (OUTPUT_KEY, json.dumps(_jsonable(receipt))))

    if _receipt_is_failure(receipt):
        payload = _base_payload(
            status="EXPORT_FAILED",
            n=n,
            sum_d=sum_d,
            sum_d2=sum_d2,
            mean=mean,
            std=std,
            threshold=threshold,
            outputs={},
        )
        return payload

    payload = _base_payload(
        status=status,
        n=n,
        sum_d=sum_d,
        sum_d2=sum_d2,
        mean=mean,
        std=std,
        threshold=threshold,
        outputs={OUTPUT_KEY: _jsonable(receipt)},
    )
    return payload


def main():
    path = _task_path()
    result_path = os.path.join(os.path.dirname(path), RESULT_NAME)
    try:
        task = _load_task(path)
    except Exception as exc:  # structured no-result outcome
        print("cannot read task.json: %r" % (exc,), file=sys.stderr)
        _write_result(result_path, _base_payload(status="FAILED"))
        return 0

    try:
        helper = _import_helper()
    except Exception as exc:
        print("cannot import runner_io_main: %r" % (exc,), file=sys.stderr)
        _write_result(result_path, _base_payload(status="FAILED"))
        return 0

    try:
        payload = _run(task, helper)
    except Exception as exc:
        print("execution failure: %r" % (exc,), file=sys.stderr)
        payload = _base_payload(status="FAILED")

    _write_result(result_path, payload)
    print("wrote", result_path, json.dumps(_jsonable(payload)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
