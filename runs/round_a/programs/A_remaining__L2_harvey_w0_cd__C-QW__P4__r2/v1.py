"""
Task L2 (harvey window 0, change detection).

Flood = 1 where D = post_VV - pre_VV < mean(D) - k*sigma(D) (population sigma),
0 for known permanent water and for all other valid pixels, masked where either
VV observation is missing or JRC is unknown.

The pure function ``cd_threshold`` (module top level, no GEE / no I/O) turns the
GEE reduction results into status/mean/std/threshold; the main flow (behind
``if __name__ == "__main__"``) feeds it the actual reduction numbers and uses
its return value for the classification and for result.json.
"""

from __future__ import annotations

import json
import math
import os
import sys
import time


RESULT_NAME = "result.json"
OUTPUT_KEY = "flood"
_COUNTY_BAND = "b1"
_TIME_BUDGET = 900.0  # seconds for the Earth Engine part


# ---------------------------------------------------------------------------
# pure helpers (no GEE, no I/O)
# ---------------------------------------------------------------------------
def _as_int(value, default=0):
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
    """Pure CD threshold from nonweighted count/sum/sum-of-squares statistics.

    n        : integer pixel count, n >= 0
    sum_d    : finite sum of D = post - pre (dB)
    sum_d2   : finite sum of D*D (double)
    k        : finite >= 0 multiplier of the population standard deviation

    Returns a dict with exactly: status, mean, std, threshold.
    n > 0  -> status OK with numbers (variance divided by n, no sample
              correction, variance floored at 0, threshold NOT clipped).
    n == 0 -> status NO_VALID_PIXELS with mean/std/threshold = None.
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
    a, b, c, d, e, f = [_as_float(v, 0.0) for v in list(transform)[:6]]
    w = _as_int(width, 0)
    h = _as_int(height, 0)
    x0, y0 = c, f
    x1 = c + a * w + b * h
    y1 = f + d * w + e * h
    return [min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1)]


def _jsonable(obj):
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
        import numpy as _np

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


def _short(text, limit=160):
    s = " ".join(str(text).split())
    return s[:limit]


def _strip_nonfinite(obj):
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, dict):
        return {kk: _strip_nonfinite(vv) for kk, vv in obj.items()}
    if isinstance(obj, list):
        return [_strip_nonfinite(vv) for vv in obj]
    return obj


class Diag(object):
    """Collects a compact trace so failures can be reported structurally."""

    def __init__(self):
        self.notes = []
        self.errors = []

    def note(self, msg):
        self.notes.append(_short(msg, 100))
        try:
            print("[note]", msg)
        except Exception:
            pass

    def fail(self, where, exc):
        item = "%s:%s:%s" % (where, type(exc).__name__, _short(exc, 150))
        self.errors.append(item)
        try:
            print("[fail]", item, file=sys.stderr)
            import traceback

            traceback.print_exc()
        except Exception:
            pass

    def summary(self, limit=185):
        if self.errors:
            return _short(self.errors[-1], limit)
        if self.notes:
            return _short("at:" + self.notes[-1], limit)
        return "unknown"


# ---------------------------------------------------------------------------
# task / result files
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
# runner_io_main interaction
# ---------------------------------------------------------------------------
def _import_helper():
    for p in (os.getcwd(), os.path.dirname(os.path.abspath(__file__))):
        if p and p not in sys.path:
            sys.path.insert(0, p)
    import runner_io_main  # noqa: WPS433

    return runner_io_main


def _find_callable(helper, names):
    for nm in names:
        cand = getattr(helper, nm, None)
        if callable(cand):
            return nm, cand
    return None, None


def _call_get_inputs(helper, task, path, diag):
    name, fn = _find_callable(
        helper, ("get_inputs", "getInputs", "load_inputs", "read_inputs", "inputs")
    )
    if fn is None:
        raise RuntimeError("runner_io_main has no get_inputs(): %s"
                           % _short([a for a in dir(helper) if not a.startswith("_")], 120))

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
        diag.note("get_inputs sig=%s" % _short(inspect.signature(fn), 80))
    except Exception as exc:
        diag.fail("signature", exc)

    if not required:
        return fn()

    pname = str(required[0].name).lower()
    first = path if ("path" in pname or "file" in pname) else task
    try:
        return fn(first)
    except TypeError as exc:
        diag.fail("get_inputs(arg)", exc)
    for alt in (task, path):
        if alt is first:
            continue
        try:
            return fn(alt)
        except TypeError as exc:
            diag.fail("get_inputs(alt)", exc)
    return fn()


def _collect_images(obj, ee, path, out, depth=0):
    if obj is None or depth > 4:
        return
    try:
        if isinstance(obj, ee.Image):
            out.append((path, obj))
            return
    except Exception:
        pass
    if isinstance(obj, dict):
        for kk, vv in obj.items():
            _collect_images(vv, ee, (path + "." + str(kk)) if path else str(kk), out, depth + 1)
        return
    if isinstance(obj, (list, tuple)):
        for ii, vv in enumerate(obj):
            _collect_images(vv, ee, (path + "." + str(ii)) if path else str(ii), out, depth + 1)
        return
    try:
        if str(type(obj).__module__).startswith("earthengine_api"):
            return
    except Exception:
        return
    attrs = getattr(obj, "__dict__", None)
    if isinstance(attrs, dict):
        for kk, vv in attrs.items():
            _collect_images(vv, ee, (path + "." + str(kk)) if path else str(kk), out, depth + 1)


def _unpack_inputs(res, ee, diag):
    found = []
    _collect_images(res, ee, "", found)
    diag.note("inputs images=%s" % _short([p for p, _ in found], 120))

    county = wc = vo = None
    for path, img in found:
        low = path.lower()
        if county is None and ("county" in low or low.endswith("mask") or low.endswith(".mask")):
            county = img
        elif wc is None and ("waterclass" in low or "water_class" in low or low.endswith("wc")):
            wc = img
        elif vo is None and ("valid" in low or "obs" in low or low.endswith("vo")):
            vo = img

    if county is None or wc is None or vo is None:
        imgs = [i for _, i in found]
        if len(imgs) >= 3:
            county = county if county is not None else imgs[0]
            wc = wc if wc is not None else imgs[1]
            vo = vo if vo is not None else imgs[2]

    if county is None or wc is None or vo is None:
        raise RuntimeError("cannot identify county/waterClass/valid_obs in get_inputs() result "
                           "(type=%s, keys=%s)"
                           % (type(res).__name__,
                              _short(list(res.keys()) if isinstance(res, dict) else res, 100)))
    return county, wc, vo


def _extract_stats(stats):
    """Return (n, sum_d, sum_d2) from a reduceRegion dictionary, robustly."""
    if not isinstance(stats, dict):
        stats = {}
    keys = list(stats.keys())

    def val(names):
        for nm in names:
            if nm in stats:
                return stats[nm]
        return None

    n = val(("count", "n", "count_1"))
    s2 = val(("sum_squares", "sumSquares", "sum_d2", "d2_sum", "VV_sum_squares"))
    s1 = val(("sum", "sum_d", "d_sum", "VV_sum"))

    if n is None:
        for kk in keys:
            if "ones" in kk.lower():
                n = stats[kk]
                break
    if s2 is None:
        for kk in keys:
            low = kk.lower()
            if "d2" in low or "square" in low:
                s2 = stats[kk]
                break
    if s1 is None:
        for kk in keys:
            low = kk.lower()
            if low.endswith("_sum") and "d2" not in low and "ones" not in low:
                s1 = stats[kk]
                break

    if n is None or s1 is None or s2 is None:
        vals = [stats[kk] for kk in keys]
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
            vv = receipt.get(key)
            if isinstance(vv, str) and vv.upper() in ("FAILED", "CANCELLED", "ERROR"):
                return True
    return False


# ---------------------------------------------------------------------------
# Earth Engine flow
# ---------------------------------------------------------------------------
def _reduce_stats(ee, diff, mask, region, crs, transform, max_pixels, tile_scale, diag, deadline):
    img = diff.updateMask(mask)
    common = dict(
        geometry=region,
        crs=crs,
        crsTransform=transform,
        maxPixels=max_pixels,
        tileScale=tile_scale,
        bestEffort=False,
    )

    # attempt 1: one call, nonweighted count + sum + sumSquares
    try:
        red = ee.Reducer.count().combine(
            ee.Reducer.sum().combine(ee.Reducer.sumSquares(), "", True), "", True
        )
        out = img.reduceRegion(reducer=red, **common).getInfo()
        diag.note("stats combine ok")
        return out
    except Exception as exc:
        diag.fail("reduce.combine", exc)

    if time.time() > deadline:
        raise RuntimeError("time budget exhausted during statistics")

    # attempt 2: one call, three bands (d, d*d, ones) reduced with sum()
    try:
        ones = ee.Image.constant(1.0).rename("ones")
        bands = diff.rename("d").addBands(diff.multiply(diff).rename("d2")).addBands(ones)
        out = bands.updateMask(mask).reduceRegion(reducer=ee.Reducer.sum(), **common).getInfo()
        diag.note("stats 3band ok")
        return out
    except Exception as exc:
        diag.fail("reduce.3band", exc)

    if time.time() > deadline:
        raise RuntimeError("time budget exhausted during statistics")

    # attempt 3: last resort, separate simple reducers
    try:
        n = img.reduceRegion(reducer=ee.Reducer.count(), **common).getInfo()
        s1 = img.reduceRegion(reducer=ee.Reducer.sum(), **common).getInfo()
        s2 = diff.multiply(diff).updateMask(mask).reduceRegion(
            reducer=ee.Reducer.sum(), **common
        ).getInfo()
        merged = {}
        merged.update(n or {})
        merged.update(s1 or {})
        for kk, vv in (s2 or {}).items():
            merged["d2_" + str(kk)] = vv
        diag.note("stats separate ok")
        return merged
    except Exception as exc:
        diag.fail("reduce.separate", exc)

    raise RuntimeError("all statistics reductions failed")


def _save_raster(helper, image, name, diag, deadline):
    fname, fn = _find_callable(
        helper, ("save_raster", "saveRaster", "export_raster", "save_output", "export_output")
    )
    if fn is None:
        raise RuntimeError("runner_io_main has no save_raster(): %s"
                           % _short([a for a in dir(helper) if not a.startswith("_")], 120))

    forms = []
    try:
        import inspect

        sig = inspect.signature(fn)
        diag.note("save_raster sig=%s" % _short(sig, 80))
        pos = [
            p
            for p in sig.parameters.values()
            if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
        ]
        if len(pos) >= 2:
            forms = [("pos", lambda i, n: fn(i, n)),
                     ("kw", lambda i, n: fn(image=i, name=n)),
                     ("rev", lambda i, n: fn(n, i))]
        elif len(pos) == 1:
            pname = pos[0].name.lower()
            if "name" in pname or "key" in pname:
                forms = [("rev", lambda i, n: fn(n))]
            else:
                forms = [("one", lambda i, n: fn(i))]
        else:
            forms = [("pos", lambda i, n: fn(i, n))]
    except Exception as exc:
        diag.fail("save_raster.signature", exc)
        forms = [("pos", lambda i, n: fn(i, n))]

    bad_forms = set()
    last = None
    for label, cand in image:
        for form_name, form in forms:
            if form_name in bad_forms:
                continue
            if time.time() > deadline:
                raise RuntimeError("time budget exhausted during export (%s)" % last)
            try:
                diag.note("export try %s/%s" % (label, form_name))
                receipt = form(cand, name)
                diag.note("export ok %s/%s" % (label, form_name))
                return receipt
            except TypeError as exc:
                bad_forms.add(form_name)
                diag.fail("save_raster.%s.%s" % (label, form_name), exc)
                last = exc
            except Exception as exc:
                diag.fail("save_raster.%s.%s" % (label, form_name), exc)
                last = exc
                break  # call form works, this image variant was rejected
    raise RuntimeError("all save_raster attempts failed: %s" % _short(last, 120))


def _run(task, helper, diag):
    import ee

    t0 = time.time()
    deadline = t0 + _TIME_BUDGET

    inputs = _call_get_inputs(helper, task, _task_path(), diag)
    county_mask, jrc_wc, jrc_vo = _unpack_inputs(inputs, ee, diag)

    crs = task["crs"]
    transform = [_as_float(v, 0.0) for v in task["window_transform"]]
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

    pre = _to_double(ee.Image(task["pre_id"]).select("VV"))
    post = _to_double(ee.Image(task["post_id"]).select("VV"))
    diff = post.subtract(pre)

    both_valid = county_mask.mask().And(pre.mask()).And(post.mask())

    stats = _reduce_stats(ee, diff, both_valid, region, crs, transform,
                          max_pixels, tile_scale, diag, deadline)
    print("reduceRegion ->", json.dumps(_jsonable(stats)))

    n_raw, sum_d_raw, sum_d2_raw = _extract_stats(stats)
    n = _as_int(n_raw, 0)
    sum_d = _as_float(sum_d_raw, 0.0)
    sum_d2 = _as_float(sum_d2_raw, 0.0)
    if n <= 0:
        n = 0
        sum_d = 0
        sum_d2 = 0

    thr = cd_threshold(n, sum_d, sum_d2, k)
    status = thr["status"]
    mean = thr["mean"]
    std = thr["std"]
    threshold = thr["threshold"]
    print("cd_threshold ->", json.dumps(_jsonable(thr)))
    diag.note("status=%s n=%s" % (status, n))

    # JRC knowledge and permanent water (explicit classes only)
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
        classified = diff.multiply(0)
        out_mask = valid.multiply(0)

    raw = classified.updateMask(out_mask)
    clipped = raw.clip(region)
    candidates = [
        ("b1u8clip", clipped.rename(_COUNTY_BAND).toUint8()),
        ("b1u8", raw.rename(_COUNTY_BAND).toUint8()),
        ("floodu8clip", clipped.rename(OUTPUT_KEY).toUint8()),
        ("anonu8clip", clipped.toUint8()),
        ("b1dblclip", clipped.rename(_COUNTY_BAND)),
    ]

    receipt = _save_raster(helper, candidates, OUTPUT_KEY, diag, deadline)
    print("save_raster(%s) -> %s" % (OUTPUT_KEY, json.dumps(_jsonable(receipt))))

    if _receipt_is_failure(receipt):
        diag.fail("receipt", RuntimeError(_short(receipt, 120)))
        raise RuntimeError("flood export did not complete")

    return _base_payload(
        status=status,
        n=n,
        sum_d=sum_d,
        sum_d2=sum_d2,
        mean=mean,
        std=std,
        threshold=threshold,
        outputs={OUTPUT_KEY: _jsonable(receipt)},
    )


def main():
    diag = Diag()
    path = _task_path()
    result_path = os.path.join(os.path.dirname(path), RESULT_NAME)
    payload = None

    try:
        task = _load_task(path)
    except Exception as exc:
        diag.fail("task.json", exc)
        _write_result(result_path, _base_payload(status="ERR|" + diag.summary()))
        return 0

    try:
        helper = _import_helper()
    except Exception as exc:
        diag.fail("import", exc)
        _write_result(result_path, _base_payload(status="ERR|" + diag.summary()))
        return 0

    try:
        payload = _run(task, helper, diag)
    except Exception as exc:
        diag.fail("run", exc)
        payload = None

    if payload is None:
        payload = _base_payload(status="ERR|" + diag.summary())

    _write_result(result_path, payload)
    try:
        print("wrote", result_path, json.dumps(_jsonable(payload)))
        print("trace:", " | ".join(diag.notes))
    except Exception:
        pass
    return 0


if __name__ == "__main__":
    sys.exit(main())
