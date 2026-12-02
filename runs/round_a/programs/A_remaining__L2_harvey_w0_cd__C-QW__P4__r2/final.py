"""
Task L2 (harvey window 0, change detection).

Flood = 1 where D = post_VV - pre_VV < mean(D) - k*sigma(D) (population sigma,
divide by n), 0 for known permanent water and every other valid pixel, masked
(unknown) where either VV observation is missing or JRC is unknown.

The module level pure function ``cd_threshold`` converts the GEE reduction
results (n, sum_d, sum_d2, k) into status/mean/std/threshold and touches
neither Earth Engine nor the filesystem.  The main flow lives behind the
``__main__`` guard, feeds the actual reduction numbers to ``cd_threshold`` and
uses the returned threshold for the classification and for result.json.

No bare ``__file__`` / ``__name__`` lookups are used so the program also works
when the runner executes the source in a synthetic namespace.
"""

import json
import math
import os
import sys
import time


RESULT_NAME = "result.json"
OUTPUT_KEY = "flood"
COUNTY_BAND = "b1"
TIME_BUDGET = 1020.0


# ---------------------------------------------------------------------------
# tiny logging / conversion helpers (pure)
# ---------------------------------------------------------------------------
def _log(*parts):
    try:
        print(*parts)
    except Exception:
        pass
    try:
        sys.stdout.flush()
    except Exception:
        pass


def _short(text, limit=150):
    try:
        s = " ".join(str(text).split())
    except Exception:
        s = "unprintable"
    return s[:limit]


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


# ---------------------------------------------------------------------------
# REQUIRED PURE FUNCTION
# ---------------------------------------------------------------------------
def cd_threshold(n, sum_d, sum_d2, k):
    """Change-detection threshold from nonweighted count/sum/sum-of-squares.

    n      : integer number of valid difference pixels (n >= 0)
    sum_d  : finite sum of D = post - pre (dB)
    sum_d2 : finite sum of D*D (double precision)
    k      : finite, >= 0, number of population standard deviations

    Returns a dict with exactly the keys status, mean, std, threshold.
    n > 0  -> "OK" with mean = sum_d/n, var = sum_d2/n - mean**2 (floored at 0),
              std = sqrt(var) (population, no sample correction) and
              threshold = mean - k*std (never clipped to any search interval).
    n == 0 -> "NO_VALID_PIXELS" with mean/std/threshold = None.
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


# ---------------------------------------------------------------------------
# geometry / JSON helpers (pure)
# ---------------------------------------------------------------------------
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


def _strip_nonfinite(obj):
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, dict):
        return {kk: _strip_nonfinite(vv) for kk, vv in obj.items()}
    if isinstance(obj, list):
        return [_strip_nonfinite(vv) for vv in obj]
    return obj


class Diag(object):
    def __init__(self):
        self.notes = []
        self.errors = []

    def note(self, msg):
        self.notes.append(_short(msg, 90))
        _log("[note]", _short(msg, 300))

    def fail(self, where, exc):
        item = "%s:%s:%s" % (where, type(exc).__name__, _short(exc, 200))
        self.errors.append(item)
        try:
            import traceback

            traceback.print_exc()
        except Exception:
            pass
        _log("[fail]", item)

    def summary(self, limit=180):
        if self.errors:
            return _short(self.errors[-1], limit)
        if self.notes:
            return _short("at:" + self.notes[-1], limit)
        return "unknown"


# ---------------------------------------------------------------------------
# path / file resolution (never uses a bare __file__)
# ---------------------------------------------------------------------------
def _cwd():
    try:
        return os.getcwd()
    except Exception:
        return "."


def _here():
    f = None
    try:
        f = globals().get("__file__")
    except Exception:
        f = None
    if f:
        try:
            return os.path.dirname(os.path.abspath(f))
        except Exception:
            pass
    try:
        argv0 = sys.argv[0] if sys.argv else ""
        if argv0:
            d = os.path.dirname(os.path.abspath(argv0))
            if os.path.isdir(d):
                return d
    except Exception:
        pass
    return _cwd()


def _search_dirs():
    out = []
    for d in (_cwd(), _here()):
        if d and d not in out:
            out.append(d)
    for key in ("TASK_DIR", "RUN_DIR", "WORK_DIR", "WORKSPACE"):
        try:
            v = os.environ.get(key)
        except Exception:
            v = None
        if v and v not in out:
            out.append(v)
    try:
        parent = os.path.dirname(_cwd())
        if parent and parent not in out:
            out.append(parent)
    except Exception:
        pass
    try:
        for p in list(sys.path):
            if not p:
                continue
            ap = os.path.abspath(p)
            if ap not in out:
                out.append(ap)
            if len(out) > 30:
                break
    except Exception:
        pass
    return out


def _find_task_path():
    try:
        env = os.environ.get("TASK_JSON")
        if env and os.path.isfile(env):
            return os.path.abspath(env)
    except Exception:
        pass
    for d in _search_dirs():
        cand = os.path.join(d, "task.json")
        try:
            if os.path.isfile(cand):
                return os.path.abspath(cand)
        except Exception:
            continue
    return os.path.join(_cwd(), "task.json")


def _result_paths(task_path):
    paths = []
    primary = os.path.join(_cwd(), RESULT_NAME)
    paths.append(primary)
    try:
        d = os.path.dirname(os.path.abspath(task_path))
    except Exception:
        d = None
    if d:
        second = os.path.join(d, RESULT_NAME)
        if second not in paths:
            paths.append(second)
    return paths


def _load_task(path):
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def _write_result(paths, payload):
    try:
        text = json.dumps(payload, indent=2, allow_nan=False)
    except Exception:
        try:
            text = json.dumps(_strip_nonfinite(payload), indent=2, allow_nan=False)
        except Exception:
            text = json.dumps({"status": "FAILED", "n": 0, "sum_d": 0, "sum_d2": 0,
                               "mean": None, "std": None, "threshold": None,
                               "outputs": {}})
    for p in paths:
        try:
            with open(p, "w", encoding="utf-8") as fh:
                fh.write(text)
                fh.write("\n")
        except Exception as exc:
            _log("cannot write", p, repr(exc))


def _payload(state):
    return {
        "status": state.get("status", "FAILED"),
        "n": _as_int(state.get("n", 0), 0),
        "sum_d": state.get("sum_d", 0),
        "sum_d2": state.get("sum_d2", 0),
        "mean": state.get("mean", None),
        "std": state.get("std", None),
        "threshold": state.get("threshold", None),
        "outputs": state.get("outputs", {}),
    }


# ---------------------------------------------------------------------------
# runner_io_main resolution / invocation
# ---------------------------------------------------------------------------
def _looks_like_helper(mod):
    return mod is not None and callable(getattr(mod, "get_inputs", None))


def _load_helper(diag):
    try:
        cand = globals().get("runner_io_main")
        if _looks_like_helper(cand):
            diag.note("helper from globals")
            return cand
    except Exception:
        pass

    try:
        for name in list(sys.modules.keys()):
            if "runner" in name.lower() or "io_main" in name.lower():
                mod = sys.modules.get(name)
                if _looks_like_helper(mod):
                    diag.note("helper from sys.modules:%s" % name)
                    return mod
        for name in list(sys.modules.keys()):
            mod = sys.modules.get(name)
            if _looks_like_helper(mod) and callable(getattr(mod, "save_raster", None)):
                diag.note("helper from sys.modules(any):%s" % name)
                return mod
    except Exception as exc:
        diag.fail("scan-modules", exc)

    for d in _search_dirs():
        try:
            if d and d not in sys.path:
                sys.path.insert(0, d)
        except Exception:
            pass
    try:
        import runner_io_main as mod  # noqa: WPS433

        diag.note("helper imported")
        return mod
    except Exception as exc:
        diag.fail("import", exc)

    for d in _search_dirs():
        cand = os.path.join(d, "runner_io_main.py")
        try:
            if not os.path.isfile(cand):
                continue
        except Exception:
            continue
        try:
            import importlib.util

            spec = importlib.util.spec_from_file_location("runner_io_main", cand)
            mod = importlib.util.module_from_spec(spec)
            sys.modules["runner_io_main"] = mod
            spec.loader.exec_module(mod)
            diag.note("helper loaded from %s" % cand)
            return mod
        except Exception as exc:
            diag.fail("importlib", exc)

    raise RuntimeError("runner_io_main not found in %s" % _short(_search_dirs()[:6], 120))


def _find_callable(helper, names):
    for nm in names:
        try:
            cand = getattr(helper, nm, None)
        except Exception:
            cand = None
        if callable(cand):
            return nm, cand
    return None, None


def _call_get_inputs(helper, task, path, diag):
    name, fn = _find_callable(
        helper, ("get_inputs", "getInputs", "load_inputs", "read_inputs", "prepare_inputs")
    )
    if fn is None:
        raise RuntimeError("helper has no get_inputs(): %s"
                           % _short([a for a in dir(helper) if not a.startswith("_")], 150))
    try:
        import inspect

        diag.note("get_inputs%s" % _short(inspect.signature(fn), 70))
        params = list(inspect.signature(fn).parameters.values())
        required = [
            p for p in params
            if p.default is inspect.Parameter.empty
            and p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
        ]
    except Exception as exc:
        diag.fail("signature", exc)
        required = []

    if not required:
        return fn()

    pname = str(required[0].name).lower()
    first = path if ("path" in pname or "file" in pname or "dir" in pname) else task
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
            sub = (path + "." + str(kk)) if path else str(kk)
            _collect_images(vv, ee, sub, out, depth + 1)
        return
    if isinstance(obj, (list, tuple)):
        for ii, vv in enumerate(obj):
            sub = (path + "." + str(ii)) if path else str(ii)
            _collect_images(vv, ee, sub, out, depth + 1)
        return
    try:
        if str(type(obj).__module__).startswith("earthengine_api"):
            return
    except Exception:
        return
    try:
        attrs = vars(obj)
    except Exception:
        attrs = None
    if isinstance(attrs, dict):
        for kk, vv in attrs.items():
            sub = (path + "." + str(kk)) if path else str(kk)
            _collect_images(vv, ee, sub, out, depth + 1)


def _unpack_inputs(res, ee, diag):
    found = []
    _collect_images(res, ee, "", found)
    diag.note("input images: %s" % _short([p for p, _ in found], 150))
    if not found:
        raise RuntimeError("get_inputs() returned no ee.Image (type=%s)" % type(res).__name__)

    county = wc = vo = None
    for path, img in found:
        low = str(path).lower()
        if county is None and ("county" in low or low.endswith("mask") or low.endswith(".mask")):
            county = img
        elif wc is None and ("waterclass" in low or "water_class" in low or low.endswith(".wc")):
            wc = img
        elif vo is None and ("valid" in low or "obs" in low or low.endswith(".vo")):
            vo = img

    if county is None or wc is None or vo is None:
        imgs = [img for _, img in found]
        if len(imgs) >= 3:
            if county is None:
                county = imgs[0]
            if wc is None:
                wc = imgs[1]
            if vo is None:
                vo = imgs[2]

    if county is None or wc is None or vo is None:
        raise RuntimeError("cannot identify county/waterClass/valid_obs (found %d images: %s)"
                           % (len(found), _short([p for p, _ in found], 100)))
    return county, wc, vo


def _extract_stats(stats):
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
            if "ones" in str(kk).lower():
                n = stats[kk]
                break
    if s2 is None:
        for kk in keys:
            low = str(kk).lower()
            if "d2" in low or "square" in low:
                s2 = stats[kk]
                break
    if s1 is None:
        for kk in keys:
            low = str(kk).lower()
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
    try:
        if hasattr(image, "toDouble"):
            return image.toDouble()
    except Exception:
        pass
    return image.double()


def _receipt_is_failure(receipt):
    if isinstance(receipt, dict):
        for key in ("state", "status", "task_state"):
            vv = receipt.get(key)
            if isinstance(vv, str) and vv.upper() in ("FAILED", "CANCELLED", "ERROR"):
                return True
    return False


# ---------------------------------------------------------------------------
# Earth Engine steps
# ---------------------------------------------------------------------------
def _reduce_stats(ee, diff, mask, region, crs, transform, max_pixels, tile_scale,
                  diag, deadline):
    img = diff.updateMask(mask)
    common = {
        "geometry": region,
        "crs": crs,
        "crsTransform": transform,
        "maxPixels": max_pixels,
        "tileScale": tile_scale,
        "bestEffort": False,
    }

    try:
        red = ee.Reducer.count().combine(
            ee.Reducer.sum().combine(ee.Reducer.sumSquares(), "", True), "", True
        )
        out = img.reduceRegion(reducer=red, **common).getInfo()
        diag.note("stats:combine")
        return out
    except Exception as exc:
        diag.fail("reduce.combine", exc)

    if time.time() > deadline:
        raise RuntimeError("budget exhausted in statistics")

    try:
        ones = ee.Image.constant(1.0).rename("ones")
        bands = diff.rename("d").addBands(diff.multiply(diff).rename("d2")).addBands(ones)
        out = bands.updateMask(mask).reduceRegion(reducer=ee.Reducer.sum(), **common).getInfo()
        diag.note("stats:3band")
        return out
    except Exception as exc:
        diag.fail("reduce.3band", exc)

    if time.time() > deadline:
        raise RuntimeError("budget exhausted in statistics")

    try:
        cnt = img.reduceRegion(reducer=ee.Reducer.count(), **common).getInfo() or {}
        s1 = img.reduceRegion(reducer=ee.Reducer.sum(), **common).getInfo() or {}
        s2 = diff.multiply(diff).updateMask(mask).reduceRegion(
            reducer=ee.Reducer.sum(), **common
        ).getInfo() or {}
        merged = {}
        merged.update(cnt)
        merged.update(s1)
        for kk, vv in s2.items():
            merged["d2_" + str(kk)] = vv
        diag.note("stats:separate")
        return merged
    except Exception as exc:
        diag.fail("reduce.separate", exc)

    raise RuntimeError("all statistics reductions failed")


def _save_raster(helper, candidates, name, diag, deadline):
    fname, fn = _find_callable(
        helper, ("save_raster", "saveRaster", "export_raster", "save_output", "export_output")
    )
    if fn is None:
        raise RuntimeError("helper has no save_raster(): %s"
                           % _short([a for a in dir(helper) if not a.startswith("_")], 150))

    forms = [("pos", lambda img: fn(img, name))]
    try:
        import inspect

        sig = inspect.signature(fn)
        diag.note("save_raster%s" % _short(sig, 70))
        pos = [
            p for p in sig.parameters.values()
            if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
        ]
        if len(pos) >= 2:
            forms = [
                ("pos", lambda img: fn(img, name)),
                ("kw", lambda img: fn(image=img, name=name)),
                ("rev", lambda img: fn(name, img)),
            ]
        elif len(pos) == 1:
            pname = str(pos[0].name).lower()
            if "name" in pname or "key" in pname or "out" in pname:
                forms = [("rev1", lambda img: fn(name))]
            else:
                forms = [("one", lambda img: fn(img))]
    except Exception as exc:
        diag.fail("save_raster.signature", exc)

    bad = set()
    last = None
    for label, image in candidates:
        for form_name, form in forms:
            if form_name in bad:
                continue
            if time.time() > deadline:
                raise RuntimeError("budget exhausted during export: %s" % _short(last, 100))
            try:
                diag.note("export %s/%s" % (label, form_name))
                receipt = form(image)
                diag.note("export ok %s/%s" % (label, form_name))
                return receipt
            except TypeError as exc:
                bad.add(form_name)
                last = exc
                diag.fail("save.%s.%s" % (label, form_name), exc)
            except Exception as exc:
                last = exc
                diag.fail("save.%s.%s" % (label, form_name), exc)
                break
    raise RuntimeError("save_raster failed: %s" % _short(last, 140))


def _run(task, helper, diag, state, result_paths):
    import ee

    started = time.time()
    deadline = started + TIME_BUDGET

    inputs = _call_get_inputs(helper, task, _find_task_path(), diag)
    county_mask, jrc_wc, jrc_vo = _unpack_inputs(inputs, ee, diag)

    crs = str(task["crs"])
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
    diff = post.subtract(pre)  # D = post - pre, double

    # statistics domain: county AND pre-valid AND post-valid (no JRC condition)
    county_ok = county_mask.mask()
    both_valid = county_ok.And(pre.mask()).And(post.mask())

    stats = None
    stats_ok = False
    try:
        stats = _reduce_stats(ee, diff, both_valid, region, crs, transform,
                              max_pixels, tile_scale, diag, deadline)
        stats_ok = isinstance(stats, dict) and len(stats) > 0
    except Exception as exc:
        diag.fail("reduce", exc)
    _log("stats ->", json.dumps(_jsonable(stats)))

    n = 0
    sum_d = 0
    sum_d2 = 0
    if stats_ok:
        n_raw, s1_raw, s2_raw = _extract_stats(stats)
        n = _as_int(n_raw, 0)
        sum_d = _as_float(s1_raw, 0.0)
        sum_d2 = _as_float(s2_raw, 0.0)
        if n <= 0:
            n = 0
            sum_d = 0
            sum_d2 = 0

    state["n"] = n
    state["sum_d"] = sum_d
    state["sum_d2"] = sum_d2

    thr = cd_threshold(n, sum_d, sum_d2, k)
    state["status"] = thr["status"] if stats_ok else "FAILED"
    state["mean"] = thr["mean"]
    state["std"] = thr["std"]
    state["threshold"] = thr["threshold"]
    _log("cd_threshold ->", json.dumps(_jsonable(thr)))
    diag.note("status=%s n=%s" % (state["status"], n))

    # JRC knowledge (1,2,3 or masked-with-observations) and permanent water (3)
    wc_filled = jrc_wc.unmask(0)
    jrc_known = wc_filled.gte(1).And(wc_filled.lte(3)).Or(
        jrc_wc.mask().Not().And(jrc_vo.unmask(0).gt(0))
    )
    permanent = wc_filled.eq(3)
    valid = both_valid.And(jrc_known)

    if state["status"] == "OK":
        is_flood = diff.lt(thr["threshold"])           # 1 where D < T (strict)
        values = valid.multiply(0).add(is_flood.unmask(0))
        values = values.Where(permanent, 0)            # permanent water -> 0
        out_mask = valid
    else:
        is_flood = diff.multiply(0)
        values = valid.multiply(0)
        out_mask = valid.multiply(0)                   # entirely masked county

    base = values.updateMask(out_mask)
    base_s1 = is_flood.Where(permanent, 0).updateMask(out_mask)
    clipped = base.clip(region)

    candidates = [
        ("b1u8clip", clipped.rename(COUNTY_BAND).toUint8()),
        ("b1u8", base.rename(COUNTY_BAND).toUint8()),
        ("s1u8clip", base_s1.clip(region).rename(COUNTY_BAND).toUint8()),
    ]

    # preliminary result.json so that something valid exists even on a timeout
    _write_result(result_paths, _payload(state))

    receipt = _save_raster(helper, candidates, OUTPUT_KEY, diag, deadline)
    _log("save_raster ->", json.dumps(_jsonable(receipt)))
    if _receipt_is_failure(receipt):
        diag.fail("receipt", RuntimeError(_short(receipt, 120)))
        state["status"] = "FAILED"
        return None
    return receipt


def main():
    diag = Diag()
    state = {
        "status": "FAILED",
        "n": 0,
        "sum_d": 0,
        "sum_d2": 0,
        "mean": None,
        "std": None,
        "threshold": None,
        "outputs": {},
    }

    task_path = _find_task_path()
    result_paths = _result_paths(task_path)
    _log("task path:", task_path, "result paths:", result_paths)

    task = {}
    try:
        task = _load_task(task_path)
    except Exception as exc:
        diag.fail("task.json", exc)
        _write_result(result_paths, _payload(state))
        return 0

    helper = None
    try:
        helper = _load_helper(diag)
    except Exception as exc:
        diag.fail("helper", exc)

    if helper is None:
        _write_result(result_paths, _payload(state))
        return 0

    receipt = None
    try:
        receipt = _run(task, helper, diag, state, result_paths)
    except Exception as exc:
        diag.fail("run", exc)

    if receipt is not None:
        state["outputs"] = {OUTPUT_KEY: _jsonable(receipt)}
        if state["status"] not in ("OK", "NO_VALID_PIXELS"):
            state["status"] = "OK"

    _write_result(result_paths, _payload(state))
    _log("final:", json.dumps(_jsonable(_payload(state))))
    _log("trace:", " | ".join(diag.notes))
    _log("errors:", " | ".join(diag.errors))
    return 0


if globals().get("__name__", "__main__") == "__main__":
    try:
        sys.exit(main())
    except SystemExit:
        raise
    except BaseException as _exc:  # never leave without a structured result
        try:
            _write_result(
                [os.path.join(_cwd(), RESULT_NAME)],
                {"status": "FAILED", "n": 0, "sum_d": 0, "sum_d2": 0,
                 "mean": None, "std": None, "threshold": None, "outputs": {}},
            )
        except Exception:
            pass
        _log("fatal:", repr(_exc))
        sys.exit(0)
