"""solution.py - L2 global Kittler pre/post flood workflow.

Importing this module does not initialise Earth Engine and does not run the
workflow; the flow lives behind the __main__ guard. kittler_split() is a pure
function (no GEE, no file/network I/O) that receives the actual GEE histogram
counts and whose return value drives both the result record and the
classification.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import runner_io_s24 as rio

_OK = "OK"
_NO_VALID_SPLIT = "NO_VALID_SPLIT"


def kittler_split(counts, bin_edges, threshold_range):
    """Pure Kittler minimum-error two-class split over a fixed histogram.

    counts:           B finite nonnegative counts (fractional allowed), B >= 1
    bin_edges:        B+1 strictly increasing finite bin edges
    threshold_range:  inclusive [lo, hi]; candidate splits s are restricted to
                      lo <= bin_edges[s+1] <= hi

    Returns a dict with exactly the keys status, split_index, threshold and
    criterion. For NO_VALID_SPLIT the three numerical fields are None.
    """
    try:
        c = [float(v) for v in counts]
        e = [float(v) for v in bin_edges]
        lo = float(threshold_range[0])
        hi = float(threshold_range[1])
    except (TypeError, ValueError, IndexError, KeyError):
        raise ValueError("counts/bin_edges/threshold_range must be numeric")

    B = len(c)
    if B < 1:
        raise ValueError("counts must contain at least one bin")
    if len(e) != B + 1:
        raise ValueError("bin_edges must contain exactly len(counts) + 1 edges")
    if any((not math.isfinite(v)) or v < 0.0 for v in c):
        raise ValueError("counts must be finite and nonnegative")
    if any(not math.isfinite(v) for v in e):
        raise ValueError("bin_edges must be finite")
    if any(e[i + 1] <= e[i] for i in range(B)):
        raise ValueError("bin_edges must be increasing")
    if not math.isfinite(lo) or not math.isfinite(hi) or lo > hi:
        raise ValueError("threshold_range must be finite with lo <= hi")

    no_split = {"status": _NO_VALID_SPLIT, "split_index": None,
                "threshold": None, "criterion": None}

    def stats(idxs):
        # A class has zero (non-positive) variance exactly when fewer than two
        # of its bins have a positive count; decide validity by that rule.
        pos = sum(1 for i in idxs if c[i] > 0.0)
        n = sum(c[i] for i in idxs)
        if pos < 2 or not n > 0.0:
            return None
        x = [0.5 * (e[i] + e[i + 1]) for i in idxs]
        w = [c[i] for i in idxs]
        m = sum(wi * xi for wi, xi in zip(w, x)) / n
        v = sum(wi * (xi - m) ** 2 for wi, xi in zip(w, x)) / n  # population variance
        if not v > 0.0:
            return None
        return (n, v)

    total = sum(c)
    if not total > 0.0:
        return no_split

    def candidate(s):
        if not (lo <= e[s + 1] <= hi):
            return None
        a = stats(range(0, s + 1))       # class 0: bins 0..s
        b = stats(range(s + 1, B))       # class 1: bins s+1..B-1
        if a is None or b is None:
            return None
        p0 = a[0] / total
        p1 = b[0] / total
        j = (1.0
             + 2.0 * (p0 * math.log(math.sqrt(a[1])) + p1 * math.log(math.sqrt(b[1])))
             - 2.0 * (p0 * math.log(p0) + p1 * math.log(p1)))
        return (s, j)

    cands = [t for t in (candidate(s) for s in range(B - 1)) if t is not None]
    if len(cands) == 0:
        return no_split
    j_min = min(t[1] for t in cands)
    split_index, criterion = [t for t in cands if t[1] <= j_min + 1e-12][0]
    return {"status": _OK,
            "split_index": int(split_index),
            "threshold": float(e[split_index + 1]),
            "criterion": float(criterion)}


def _window_geometry(ee, cfg):
    """Axis-aligned window rectangle built from the frozen affine grid."""
    tr = [float(v) for v in cfg["window_transform"]]
    width = int(cfg["width"])
    height = int(cfg["height"])
    x_min = tr[2]
    y_max = tr[5]
    x_max = x_min + tr[0] * width
    y_min = y_max + tr[4] * height
    return ee.Geometry.Rectangle([x_min, y_min, x_max, y_max],
                                 proj=ee.Projection(cfg["crs"]), geodesic=False)


def _reduction_kwargs(cfg, geometry):
    return {"geometry": geometry,
            "crs": cfg["crs"],
            "crsTransform": cfg["window_transform"],
            "maxPixels": int(cfg["max_pixels"]),
            "tileScale": int(cfg["tile_scale"]),
            "bestEffort": False}


def _histogram_layout(cfg):
    spec = cfg["histogram"]
    hmin = float(spec["min"])
    hmax = float(spec["max"])
    hbins = int(spec["bins"])
    step = (hmax - hmin) / hbins
    edges = [hmin + i * step for i in range(hbins + 1)]
    return hmin, step, hbins, edges


def _counts_from_payload(payload, band, hmin, step, hbins):
    """Convert one fixedHistogram reduction payload to hbins counts.

    Missing/null/empty reduction results become all-zero counts; a malformed
    non-empty histogram is an error.
    """
    counts = [0] * hbins
    if payload is None:
        return counts
    if not isinstance(payload, dict):
        raise ValueError("malformed histogram reduction payload")
    raw = payload.get(band)
    if raw is None:
        return counts
    if not isinstance(raw, (list, tuple)):
        raise ValueError("malformed histogram payload")
    if len(raw) == 0:
        return counts
    for entry in raw:
        if not isinstance(entry, (list, tuple)) or len(entry) != 2:
            raise ValueError("malformed histogram entry")
        try:
            left = float(entry[0])
            count = float(entry[1])
        except (TypeError, ValueError):
            raise ValueError("malformed histogram entry values") from None
        if not math.isfinite(left) or not math.isfinite(count) or count < 0.0:
            raise ValueError("malformed histogram entry values")
        index = int(round((left - hmin) / step))
        if index < 0 or index >= hbins or abs(left - (hmin + index * step)) > 1e-6 * abs(step):
            raise ValueError("histogram bin edge outside the fixed layout")
        rounded = int(round(count))
        counts[index] = rounded if abs(count - rounded) <= 1e-9 else count
    return counts


def main():
    cfg = json.loads(Path("task.json").read_text(encoding="utf-8"))
    import ee

    inputs = rio.get_inputs()
    county = inputs["county_mask"]
    waterclass = inputs["jrc_waterclass"]
    valid_obs = inputs["jrc_valid_obs"]

    geometry = _window_geometry(ee, cfg)
    hmin, step, hbins, edges = _histogram_layout(cfg)
    spec = cfg["histogram"]
    reducer = ee.Reducer.fixedHistogram(float(spec["min"]), float(spec["max"]),
                                        hbins, False).unweighted()

    vv = {}
    records = {}
    for date in ("pre", "post"):
        image = ee.Image(cfg[date + "_id"]).select("VV")  # already dB, mask preserved
        vv[date] = image
        payload = (image.updateMask(county)  # county + VV observation masks only
                   .reduceRegion(reducer=reducer, **_reduction_kwargs(cfg, geometry))
                   .getInfo())
        counts = _counts_from_payload(payload, "VV", hmin, step, hbins)
        split = kittler_split(counts, edges, cfg["threshold_range"])
        records[date] = {"status": split["status"],
                         "split_index": split["split_index"],
                         "threshold": split["threshold"],
                         "criterion": split["criterion"],
                         "histogram_counts": counts}

    blank = ee.Image.constant(0).updateMask(ee.Image.constant(0))  # entirely masked

    water = {}
    for date in ("pre", "post"):
        if records[date]["status"] == _OK:
            # water = VV < threshold (equality is non-water), defined on every
            # county pixel valid on that date; not selfMasked.
            water[date] = vv[date].lt(records[date]["threshold"]).updateMask(county)
        else:
            water[date] = blank

    # JRC known: waterClass in {1,2,3} OR (waterClass masked AND valid_obs > 0)
    known = (waterclass.eq(1).Or(waterclass.eq(2)).Or(waterclass.eq(3)).unmask(0)
             .Or(waterclass.mask().Not().And(valid_obs.gt(0)).unmask(0)))
    permanent = waterclass.eq(3).unmask(0)

    if records["pre"]["status"] == _OK and records["post"]["status"] == _OK:
        domain = county.mask().And(vv["pre"].mask()).And(vv["post"].mask()).And(known)
        flood = (water["post"].And(water["pre"].Not()).And(permanent.Not())
                 .updateMask(domain))
    else:
        flood = blank

    outputs = {"pre_water": rio.save_raster(water["pre"], "pre_water"),
               "post_water": rio.save_raster(water["post"], "post_water"),
               "flood": rio.save_raster(flood, "flood")}

    dates_ok = (records["pre"]["status"] == _OK) and (records["post"]["status"] == _OK)
    exports_ok = all(isinstance(r, dict) and r.get("status") == "completed"
                     for r in outputs.values())
    status = _OK if (dates_ok and exports_ok) else _NO_VALID_SPLIT

    result = {"task_id": cfg["task_id"], "status": status,
              "pre": records["pre"], "post": records["post"], "outputs": outputs}
    Path("result.json").write_text(json.dumps(result, allow_nan=False), encoding="utf-8")
    print("SOLUTION_DONE", cfg["task_id"], status)


if __name__ == "__main__":
    main()
