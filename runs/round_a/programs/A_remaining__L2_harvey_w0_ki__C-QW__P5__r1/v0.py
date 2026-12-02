"""L2 global Kittler pre/post flood workflow (task.json window and scenes).

Module import is side-effect free: no Earth Engine initialisation, no file or
network I/O.  The pure function `kittler_split` performs the two-class
Kittler-Sidler minimum-criterion threshold selection from a fixed histogram and
never touches GEE.  The main flow lives behind `if __name__ == "__main__":`.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import ee

import runner_io_s24 as rio

OK = "OK"
NO_VALID_SPLIT = "NO_VALID_SPLIT"
TIE_EPS = 1e-12


# --------------------------------------------------------------------------
# pure function (no GEE, no I/O)
# --------------------------------------------------------------------------
def kittler_split(counts, bin_edges, threshold_range):
    """Kittler-Sidler two-class split of a fixed histogram.

    counts           : B finite nonnegative (possibly fractional) bin counts
    bin_edges        : B+1 strictly increasing finite edges
    threshold_range  : inclusive [lo, hi] on candidate edges

    Candidate splits are s = 0..B-2 with lo <= bin_edges[s+1] <= hi.  Class 0
    holds bins 0..s, class 1 holds bins s+1..B-1.  Per class: count share P,
    count-weighted mean and population variance (no sample correction).  A
    candidate is invalid when a class is empty or when its variance is
    non-positive, the latter decided exactly by "fewer than two bins of that
    class have a positive count" (no variance floor, no floating-point test
    against zero).

    J = 1 + 2[P0*ln(sigma0) + P1*ln(sigma1)] - 2[P0*ln(P0) + P1*ln(P1)]
    The smallest s with J(s) <= min(J) + 1e-12 wins; threshold = edges[s+1].

    Returns exactly {'status', 'split_index', 'threshold', 'criterion'};
    the three numerical fields are None for NO_VALID_SPLIT.
    """
    if counts is None or bin_edges is None or threshold_range is None:
        raise ValueError("counts, bin_edges and threshold_range are required")

    counts = list(counts)
    edges = list(bin_edges)
    b = len(counts)
    if b < 1:
        raise ValueError("counts must contain at least one bin")
    if len(edges) != b + 1:
        raise ValueError("bin_edges must contain exactly len(counts) + 1 edges")

    values = []
    for c in counts:
        cv = float(c)
        if not math.isfinite(cv):
            raise ValueError("counts must be finite")
        if cv < 0.0:
            raise ValueError("counts must be nonnegative")
        values.append(cv)

    edges = [float(e) for e in edges]
    for i in range(b + 1):
        if not math.isfinite(edges[i]):
            raise ValueError("bin_edges must be finite")
        if i > 0 and not edges[i] > edges[i - 1]:
            raise ValueError("bin_edges must be strictly increasing")

    rng = list(threshold_range)
    if len(rng) != 2:
        raise ValueError("threshold_range must be an inclusive [lo, hi] pair")
    lo = float(rng[0])
    hi = float(rng[1])
    if not math.isfinite(lo) or not math.isfinite(hi) or lo > hi:
        raise ValueError("threshold_range must be finite with lo <= hi")

    # bin centres x_i = (edge_i + edge_(i+1)) / 2
    centres = [(edges[i] + edges[i + 1]) / 2.0 for i in range(b)]

    total = float(sum(values))
    candidates = []          # list of (s, J)
    n0 = 0.0                 # running class-0 count
    pos0 = 0                 # running number of positive-count class-0 bins
    for s in range(b - 1):
        n0 += values[s]
        if values[s] > 0.0:
            pos0 += 1
        edge = edges[s + 1]
        if edge < lo or edge > hi:
            continue
        n1 = total - n0
        if n0 <= 0.0 or n1 <= 0.0:
            continue                       # empty class -> invalid
        pos1 = 0
        for i in range(s + 1, b):
            if values[i] > 0.0:
                pos1 += 1
        if pos0 < 2 or pos1 < 2:
            continue                       # non-positive variance -> invalid

        m0 = sum(values[i] * centres[i] for i in range(s + 1)) / n0
        m1 = sum(values[i] * centres[i] for i in range(s + 1, b)) / n1
        v0 = sum(values[i] * (centres[i] - m0) ** 2 for i in range(s + 1)) / n0
        v1 = sum(values[i] * (centres[i] - m1) ** 2 for i in range(s + 1, b)) / n1
        if not (v0 > 0.0) or not (v1 > 0.0):
            continue

        p0 = n0 / total
        p1 = n1 / total
        j = (1.0
             + 2.0 * (p0 * math.log(math.sqrt(v0)) + p1 * math.log(math.sqrt(v1)))
             - 2.0 * (p0 * math.log(p0) + p1 * math.log(p1)))
        candidates.append((s, j))

    if not candidates:
        return {"status": NO_VALID_SPLIT, "split_index": None,
                "threshold": None, "criterion": None}

    j_min = min(j for _, j in candidates)
    chosen = None
    chosen_j = None
    for s, j in candidates:                # candidates are in increasing s order
        if j <= j_min + TIE_EPS:
            chosen = s
            chosen_j = j
            break

    return {"status": OK, "split_index": int(chosen),
            "threshold": float(edges[chosen + 1]), "criterion": float(chosen_j)}


# --------------------------------------------------------------------------
# small JSON / histogram helpers (no GEE calls)
# --------------------------------------------------------------------------
def _json_number(value):
    """JSON-safe number: ints stay ints, other finite values stay floats."""
    if value is None:
        return None
    f = float(value)
    if math.isfinite(f) and f.is_integer() and abs(f) < 9.0e15:
        return int(f)
    return f


def _select_band(payload, band):
    if payload is None:
        return None
    if isinstance(payload, dict):
        if len(payload) == 0:
            return None
        if band in payload:
            return payload[band]
        if len(payload) == 1:
            return list(payload.values())[0]
        raise ValueError("ambiguous fixedHistogram reducer output: %r" % (list(payload),))
    raise ValueError("malformed reduction result: %r" % (payload,))


def _parse_histogram(raw, nbins, hmin, hmax):
    """Map fixedHistogram [left_edge, count] pairs onto nbins zero-based counts.

    Missing/null/empty reduction results give all-zero counts; a malformed
    non-empty histogram raises.
    """
    if raw is None:
        return [0] * nbins
    if not isinstance(raw, (list, tuple)):
        raise ValueError("malformed histogram payload: %r" % (raw,))
    if len(raw) == 0:
        return [0] * nbins
    step = (hmax - hmin) / float(nbins)
    counts = [0] * nbins
    for entry in raw:
        if not isinstance(entry, (list, tuple)) or len(entry) != 2:
            raise ValueError("malformed histogram entry: %r" % (entry,))
        left, count = entry[0], entry[1]
        if left is None or count is None:
            raise ValueError("malformed histogram entry: %r" % (entry,))
        left = float(left)
        count = float(count)
        if not math.isfinite(left) or not math.isfinite(count):
            raise ValueError("non-finite histogram entry: %r" % (entry,))
        if count < 0.0:
            raise ValueError("negative histogram count: %r" % (entry,))
        idx = int(round((left - hmin) / step))
        if idx < 0 or idx >= nbins:
            raise ValueError("histogram edge outside the fixed range: %r" % (entry,))
        counts[idx] = count
    return counts


def _window_region(task):
    """Axis-aligned window rectangle built from the frozen affine grid."""
    a, b, c, d, e, f = [float(v) for v in task["window_transform"]]
    w = int(task["width"])
    h = int(task["height"])
    xs = [c, a * w + c, a * w + b * h + c, b * h + c]
    ys = [f, d * w + f, d * w + e * h + f, e * h + f]
    coords = [min(xs), min(ys), max(xs), max(ys)]
    return ee.Geometry.Rectangle(coords, proj=ee.Projection(task["crs"]), geodesic=False)


def _fully_masked(name):
    """One-band image with no valid pixels anywhere (unknown everywhere)."""
    return ee.Image.constant(0).updateMask(ee.Image.constant(0)).rename(name)


def main():
    task = json.loads(Path("task.json").read_text(encoding="utf-8"))

    inputs = rio.get_inputs()                     # first Earth Engine call
    county = inputs["county_mask"]
    waterclass = inputs["jrc_waterclass"]
    valid_obs = inputs["jrc_valid_obs"]

    region = _window_region(task)
    hist = task["histogram"]
    hmin = float(hist["min"])
    hmax = float(hist["max"])
    nbins = int(hist["bins"])
    edges = [hmin + i * (hmax - hmin) / float(nbins) for i in range(nbins + 1)]
    reducer = ee.Reducer.fixedHistogram(hmin, hmax, nbins, False).unweighted()
    reduction_args = {
        "geometry": region,
        "crs": task["crs"],
        "crsTransform": task["window_transform"],
        "maxPixels": int(task["max_pixels"]),
        "tileScale": int(task["tile_scale"]),
        "bestEffort": False,
    }

    # JRC distinctions: known, explicitly unknown, permanent water.
    known = (waterclass.eq(1).Or(waterclass.eq(2)).Or(waterclass.eq(3)).unmask(0)
             .Or(waterclass.mask().Not().And(valid_obs.gt(0)).unmask(0)))
    permanent = waterclass.eq(3).unmask(0)

    images = {}
    results = {}
    for date in ("pre", "post"):
        vv = ee.Image(task[date + "_id"]).select("VV").toDouble().updateMask(county)
        images[date] = vv
        payload = vv.reduceRegion(reducer=reducer, **reduction_args).getInfo()
        counts = _parse_histogram(_select_band(payload, "VV"), nbins, hmin, hmax)
        counts = [_json_number(c) for c in counts]
        split = kittler_split(counts, edges, list(task["threshold_range"]))
        results[date] = {
            "status": split["status"],
            "split_index": _json_number(split["split_index"]),
            "threshold": None if split["threshold"] is None else float(split["threshold"]),
            "criterion": None if split["criterion"] is None else float(split["criterion"]),
            "histogram_counts": counts,
        }
        print(date, results[date]["status"], results[date]["split_index"],
              results[date]["threshold"], results[date]["criterion"], flush=True)

    # Water per date: VV < threshold, defined on every county pixel valid that date.
    waters = {}
    for date in ("pre", "post"):
        entry = results[date]
        if entry["status"] == OK and entry["threshold"] is not None:
            waters[date] = images[date].lt(entry["threshold"])
        else:
            waters[date] = _fully_masked(date + "_water")

    # Flood: post AND NOT pre AND NOT permanent, defined only where county, both
    # VV observations, JRC known and both thresholds are valid.
    flood_mask = waters["post"].mask().And(waters["pre"].mask()).And(known)
    flood = (waters["post"].And(waters["pre"].Not()).And(permanent.Not())
             .updateMask(flood_mask).rename("flood"))

    outputs = {
        "pre_water": rio.save_raster(waters["pre"], "pre_water"),
        "post_water": rio.save_raster(waters["post"], "post_water"),
        "flood": rio.save_raster(flood, "flood"),
    }

    exports_completed = all(isinstance(r, dict) and r.get("status") == "completed"
                            for r in outputs.values())
    top_status = OK if (results["pre"]["status"] == OK
                        and results["post"]["status"] == OK
                        and exports_completed) else NO_VALID_SPLIT

    result = {
        "task_id": task["task_id"],
        "status": top_status,
        "pre": results["pre"],
        "post": results["post"],
        "outputs": outputs,
    }
    Path("result.json").write_text(json.dumps(result, allow_nan=False, indent=2),
                                   encoding="utf-8")
    print("RESULT", top_status,
          "pre", results["pre"]["status"], results["pre"]["split_index"],
          results["pre"]["threshold"], results["pre"]["criterion"],
          "post", results["post"]["status"], results["post"]["split_index"],
          results["post"]["threshold"], results["post"]["criterion"], flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
