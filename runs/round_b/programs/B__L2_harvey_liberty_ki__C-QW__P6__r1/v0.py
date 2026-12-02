"""L2 Kittler pre/post flood workflow (contract: kittler_main).

Importing this module is inert: it performs no Earth Engine call and no I/O.
The pure function kittler_split() is defined at module top level; the main
workflow runs only under `if __name__ == "__main__":`.
"""

from __future__ import annotations

import math


def _class_variance_direct(counts, centres, start, stop, class_total):
    """Two-pass, fsum-based count-weighted population variance of counts[start:stop]."""
    mean = math.fsum(counts[i] * centres[i] for i in range(start, stop)) / class_total
    return math.fsum(counts[i] * (centres[i] - mean) ** 2 for i in range(start, stop)) / class_total


def kittler_split(counts, bin_edges, threshold_range):
    """Kittler-Foley minimum-error threshold split over a fixed histogram.

    Pure function: no Earth Engine calls, no file or network I/O.

    counts:          B finite nonnegative counts (fractional counts allowed), B >= 1.
    bin_edges:       B + 1 strictly increasing finite bin edges.
    threshold_range: inclusive [lo, hi]; only splits s with lo <= bin_edges[s+1] <= hi
                     are candidates.

    For each candidate s, class 0 holds bins 0..s and class 1 holds bins s+1..B-1.
    Per class: count share P, count-weighted mean, population variance (no sample
    correction). A candidate is invalid when a class is empty or has non-positive
    variance; equivalently (and applied directly here) when fewer than two of the
    class bins have a positive count.

    Objective: J = 1 + 2[P0 ln(s0) + P1 ln(s1)] - 2[P0 ln(P0) + P1 ln(P1)].
    Tie rule: choose the smallest s with J(s) <= J_min + 1e-12.
    threshold = bin_edges[s+1] (s is the last bin of class 0).

    Returns a dict with exactly the keys: status, split_index, threshold, criterion.
    """
    c = [float(v) for v in counts]
    e = [float(v) for v in bin_edges]
    b = len(c)
    if b < 1:
        raise ValueError("counts must contain at least one bin")
    if len(e) != b + 1:
        raise ValueError("bin_edges must contain exactly len(counts) + 1 edges")
    for v in c:
        if not math.isfinite(v) or v < 0.0:
            raise ValueError("counts must be finite and nonnegative")
    for v in e:
        if not math.isfinite(v):
            raise ValueError("bin_edges must be finite")
    for i in range(b):
        if e[i + 1] <= e[i]:
            raise ValueError("bin_edges must be strictly increasing")
    lo = float(threshold_range[0])
    hi = float(threshold_range[1])

    no_split = {"status": "NO_VALID_SPLIT", "split_index": None,
                "threshold": None, "criterion": None}

    centres = [0.5 * (e[i] + e[i + 1]) for i in range(b)]
    total = math.fsum(c)
    if total <= 0.0:
        return dict(no_split)

    # Shift centres by the global weighted mean for numerically stable prefix sums.
    gmean = math.fsum(ci * xi for ci, xi in zip(c, centres)) / total
    xs = [xi - gmean for xi in centres]

    pref_n = [0.0] * (b + 1)
    pref_s = [0.0] * (b + 1)
    pref_q = [0.0] * (b + 1)
    pref_pos = [0] * (b + 1)
    for i in range(b):
        pref_n[i + 1] = pref_n[i] + c[i]
        pref_s[i + 1] = pref_s[i] + c[i] * xs[i]
        pref_q[i + 1] = pref_q[i] + c[i] * xs[i] * xs[i]
        pref_pos[i + 1] = pref_pos[i] + (1 if c[i] > 0.0 else 0)

    cand_s = []
    cand_edge = []
    cand_j = []
    for s in range(b - 1):
        right_edge = e[s + 1]
        if right_edge < lo or right_edge > hi:
            continue
        n0 = pref_n[s + 1]
        n1 = total - n0
        pos0 = pref_pos[s + 1]
        pos1 = pref_pos[b] - pos0
        # Empty class or non-positive variance <=> fewer than two positive-count bins.
        if pos0 < 2 or pos1 < 2:
            continue
        p0 = n0 / total
        p1 = n1 / total
        m0 = pref_s[s + 1] / n0
        m1 = (pref_s[b] - pref_s[s + 1]) / n1
        var0 = pref_q[s + 1] / n0 - m0 * m0
        var1 = (pref_q[b] - pref_q[s + 1]) / n1 - m1 * m1
        if var0 <= 0.0 or var1 <= 0.0:
            # Guard against floating-point cancellation in the prefix sums; the
            # positive-bin rule above already established positive true variances.
            var0 = _class_variance_direct(c, xs, 0, s + 1, n0)
            var1 = _class_variance_direct(c, xs, s + 1, b, n1)
            if var0 <= 0.0 or var1 <= 0.0:
                continue
        j = (1.0
             + 2.0 * (p0 * (0.5 * math.log(var0)) + p1 * (0.5 * math.log(var1)))
             - 2.0 * (p0 * math.log(p0) + p1 * math.log(p1)))
        cand_s.append(s)
        cand_edge.append(right_edge)
        cand_j.append(j)

    if not cand_s:
        return dict(no_split)

    j_min = min(cand_j)
    for i in range(len(cand_s)):
        if cand_j[i] <= j_min + 1e-12:
            return {"status": "OK",
                    "split_index": int(cand_s[i]),
                    "threshold": float(cand_edge[i]),
                    "criterion": float(cand_j[i])}
    return dict(no_split)


def _load_task():
    import json
    from pathlib import Path
    return json.loads(Path("task.json").read_text(encoding="utf-8"))


def _histogram_layout(cfg):
    h = cfg["histogram"]
    hmin = float(h["min"])
    hmax = float(h["max"])
    nbins = int(h["bins"])
    edges = [hmin + i * (hmax - hmin) / nbins for i in range(nbins + 1)]
    return edges, hmin, hmax, nbins


def _window_geometry(ee, cfg):
    tr = cfg["window_transform"]
    left = float(tr[2])
    top = float(tr[5])
    right = left + float(cfg["width"]) * float(tr[0])
    bottom = top + float(cfg["height"]) * float(tr[4])
    return ee.Geometry.Rectangle([left, bottom, right, top],
                                 proj=ee.Projection(cfg["crs"]), geodesic=False)


def _reduction_args(cfg, geometry):
    return {"geometry": geometry,
            "crs": cfg["crs"],
            "crsTransform": cfg["window_transform"],
            "maxPixels": int(cfg["max_pixels"]),
            "tileScale": int(cfg["tile_scale"]),
            "bestEffort": False}


def _parse_histogram(raw, hmin, hmax, nbins):
    """Convert a fixedHistogram reduction result into nbins float counts.

    Missing/null/empty results become all-zero counts; a malformed non-empty
    histogram raises an error.
    """
    if raw is None:
        return [0.0] * nbins
    if not isinstance(raw, (list, tuple)):
        raise ValueError("malformed histogram reduction result")
    if len(raw) == 0:
        return [0.0] * nbins
    counts = [0.0] * nbins
    span = hmax - hmin
    for pair in raw:
        if not isinstance(pair, (list, tuple)) or len(pair) != 2:
            raise ValueError("malformed histogram entry")
        left = float(pair[0])
        value = float(pair[1])
        if not math.isfinite(left) or not math.isfinite(value) or value < 0.0:
            raise ValueError("malformed histogram entry values")
        index = int(round((left - hmin) * nbins / span))
        if index < 0 or index >= nbins:
            raise ValueError("histogram bin edge outside the fixed range")
        counts[index] = value
    return counts


def main():
    import json
    from pathlib import Path

    import ee
    import runner_io_s24 as rio

    cfg = _load_task()
    inputs = rio.get_inputs()
    county = inputs["county_mask"]
    waterclass = inputs["jrc_waterclass"]
    valid_obs = inputs["jrc_valid_obs"]

    edges, hmin, hmax, nbins = _histogram_layout(cfg)
    geometry = _window_geometry(ee, cfg)
    reducer = ee.Reducer.fixedHistogram(hmin, hmax, nbins, False).unweighted()

    # JRC known: waterClass in {1,2,3} OR (waterClass masked AND valid_obs > 0).
    known = (waterclass.eq(1).Or(waterclass.eq(2)).Or(waterclass.eq(3)).unmask(0)
             .Or(waterclass.mask().Not().And(valid_obs.gt(0)).unmask(0)))
    # Permanent water: waterClass == 3 (masked treated as not permanent).
    permanent = waterclass.eq(3).unmask(0)

    dates = {}
    waters = {}
    for date in ("pre", "post"):
        vv = ee.Image(cfg[date + "_id"]).select("VV").toDouble().updateMask(county)
        reduction = vv.reduceRegion(reducer=reducer,
                                    **_reduction_args(cfg, geometry)).getInfo()
        raw = reduction.get("VV") if isinstance(reduction, dict) else None
        counts = _parse_histogram(raw, hmin, hmax, nbins)
        split = kittler_split(counts, edges, cfg["threshold_range"])
        if split["status"] == "OK":
            waters[date] = vv.lt(split["threshold"])
        else:
            # Entirely masked inside the county for a date without a result.
            waters[date] = ee.Image.constant(0).updateMask(ee.Image.constant(0))
        recorded = []
        for v in counts:
            r = round(v)
            recorded.append(int(r) if abs(v - r) <= 1e-6 else float(v))
        dates[date] = {
            "status": split["status"],
            "split_index": None if split["split_index"] is None else int(split["split_index"]),
            "threshold": None if split["threshold"] is None else float(split["threshold"]),
            "criterion": None if split["criterion"] is None else float(split["criterion"]),
            "histogram_counts": recorded,
        }

    # Flood = post_water AND NOT pre_water AND NOT permanent, defined only where
    # county, both VV observations, JRC known and both thresholds are valid.
    flood = (waters["post"]
             .And(waters["pre"].Not())
             .And(permanent.Not())
             .updateMask(known))

    outputs = {
        "pre_water": rio.save_raster(waters["pre"], "pre_water"),
        "post_water": rio.save_raster(waters["post"], "post_water"),
        "flood": rio.save_raster(flood, "flood"),
    }

    both_ok = dates["pre"]["status"] == "OK" and dates["post"]["status"] == "OK"
    completed = all(isinstance(r, dict) and r.get("status") == "completed"
                    for r in outputs.values())
    status = "OK" if (both_ok and completed) else "NO_VALID_SPLIT"

    result = {"task_id": cfg["task_id"], "status": status,
              "pre": dates["pre"], "post": dates["post"], "outputs": outputs}
    Path("result.json").write_text(json.dumps(result, allow_nan=False), encoding="utf-8")
    print("DONE", cfg["task_id"], status)


if __name__ == "__main__":
    main()
