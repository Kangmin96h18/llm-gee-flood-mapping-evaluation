"""Solution for the L2 task: global Kittler pre/post flood workflow.

Reads task.json, obtains the county and raw JRC inputs through
runner_io_s24.get_inputs(), computes one fixed histogram per Sentinel-1 date
over the full frozen window rectangle, applies the pure Kittler-Illingworth
split (kittler_split), classifies water per date with the returned threshold,
derives flood extent with the JRC constraints, exports the three allowed
rasters via runner_io_s24.save_raster and writes result.json.

Importing this module performs no GEE initialisation and no I/O beyond
nothing; the workflow runs only under __main__.
"""

from __future__ import annotations

import json
import math
from pathlib import Path


def kittler_split(counts, bin_edges, threshold_range):
    """Pure Kittler-Illingworth two-class split of a fixed histogram.

    Args:
        counts: B finite nonnegative counts (fractional counts allowed), B >= 1.
        bin_edges: B + 1 increasing finite bin edges.
        threshold_range: inclusive [lo, hi] for candidate split boundaries.

    Candidates are splits s = 0 .. B-2 with lo <= bin_edges[s+1] <= hi.
    Class 0 holds bins 0..s, class 1 holds bins s+1..B-1. A candidate is
    invalid when a class is empty or has non-positive variance; a class has
    zero variance exactly when fewer than two of its bins have a positive
    count (applied directly, not via a floating-point variance test).

    Minimises J = 1 + 2[P0 ln(s0) + P1 ln(s1)] - 2[P0 ln(P0) + P1 ln(P1)]
    with population standard deviations s and count shares P; the smallest s
    with J(s) <= J_min + 1e-12 is chosen. threshold = bin_edges[s+1].

    Returns a dict with exactly: status, split_index, threshold, criterion.
    No GEE calls, no file or network I/O.
    """
    cnt = [float(c) for c in counts]
    edges = [float(e) for e in bin_edges]
    B = len(cnt)
    if B < 1:
        raise ValueError("counts must contain at least one bin")
    if len(edges) != B + 1:
        raise ValueError("bin_edges must contain len(counts) + 1 entries")
    lo = float(threshold_range[0])
    hi = float(threshold_range[1])

    centers = [0.5 * (edges[i] + edges[i + 1]) for i in range(B)]

    candidates = []
    for s in range(B - 1):
        boundary = edges[s + 1]
        if boundary < lo or boundary > hi:
            continue
        c0 = cnt[:s + 1]
        x0 = centers[:s + 1]
        c1 = cnt[s + 1:]
        x1 = centers[s + 1:]
        # Direct zero-variance rule: a class needs at least two positive-count bins.
        pos0 = sum(1 for c in c0 if c > 0.0)
        pos1 = sum(1 for c in c1 if c > 0.0)
        if pos0 < 2 or pos1 < 2:
            continue
        n0 = sum(c0)
        n1 = sum(c1)
        total = n0 + n1
        if not (n0 > 0.0 and n1 > 0.0 and total > 0.0):
            continue
        p0 = n0 / total
        p1 = n1 / total
        m0 = sum(c * x for c, x in zip(c0, x0)) / n0
        m1 = sum(c * x for c, x in zip(c1, x1)) / n1
        v0 = sum(c * (x - m0) ** 2 for c, x in zip(c0, x0)) / n0
        v1 = sum(c * (x - m1) ** 2 for c, x in zip(c1, x1)) / n1
        if v0 <= 0.0 or v1 <= 0.0:
            # Unreachable with >= 2 positive-count bins and distinct centres;
            # keeps the logarithms finite in pathological rounding cases.
            continue
        j = (1.0
             + 2.0 * (p0 * math.log(math.sqrt(v0)) + p1 * math.log(math.sqrt(v1)))
             - 2.0 * (p0 * math.log(p0) + p1 * math.log(p1)))
        if math.isfinite(j):
            candidates.append((s, j))

    if not candidates:
        return {"status": "NO_VALID_SPLIT", "split_index": None,
                "threshold": None, "criterion": None}
    j_min = min(j for _, j in candidates)
    for s, j in candidates:  # ascending s; smallest s within tolerance wins
        if j <= j_min + 1e-12:
            return {"status": "OK", "split_index": int(s),
                    "threshold": float(edges[s + 1]), "criterion": float(j)}
    raise AssertionError("unreachable: no candidate at the minimum criterion")


def _json_count(value):
    """Return an int for integral counts so JSON integers stay integers."""
    f = float(value)
    return int(f) if f.is_integer() else f


def _parse_histogram(raw, hmin, hmax, bins):
    """Convert a fixedHistogram reduction result into `bins` counts.

    Missing/null/empty results become all-zero counts; a malformed non-empty
    histogram raises ValueError.
    """
    zeros = [0.0] * bins
    if raw is None:
        return zeros
    if not isinstance(raw, (list, tuple)):
        raise ValueError("malformed histogram result")
    pairs = list(raw)
    if not pairs:
        return zeros
    counts = [0.0] * bins
    span = (hmax - hmin) / bins
    for pair in pairs:
        if not isinstance(pair, (list, tuple)) or len(pair) != 2:
            raise ValueError("malformed histogram pair: %r" % (pair,))
        left = float(pair[0])
        count = float(pair[1])
        if not (math.isfinite(left) and math.isfinite(count)) or count < 0.0:
            raise ValueError("malformed histogram pair: %r" % (pair,))
        idx = int(round((left - hmin) / span))
        if idx < 0 or idx >= bins:
            raise ValueError("histogram bin outside range: %r" % (pair,))
        counts[idx] = count
    return counts


def _date_payload(entry):
    split = entry["split"]
    return {
        "status": split["status"],
        "split_index": None if split["split_index"] is None else int(split["split_index"]),
        "threshold": None if split["threshold"] is None else float(split["threshold"]),
        "criterion": None if split["criterion"] is None else float(split["criterion"]),
        "histogram_counts": [_json_count(c) for c in entry["counts"]],
    }


def main():
    cfg = json.loads(Path("task.json").read_text(encoding="utf-8"))

    import ee
    import runner_io_s24 as rio

    inputs = rio.get_inputs()  # initialises EE; must precede any other EE call
    county = inputs["county_mask"]
    waterclass = inputs["jrc_waterclass"]
    valid_obs = inputs["jrc_valid_obs"]

    hist = cfg["histogram"]
    hmin = float(hist["min"])
    hmax = float(hist["max"])
    bins = int(hist["bins"])
    bin_edges = [hmin + i * ((hmax - hmin) / bins) for i in range(bins + 1)]
    threshold_range = [float(cfg["threshold_range"][0]),
                       float(cfg["threshold_range"][1])]

    # Full window rectangle from the frozen affine grid (axis aligned).
    a, b, c0, d, e0, f0 = cfg["window_transform"]
    w = int(cfg["width"])
    hgt = int(cfg["height"])
    xs = (c0, c0 + w * a, c0 + hgt * b, c0 + w * a + hgt * b)
    ys = (f0, f0 + w * d, f0 + hgt * e0, f0 + w * d + hgt * e0)
    window = ee.Geometry.Rectangle([min(xs), min(ys), max(xs), max(ys)],
                                   proj=ee.Projection(cfg["crs"]), geodesic=False)
    reduction_kwargs = {"geometry": window, "crs": cfg["crs"],
                        "crsTransform": cfg["window_transform"],
                        "maxPixels": int(cfg["max_pixels"]),
                        "tileScale": int(cfg["tile_scale"]),
                        "bestEffort": False}

    dates = {}
    for date in ("pre", "post"):
        # Select only VV (already dB); preserve the observation mask exactly.
        vv = ee.Image(cfg[date + "_id"]).select("VV").toDouble()
        masked = vv.updateMask(county)  # county AND S1 observation mask
        reducer = ee.Reducer.fixedHistogram(hmin, hmax, bins, False).unweighted()
        info = masked.reduceRegion(reducer=reducer, **reduction_kwargs).getInfo()
        raw = info.get("VV") if isinstance(info, dict) else None
        counts = _parse_histogram(raw, hmin, hmax, bins)
        split = kittler_split(counts, bin_edges, threshold_range)
        if split["status"] == "OK":
            # water = VV < threshold (equality is non-water), no selfMask
            water = masked.lt(split["threshold"])
        else:
            water = ee.Image.constant(0).updateMask(ee.Image.constant(0))
        dates[date] = {"split": split, "counts": counts, "water": water}

    # JRC known: waterClass in {1,2,3} OR (waterClass masked AND valid_obs > 0).
    known = (waterclass.eq(1).Or(waterclass.eq(2)).Or(waterclass.eq(3)).unmask(0)
             .Or(waterclass.mask().Not().And(valid_obs.gt(0)).unmask(0)))
    permanent = waterclass.eq(3).unmask(0)
    # Flood defined only where county, both VV observations, JRC known and
    # both date results valid (a fully masked date water masks flood entirely).
    flood = (dates["post"]["water"].And(dates["pre"]["water"].Not())
             .And(permanent.Not()).updateMask(known))

    receipts = {}
    receipts["pre_water"] = rio.save_raster(dates["pre"]["water"], "pre_water")
    receipts["post_water"] = rio.save_raster(dates["post"]["water"], "post_water")
    receipts["flood"] = rio.save_raster(flood, "flood")

    both_ok = all(dates[k]["split"]["status"] == "OK" for k in ("pre", "post"))
    exports_ok = all(isinstance(r, dict) and r.get("status") == "completed"
                     for r in receipts.values())
    overall = "OK" if (both_ok and exports_ok) else "NO_VALID_SPLIT"

    result = {"task_id": cfg["task_id"], "status": overall,
              "pre": _date_payload(dates["pre"]),
              "post": _date_payload(dates["post"]),
              "outputs": receipts}
    Path("result.json").write_text(json.dumps(result, allow_nan=False),
                                   encoding="utf-8")
    print("DONE", overall, result["pre"]["threshold"], result["post"]["threshold"])


if __name__ == "__main__":
    main()