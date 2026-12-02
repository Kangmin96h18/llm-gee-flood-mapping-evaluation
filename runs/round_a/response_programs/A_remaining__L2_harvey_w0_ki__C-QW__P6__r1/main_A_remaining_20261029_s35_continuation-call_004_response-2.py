"""Solution for task L2_harvey_w0_ki: Kittler pre/post flood workflow.

Module-level pure function kittler_split(counts, bin_edges, threshold_range)
performs the Kittler minimum-error split of a fixed histogram. The main flow
(behind __main__) reads task.json, obtains inputs from runner_io_s24, computes
one window histogram per Sentinel-1 date via Earth Engine, classifies water
and flood, exports the three rasters with runner_io_s24.save_raster and writes
result.json. Importing this module performs no GEE call and no I/O beyond
nothing at all.
"""

from __future__ import annotations

import json
import math
from pathlib import Path


def kittler_split(counts, bin_edges, threshold_range):
    """Pure Kittler minimum-error histogram split.

    Arguments:
      counts: B finite nonnegative counts (fractional allowed), B >= 1.
      bin_edges: B+1 strictly increasing finite bin edges.
      threshold_range: inclusive [lo, hi]; candidates restricted to
        lo <= bin_edges[s+1] <= hi.

    Returns a dict with exactly the keys status, split_index, threshold and
    criterion. For s = 0..B-2 class 0 is bins 0..s and class 1 is bins
    s+1..B-1; bin centres are x_i = (edge_i + edge_{i+1}) / 2. A candidate is
    invalid if either class is empty or has non-positive variance, the latter
    decided exactly by "fewer than two bins of the class have positive count".
    Objective J = 1 + 2[P0 ln(sigma0) + P1 ln(sigma1)]
                    - 2[P0 ln(P0) + P1 ln(P1)] with population variances.
    The smallest s with J(s) <= J_min + 1e-12 wins; threshold = bin_edges[s+1].
    No GEE calls, no file or network I/O.
    """
    c = [float(v) for v in counts]
    e = [float(v) for v in bin_edges]
    lo = float(threshold_range[0])
    hi = float(threshold_range[1])
    B = len(c)
    if B < 1:
        raise ValueError("counts must contain at least one bin")
    if len(e) != B + 1:
        raise ValueError("bin_edges must contain exactly len(counts) + 1 values")
    for v in c:
        if not math.isfinite(v) or v < 0.0:
            raise ValueError("counts must be finite and nonnegative")
    for v in e:
        if not math.isfinite(v):
            raise ValueError("bin edges must be finite")
    for i in range(B):
        if e[i + 1] <= e[i]:
            raise ValueError("bin edges must be strictly increasing")

    no_split = {"status": "NO_VALID_SPLIT", "split_index": None,
                "threshold": None, "criterion": None}

    total = sum(c)
    if not (total > 0.0):
        return no_split

    # Shift centres by the range midpoint for numerical stability; population
    # variances are invariant under this shift and J does not use the means.
    shift = 0.5 * (e[0] + e[B])
    centres = [0.5 * (e[i] + e[i + 1]) - shift for i in range(B)]

    # Prefix sums: count, count*x, count*x^2 and positive-bin counts.
    s0 = [0.0] * (B + 1)
    s1 = [0.0] * (B + 1)
    s2 = [0.0] * (B + 1)
    sp = [0] * (B + 1)
    for i in range(B):
        ci = c[i]
        xi = centres[i]
        s0[i + 1] = s0[i] + ci
        s1[i + 1] = s1[i] + ci * xi
        s2[i + 1] = s2[i] + ci * xi * xi
        sp[i + 1] = sp[i] + (1 if ci > 0.0 else 0)

    cand_s = []
    cand_j = []
    for s in range(B - 1):
        boundary = e[s + 1]
        if boundary < lo or boundary > hi:
            continue
        n0 = s0[s + 1]
        n1 = s0[B] - n0
        if not (n0 > 0.0) or not (n1 > 0.0):
            continue  # empty class
        # Non-positive variance exactly when fewer than two class bins have a
        # positive count; apply that rule directly.
        if sp[s + 1] < 2 or (sp[B] - sp[s + 1]) < 2:
            continue
        p0 = n0 / total
        p1 = n1 / total
        m0 = s1[s + 1] / n0
        v0 = s2[s + 1] / n0 - m0 * m0
        m1 = (s1[B] - s1[s + 1]) / n1
        v1 = (s2[B] - s2[s + 1]) / n1 - m1 * m1
        if not (v0 > 0.0) or not (v1 > 0.0):
            continue  # numerical safeguard; cannot trigger for valid splits
        j = (1.0
             + 2.0 * (p0 * math.log(math.sqrt(v0)) + p1 * math.log(math.sqrt(v1)))
             - 2.0 * (p0 * math.log(p0) + p1 * math.log(p1)))
        cand_s.append(s)
        cand_j.append(j)

    if not cand_s:
        return no_split

    j_min = min(cand_j)
    best = 0
    for k in range(len(cand_s)):
        if cand_j[k] <= j_min + 1e-12:
            best = k
            break
    s_best = cand_s[best]
    return {"status": "OK", "split_index": int(s_best),
            "threshold": float(e[s_best + 1]), "criterion": float(cand_j[best])}


def _json_count(value):
    f = float(value)
    return int(f) if f.is_integer() else f


def _load_task():
    return json.loads(Path("task.json").read_text(encoding="utf-8"))


def _window_region(ee, cfg):
    tr = cfg["window_transform"]
    left = tr[2]
    top = tr[5]
    right = left + tr[0] * cfg["width"]
    bottom = top + tr[4] * cfg["height"]
    return ee.Geometry.Rectangle([left, bottom, right, top],
                                 proj=ee.Projection(cfg["crs"]), geodesic=False)


def _reduction_kwargs(cfg, region):
    return {
        "geometry": region,
        "crs": cfg["crs"],
        "crsTransform": cfg["window_transform"],
        "maxPixels": cfg.get("max_pixels", 100000000),
        "tileScale": cfg.get("tile_scale", 4),
        "bestEffort": False,
    }


def _parse_histogram(raw, band, hmin, step, nbins):
    """Convert a fixedHistogram reduceRegion result into nbins counts.

    Missing/null/empty results give all-zero counts; a malformed non-empty
    histogram raises ValueError.
    """
    if raw is None:
        pairs = None
    elif isinstance(raw, dict):
        if len(raw) == 0:
            pairs = None
        elif band in raw:
            pairs = raw[band]
        elif len(raw) == 1:
            pairs = next(iter(raw.values()))
        else:
            raise ValueError("unexpected reduction result keys")
    else:
        pairs = raw
    if pairs is None:
        return [0.0] * nbins
    if not isinstance(pairs, (list, tuple)):
        raise ValueError("malformed histogram payload")
    if len(pairs) == 0:
        return [0.0] * nbins
    counts = [0.0] * nbins
    for entry in pairs:
        if not isinstance(entry, (list, tuple)) or len(entry) != 2:
            raise ValueError("malformed histogram entry")
        left, cnt = entry
        if left is None or cnt is None:
            raise ValueError("malformed histogram entry")
        left = float(left)
        cnt = float(cnt)
        if not math.isfinite(left) or not math.isfinite(cnt) or cnt < 0.0:
            raise ValueError("malformed histogram entry")
        idx = int(round((left - hmin) / step))
        if idx < 0 or idx >= nbins:
            raise ValueError("histogram bin index out of range")
        if abs(left - (hmin + idx * step)) > 1e-6 * abs(step):
            raise ValueError("histogram bin edge mismatch")
        counts[idx] += cnt
    return counts


def _analyse_date(ee, cfg, county, image_id, reducer, region, edges):
    """One date: window histogram on county-masked VV, Kittler split, water."""
    nbins = len(edges) - 1
    step = edges[1] - edges[0]
    base = ee.Image(image_id).select("VV").updateMask(county)
    raw = base.reduceRegion(reducer=reducer,
                            **_reduction_kwargs(cfg, region)).getInfo()
    counts = _parse_histogram(raw, "VV", edges[0], step, nbins)
    split = kittler_split(counts, edges, cfg["threshold_range"])
    if split["status"] == "OK":
        # water = VV < threshold (equality is non-water), defined at every
        # county pixel with a valid VV observation on this date; no selfMask.
        water = base.lt(split["threshold"]).rename("water")
    else:
        water = (ee.Image.constant(0.0).rename("water")
                 .updateMask(ee.Image.constant(0.0)))
    entry = {
        "status": split["status"],
        "split_index": split["split_index"],
        "threshold": split["threshold"],
        "criterion": split["criterion"],
        "histogram_counts": [_json_count(v) for v in counts],
    }
    return entry, water


def main():
    import ee
    import runner_io_s24 as rio

    cfg = _load_task()
    inputs = rio.get_inputs()
    county = inputs["county_mask"]

    hist = cfg["histogram"]
    hmin = float(hist["min"])
    hmax = float(hist["max"])
    nbins = int(hist["bins"])
    step = (hmax - hmin) / nbins
    edges = [hmin + i * step for i in range(nbins + 1)]
    reducer = ee.Reducer.fixedHistogram(hmin, hmax, nbins, False).unweighted()
    region = _window_region(ee, cfg)

    dates = {}
    waters = {}
    for date in ("pre", "post"):
        entry, water = _analyse_date(ee, cfg, county, cfg[date + "_id"],
                                     reducer, region, edges)
        dates[date] = entry
        waters[date] = water

    # JRC known = waterClass in {1,2,3} OR (waterClass masked AND valid_obs>0).
    # Permanent water = waterClass == 3. Both as unmasked 0/1 images.
    wc = inputs["jrc_waterclass"]
    obs = inputs["jrc_valid_obs"]
    explicit_class = wc.eq(1).Or(wc.eq(2)).Or(wc.eq(3)).unmask(0)
    masked_with_obs = wc.mask().Not().And(obs.gt(0).unmask(0)).unmask(0)
    known = explicit_class.Or(masked_with_obs)
    permanent = wc.eq(3).unmask(0)

    # Flood = post_water AND NOT pre_water AND NOT permanent, defined only
    # where county, both VV observations, JRC known and both thresholds valid.
    flood = (waters["post"]
             .And(waters["pre"].Not())
             .And(permanent.Not())
             .updateMask(known)
             .rename("flood"))

    outputs = {
        "pre_water": rio.save_raster(waters["pre"], "pre_water"),
        "post_water": rio.save_raster(waters["post"], "post_water"),
        "flood": rio.save_raster(flood, "flood"),
    }

    exports_ok = all(isinstance(r, dict) and r.get("status") == "completed"
                     for r in outputs.values())
    both_ok = dates["pre"]["status"] == "OK" and dates["post"]["status"] == "OK"
    status = "OK" if (both_ok and exports_ok) else "NO_VALID_SPLIT"

    result = {
        "task_id": cfg["task_id"],
        "status": status,
        "pre": dates["pre"],
        "post": dates["post"],
        "outputs": outputs,
    }
    Path("result.json").write_text(json.dumps(result, allow_nan=False),
                                   encoding="utf-8")
    print("DONE", cfg["task_id"], status)


if __name__ == "__main__":
    main()
