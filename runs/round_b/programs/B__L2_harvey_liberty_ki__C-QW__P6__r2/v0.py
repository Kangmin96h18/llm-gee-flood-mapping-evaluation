"""solution.py - L2 global Kittler pre/post flood workflow (task L2_harvey_liberty_ki).

Importing this module is inert: Earth Engine and the runner helper are only
touched inside main(), which runs behind `if __name__ == "__main__"`.
"""

from __future__ import annotations

import json
import math
from pathlib import Path


def kittler_split(counts, bin_edges, threshold_range):
    """Pure Kittler minimum-error threshold split over a fixed histogram.

    counts:          B finite nonnegative counts (fractional counts allowed).
    bin_edges:       B + 1 finite strictly increasing bin edges.
    threshold_range: inclusive [lo, hi]; candidate splits s satisfy
                     lo <= bin_edges[s + 1] <= hi.

    Class 0 holds bins 0..s, class 1 holds bins s+1..B-1. Per class: count
    share P, count-weighted mean and population variance (no sample-variance
    correction). A candidate is invalid when a class is empty or has
    non-positive variance; a class has zero variance exactly when fewer than
    two of its bins have a positive count. Objective:

        J = 1 + 2[P0 ln(sigma0) + P1 ln(sigma1)] - 2[P0 ln(P0) + P1 ln(P1)]

    The smallest s with J(s) <= J_min + 1e-12 is selected and
    threshold = bin_edges[s + 1]. No GEE calls, no file or network I/O.
    """
    c = [float(v) for v in counts]
    e = [float(v) for v in bin_edges]
    B = len(c)
    if B < 1:
        raise ValueError("counts must contain at least one bin")
    if len(e) != B + 1:
        raise ValueError("bin_edges must contain exactly len(counts) + 1 edges")
    for v in c:
        if not math.isfinite(v) or v < 0.0:
            raise ValueError("counts must be finite and nonnegative")
    for v in e:
        if not math.isfinite(v):
            raise ValueError("bin_edges must be finite")
    for i in range(B):
        if not (e[i] < e[i + 1]):
            raise ValueError("bin_edges must be strictly increasing")
    lo = float(threshold_range[0])
    hi = float(threshold_range[1])
    if not (math.isfinite(lo) and math.isfinite(hi)):
        raise ValueError("threshold_range must be finite")

    no_split = {"status": "NO_VALID_SPLIT", "split_index": None,
                "threshold": None, "criterion": None}

    centres = [(e[i] + e[i + 1]) * 0.5 for i in range(B)]
    positive = [1 if v > 0.0 else 0 for v in c]

    candidates = []
    for s in range(B - 1):
        edge = e[s + 1]
        if edge < lo or edge > hi:
            continue
        c0 = c[:s + 1]
        c1 = c[s + 1:]
        # A class has non-positive variance exactly when fewer than two of its
        # bins have a positive count; apply that rule directly.
        if sum(positive[:s + 1]) < 2 or sum(positive[s + 1:]) < 2:
            continue
        n0 = math.fsum(c0)
        n1 = math.fsum(c1)
        if n0 <= 0.0 or n1 <= 0.0:
            continue
        x0 = centres[:s + 1]
        x1 = centres[s + 1:]
        m0 = math.fsum(ci * xi for ci, xi in zip(c0, x0)) / n0
        m1 = math.fsum(ci * xi for ci, xi in zip(c1, x1)) / n1
        v0 = math.fsum(ci * (xi - m0) ** 2 for ci, xi in zip(c0, x0)) / n0
        v1 = math.fsum(ci * (xi - m1) ** 2 for ci, xi in zip(c1, x1)) / n1
        if v0 <= 0.0 or v1 <= 0.0:
            continue
        total = n0 + n1
        P0 = n0 / total
        P1 = n1 / total
        sigma0 = math.sqrt(v0)
        sigma1 = math.sqrt(v1)
        J = (1.0
             + 2.0 * (P0 * math.log(sigma0) + P1 * math.log(sigma1))
             - 2.0 * (P0 * math.log(P0) + P1 * math.log(P1)))
        if not math.isfinite(J):
            continue
        candidates.append((s, J))

    if not candidates:
        return no_split
    j_min = min(J for cand_s, J in candidates)
    for s, J in candidates:  # candidates are ordered by increasing s
        if J <= j_min + 1e-12:
            return {"status": "OK", "split_index": int(s),
                    "threshold": float(e[s + 1]), "criterion": float(J)}
    return no_split


def _parse_histogram(raw, hmin, hmax, bins):
    """Convert a fixedHistogram reduction result into a list of `bins` counts.

    Missing/null/empty results give all-zero counts; malformed non-empty
    results raise ValueError.
    """
    counts = [0.0] * bins
    if raw is None:
        return counts
    if not isinstance(raw, (list, tuple)):
        raise ValueError("malformed histogram reduction result")
    if len(raw) == 0:
        return counts
    span = hmax - hmin
    for item in raw:
        if not isinstance(item, (list, tuple)) or len(item) != 2:
            raise ValueError("malformed histogram bin entry")
        try:
            left = float(item[0])
            count = float(item[1])
        except (TypeError, ValueError):
            raise ValueError("malformed histogram bin entry")
        if not (math.isfinite(left) and math.isfinite(count)) or count < 0.0:
            raise ValueError("malformed histogram bin entry")
        idx = int(round((left - hmin) * bins / span))
        if idx < 0 or idx >= bins or abs(hmin + idx * span / bins - left) > 1e-6 * max(1.0, abs(span)):
            raise ValueError("histogram bin edge outside the fixed layout")
        counts[idx] = count
    return counts


def _fully_masked(ee):
    """A one-band image that is masked everywhere (unknown inside county)."""
    return ee.Image.constant(0).updateMask(ee.Image.constant(0))


def main():
    import ee
    import runner_io_s24 as rio

    cfg = json.loads(Path("task.json").read_text(encoding="utf-8"))

    # Initialise Earth Engine through the runner helper before any other call.
    inputs = rio.get_inputs()
    county = inputs["county_mask"]

    hist = cfg["histogram"]
    hmin = float(hist["min"])
    hmax = float(hist["max"])
    bins = int(hist["bins"])
    edges = [hmin + i * (hmax - hmin) / bins for i in range(bins + 1)]

    # Full window rectangle on the frozen affine grid.
    tr = [float(v) for v in cfg["window_transform"]]
    left = tr[2]
    top = tr[5]
    right = left + tr[0] * int(cfg["width"])
    bottom = top + tr[4] * int(cfg["height"])
    region = ee.Geometry.Rectangle([left, bottom, right, top],
                                   proj=ee.Projection(cfg["crs"]), geodesic=False)
    reduction_args = {
        "geometry": region,
        "crs": cfg["crs"],
        "crsTransform": cfg["window_transform"],
        "maxPixels": int(cfg["max_pixels"]),
        "tileScale": int(cfg["tile_scale"]),
        "bestEffort": False,
    }
    reducer = ee.Reducer.fixedHistogram(hmin, hmax, bins, False).unweighted()

    dates = {}
    water = {}
    for date in ("pre", "post"):
        # Select only VV (already dB); preserve the observation mask; restrict
        # the statistics domain to county and valid VV (no JRC condition).
        vv = ee.Image(cfg[date + "_id"]).select("VV").toDouble().updateMask(county)
        reduced = vv.reduceRegion(reducer=reducer, **reduction_args).getInfo()
        raw = reduced.get("VV") if isinstance(reduced, dict) else None
        counts = _parse_histogram(raw, hmin, hmax, bins)

        split = kittler_split(counts, edges, cfg["threshold_range"])
        counts_json = [int(v) if float(v).is_integer() else float(v) for v in counts]
        dates[date] = {
            "status": split["status"],
            "split_index": None if split["split_index"] is None else int(split["split_index"]),
            "threshold": split["threshold"],
            "criterion": split["criterion"],
            "histogram_counts": counts_json,
        }
        if split["status"] == "OK":
            # Water = VV < threshold (equality is non-water), defined at every
            # county pixel valid on this date; do not selfMask.
            water[date] = vv.lt(split["threshold"])
        else:
            water[date] = _fully_masked(ee)

    both_ok = dates["pre"]["status"] == "OK" and dates["post"]["status"] == "OK"
    if both_ok:
        wc = inputs["jrc_waterclass"]
        obs = inputs["jrc_valid_obs"]
        # JRC known: waterClass in {1,2,3} OR (waterClass masked AND valid_obs > 0)
        known = (wc.eq(1).Or(wc.eq(2)).Or(wc.eq(3)).unmask(0)
                 .Or(wc.mask().Not().And(obs.gt(0)).unmask(0)))
        # Permanent water: waterClass == 3
        permanent = wc.eq(3).unmask(0)
        flood = (water["post"].And(water["pre"].Not())
                 .And(permanent.Not()).updateMask(known))
    else:
        flood = _fully_masked(ee)

    outputs = {
        "pre_water": rio.save_raster(water["pre"], "pre_water"),
        "post_water": rio.save_raster(water["post"], "post_water"),
        "flood": rio.save_raster(flood, "flood"),
    }

    exports_ok = all(isinstance(r, dict) and r.get("status") == "completed"
                     for r in outputs.values())
    status = "OK" if (both_ok and exports_ok) else "NO_VALID_SPLIT"

    result = {
        "task_id": cfg["task_id"],
        "status": status,
        "pre": dates["pre"],
        "post": dates["post"],
        "outputs": outputs,
    }
    Path("result.json").write_text(json.dumps(result, allow_nan=False), encoding="utf-8")
    print("DONE", cfg["task_id"], status)


if __name__ == "__main__":
    main()
