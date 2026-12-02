"""L2 global Kittler pre/post flood workflow (task L2_harvey_w0_ki).

Reads task.json, obtains the frozen county/JRC inputs via
runner_io_s24.get_inputs(), computes one fixed VV histogram per date over the
full window rectangle, derives the Kittler-Illingworth minimum-error split
with the pure function kittler_split(), classifies water and flood, and
exports the three allowed rasters with runner_io_s24.save_raster().

Importing this module does not initialise Earth Engine and does not execute
the workflow; the flow lives behind ``if __name__ == "__main__":``.
"""

import json
import math
from pathlib import Path

import ee

import runner_io_s24 as rio


# ---------------------------------------------------------------------------
# Pure function (no GEE calls, no file/network I/O)
# ---------------------------------------------------------------------------
def kittler_split(counts, bin_edges, threshold_range):
    """Kittler-Illingworth minimum-error split of a fixed histogram.

    Args:
        counts: B finite nonnegative counts (fractional counts allowed), B >= 1.
        bin_edges: B + 1 increasing finite bin edges.
        threshold_range: inclusive [lo, hi]; candidate splits s are restricted
            to lo <= bin_edges[s + 1] <= hi.

    For each candidate s, class 0 holds bins 0..s and class 1 holds bins
    s+1..B-1.  Statistics use the bin centres x_i = (edge_i + edge_(i+1)) / 2:
    count share P, count-weighted mean and population variance (no
    sample-variance correction).  A candidate is invalid when either class has
    fewer than two bins with a positive count - exactly the empty-class /
    non-positive-variance case; no variance floor or substitute method is
    used.  The objective

        J = 1 + 2[P0 ln(sigma0) + P1 ln(sigma1)] - 2[P0 ln(P0) + P1 ln(P1)]

    is minimised; the smallest s with J(s) <= J_min + 1e-12 is selected and
    threshold = bin_edges[s + 1] (the upper edge of the last class-0 bin).

    Returns:
        dict with exactly the keys status, split_index, threshold, criterion.
        NO_VALID_SPLIT carries None for the three numerical fields.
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

    centres = [0.5 * (e[i] + e[i + 1]) for i in range(B)]

    def class_stats(cc, xx):
        # Non-positive variance occurs exactly when fewer than two bins of the
        # class carry a positive count; apply that rule directly.
        if sum(1 for v in cc if v > 0.0) < 2:
            return None
        n = sum(cc)
        if not n > 0.0:
            return None
        m = sum(ci * xi for ci, xi in zip(cc, xx)) / n
        var = sum(ci * (xi - m) ** 2 for ci, xi in zip(cc, xx)) / n
        if not var > 0.0:  # numerical safeguard; unreachable for sane inputs
            return None
        return n, var

    def criterion(s):
        a = class_stats(c[: s + 1], centres[: s + 1])
        b = class_stats(c[s + 1:], centres[s + 1:])
        if a is None or b is None:
            return None
        n0, v0 = a
        n1, v1 = b
        total = n0 + n1
        P0 = n0 / total
        P1 = n1 / total
        J = (1.0
             + 2.0 * (P0 * math.log(math.sqrt(v0)) + P1 * math.log(math.sqrt(v1)))
             - 2.0 * (P0 * math.log(P0) + P1 * math.log(P1)))
        return J if math.isfinite(J) else None

    candidates = []
    for s in range(B - 1):
        if e[s + 1] < lo or e[s + 1] > hi:
            continue
        J = criterion(s)
        if J is not None:
            candidates.append((s, J))

    if not candidates:
        return {"status": "NO_VALID_SPLIT", "split_index": None,
                "threshold": None, "criterion": None}

    j_min = min(J for s, J in candidates)
    for s, J in candidates:
        if J <= j_min + 1e-12:
            return {"status": "OK", "split_index": int(s),
                    "threshold": float(e[s + 1]), "criterion": float(J)}

    return {"status": "NO_VALID_SPLIT", "split_index": None,
            "threshold": None, "criterion": None}


# ---------------------------------------------------------------------------
# Workflow helpers (Earth Engine is only touched inside main())
# ---------------------------------------------------------------------------
def _window_geometry(cfg):
    """Axis-aligned window rectangle built from the frozen affine grid."""
    tr = cfg["window_transform"]
    left = float(tr[2])
    top = float(tr[5])
    right = left + float(tr[0]) * int(cfg["width"])
    bottom = top + float(tr[4]) * int(cfg["height"])
    coords = [min(left, right), min(top, bottom), max(left, right), max(top, bottom)]
    return ee.Geometry.Rectangle(coords, proj=ee.Projection(cfg["crs"]), geodesic=False)


def _parse_histogram(raw, hmin, hmax, bins):
    """Convert a fixedHistogram reduction result to a dense count list.

    Missing/null/empty results yield all-zero counts; a malformed non-empty
    result is an error.
    """
    counts = [0] * bins
    if raw is None:
        return counts
    entries = list(raw)
    if len(entries) == 0:
        return counts
    span = hmax - hmin
    for entry in entries:
        if not isinstance(entry, (list, tuple)) or len(entry) != 2:
            raise ValueError("malformed fixedHistogram result")
        try:
            left = float(entry[0])
            value = float(entry[1])
        except (TypeError, ValueError):
            raise ValueError("malformed fixedHistogram result")
        if not math.isfinite(left) or not math.isfinite(value) or value < 0.0:
            raise ValueError("malformed fixedHistogram result")
        idx = int(round((left - hmin) * bins / span))
        if idx < 0 or idx >= bins:
            raise ValueError("malformed fixedHistogram result: bin outside range")
        counts[idx] = int(value) if float(value).is_integer() else value
    return counts


def _fully_masked():
    """Single-band image that is masked everywhere (unknown at every pixel)."""
    return ee.Image.constant(0).updateMask(ee.Image.constant(0))


def main():
    cfg = json.loads(Path("task.json").read_text(encoding="utf-8"))
    inputs = rio.get_inputs()  # initialises Earth Engine; first EE interaction
    county = inputs["county_mask"]

    hist = cfg["histogram"]
    hmin = float(hist["min"])
    hmax = float(hist["max"])
    bins = int(hist["bins"])
    edges = [hmin + i * ((hmax - hmin) / bins) for i in range(bins + 1)]
    thr_lo = float(cfg["threshold_range"][0])
    thr_hi = float(cfg["threshold_range"][1])

    geometry = _window_geometry(cfg)
    reducer = ee.Reducer.fixedHistogram(hmin, hmax, bins, False).unweighted()
    reduce_args = {
        "geometry": geometry,
        "crs": cfg["crs"],
        "crsTransform": cfg["window_transform"],
        "maxPixels": int(cfg["max_pixels"]),
        "tileScale": int(cfg["tile_scale"]),
        "bestEffort": False,
    }

    # Sentinel-1 VV (already dB), observation masks preserved, county applied;
    # no filtering, mosaicking or other scientific processing.
    vv = {d: ee.Image(cfg[d + "_id"]).select("VV").toDouble().updateMask(county)
          for d in ("pre", "post")}

    dates = {}
    for d in ("pre", "post"):
        reduced = vv[d].reduceRegion(reducer=reducer, **reduce_args).getInfo()
        raw = reduced.get("VV") if isinstance(reduced, dict) else None
        counts = _parse_histogram(raw, hmin, hmax, bins)
        split = kittler_split(counts, edges, (thr_lo, thr_hi))
        dates[d] = {
            "status": split["status"],
            "split_index": None if split["split_index"] is None else int(split["split_index"]),
            "threshold": None if split["threshold"] is None else float(split["threshold"]),
            "criterion": None if split["criterion"] is None else float(split["criterion"]),
            "histogram_counts": counts,
        }

    # Water per date: VV < threshold (equality is non-water), defined at every
    # county pixel valid on that date; masks kept separate per date.  Dates
    # without a valid split export an entirely masked image.
    water = {}
    for d in ("pre", "post"):
        if dates[d]["status"] == "OK":
            water[d] = vv[d].lt(dates[d]["threshold"])
        else:
            water[d] = _fully_masked()

    # JRC: known = waterClass in {1,2,3} OR (waterClass masked AND valid_obs>0);
    # permanent water = waterClass == 3.
    wc = inputs["jrc_waterclass"]
    obs = inputs["jrc_valid_obs"]
    known = (wc.eq(1).Or(wc.eq(2)).Or(wc.eq(3)).unmask(0)
             .Or(wc.mask().Not().And(obs.gt(0)).unmask(0)))
    permanent = wc.eq(3).unmask(0)

    if dates["pre"]["status"] == "OK" and dates["post"]["status"] == "OK":
        # Flood defined only where county, both VV observations and JRC known
        # (the water masks already carry county and per-date validity).
        flood = (water["post"].And(water["pre"].Not()).And(permanent.Not())
                 .updateMask(known))
    else:
        flood = _fully_masked()

    outputs = {
        "pre_water": rio.save_raster(water["pre"], "pre_water"),
        "post_water": rio.save_raster(water["post"], "post_water"),
        "flood": rio.save_raster(flood, "flood"),
    }

    exports_ok = all(isinstance(r, dict) and r.get("status") == "completed"
                     for r in outputs.values())
    top = ("OK" if dates["pre"]["status"] == "OK" and dates["post"]["status"] == "OK"
           and exports_ok else "NO_VALID_SPLIT")

    result = {
        "task_id": cfg["task_id"],
        "status": top,
        "pre": dates["pre"],
        "post": dates["post"],
        "outputs": outputs,
    }
    Path("result.json").write_text(json.dumps(result, allow_nan=False), encoding="utf-8")
    print("DONE", top)


if __name__ == "__main__":
    main()
