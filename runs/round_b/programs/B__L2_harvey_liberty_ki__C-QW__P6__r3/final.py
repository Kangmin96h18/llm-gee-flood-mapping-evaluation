"""L2 global Kittler pre/post flood workflow.

Reads task.json, computes one fixed histogram per date (pre/post Sentinel-1 VV)
over the full frozen window rectangle, derives Kittler-Illingworth minimum-error
splits with the pure function kittler_split(), exports pre_water / post_water /
flood through runner_io_s24.save_raster and writes result.json.

Importing this module does not initialise Earth Engine and does not execute the
main flow.
"""

from __future__ import annotations

import json
import math
from pathlib import Path


def kittler_split(counts, bin_edges, threshold_range):
    """Pure Kittler-Illingworth minimum-error split of a fixed histogram.

    Args:
        counts: B finite nonnegative counts (fractional counts allowed), B >= 1.
        bin_edges: B + 1 strictly increasing finite bin edges.
        threshold_range: inclusive [lo, hi]; candidate splits s are restricted
            to lo <= bin_edges[s + 1] <= hi.

    Returns:
        dict with exactly the keys status, split_index, threshold, criterion.
        'OK' carries the zero-based split index s (last bin of class 0),
        threshold = bin_edges[s + 1] and criterion = J at that split.
        'NO_VALID_SPLIT' carries None for all three numerical fields.

    This function is pure: no Earth Engine calls, no file or network I/O.
    """
    c = [float(x) for x in counts]
    e = [float(x) for x in bin_edges]
    if len(threshold_range) != 2:
        raise ValueError("threshold_range must be an inclusive [lo, hi] pair")
    lo = float(threshold_range[0])
    hi = float(threshold_range[1])
    B = len(c)
    if B < 1:
        raise ValueError("counts must contain at least one bin")
    if len(e) != B + 1:
        raise ValueError("bin_edges must contain len(counts) + 1 edges")
    for x in c:
        if not math.isfinite(x) or x < 0.0:
            raise ValueError("counts must be finite and nonnegative")
    for x in e:
        if not math.isfinite(x):
            raise ValueError("bin_edges must be finite")
    for i in range(B):
        if e[i + 1] <= e[i]:
            raise ValueError("bin_edges must be strictly increasing")

    no_split = {"status": "NO_VALID_SPLIT", "split_index": None,
                "threshold": None, "criterion": None}

    total = float(sum(c))
    if not total > 0.0:
        return no_split

    centres = [0.5 * (e[i] + e[i + 1]) for i in range(B)]

    candidates = []
    for s in range(B - 1):
        t = e[s + 1]
        if t < lo or t > hi:
            continue
        c0 = c[: s + 1]
        c1 = c[s + 1:]
        x0 = centres[: s + 1]
        x1 = centres[s + 1:]
        n0 = float(sum(c0))
        n1 = float(sum(c1))
        if n0 <= 0.0 or n1 <= 0.0:
            continue  # empty class -> invalid candidate
        pos0 = sum(1 for v in c0 if v > 0.0)
        pos1 = sum(1 for v in c1 if v > 0.0)
        if pos0 < 2 or pos1 < 2:
            # zero (non-positive) variance exactly when fewer than two bins of
            # the class have a positive count
            continue
        mu0 = sum(ci * xi for ci, xi in zip(c0, x0)) / n0
        mu1 = sum(ci * xi for ci, xi in zip(c1, x1)) / n1
        var0 = sum(ci * (xi - mu0) ** 2 for ci, xi in zip(c0, x0)) / n0
        var1 = sum(ci * (xi - mu1) ** 2 for ci, xi in zip(c1, x1)) / n1
        if not (var0 > 0.0) or not (var1 > 0.0):
            continue  # non-positive variance -> invalid candidate
        P0 = n0 / total
        P1 = n1 / total
        J = (1.0
             + 2.0 * (P0 * math.log(math.sqrt(var0))
                      + P1 * math.log(math.sqrt(var1)))
             - 2.0 * (P0 * math.log(P0) + P1 * math.log(P1)))
        if not math.isfinite(J):
            continue
        candidates.append((s, J))

    if not candidates:
        return no_split

    j_min = min([pair[1] for pair in candidates])
    best_s, best_j = candidates[0]
    for pair in candidates:
        if pair[1] <= j_min + 1e-12:
            best_s, best_j = pair
            break
    return {"status": "OK", "split_index": int(best_s),
            "threshold": float(e[best_s + 1]), "criterion": float(best_j)}


def _fixed_histogram_counts(raw, hmin, hmax, nbins):
    """Convert a fixedHistogram reduceRegion payload into nbins counts.

    Missing/null/empty results become nbins zero counts; a malformed non-empty
    histogram raises ValueError. Payload entries are [left_edge, count] pairs.
    """
    counts = [0] * nbins
    if raw is None:
        return counts
    if not isinstance(raw, (list, tuple)):
        raise ValueError("malformed histogram reduction result")
    if len(raw) == 0:
        return counts
    hmin = float(hmin)
    hmax = float(hmax)
    width = (hmax - hmin) / nbins
    filled = [False] * nbins
    for entry in raw:
        if not isinstance(entry, (list, tuple)) or len(entry) != 2:
            raise ValueError("malformed histogram entry")
        left, count = entry
        if left is None or count is None:
            raise ValueError("malformed histogram entry")
        left = float(left)
        value = float(count)
        if not math.isfinite(left) or not math.isfinite(value) or value < 0.0:
            raise ValueError("malformed histogram entry")
        idx = int(round((left - hmin) / width))
        if idx < 0 or idx >= nbins:
            raise ValueError("histogram bin outside the fixed range")
        if abs(left - (hmin + idx * width)) > 1e-6:
            raise ValueError("histogram bin edge off the fixed grid")
        if filled[idx]:
            raise ValueError("duplicate histogram bin")
        filled[idx] = True
        counts[idx] = int(value) if value == math.floor(value) else value
    return counts


def _window_region(ee, cfg):
    """Axis-aligned window rectangle built from the frozen affine grid."""
    a, b, c, d, e_coef, f = cfg["window_transform"]
    w = float(cfg["width"])
    h = float(cfg["height"])
    x0 = float(c)
    y0 = float(f)
    x1 = float(c) + float(a) * w + float(b) * h
    y1 = float(f) + float(d) * w + float(e_coef) * h
    coords = [min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1)]
    return ee.Geometry.Rectangle(coords, proj=ee.Projection(cfg["crs"]),
                                 geodesic=False)


def _reduction_args(cfg, region):
    return {
        "geometry": region,
        "crs": cfg["crs"],
        "crsTransform": [float(v) for v in cfg["window_transform"]],
        "maxPixels": int(cfg["max_pixels"]),
        "tileScale": int(cfg["tile_scale"]),
        "bestEffort": False,
    }


def main():
    import ee
    import runner_io_s24 as rio

    cfg = json.loads(Path("task.json").read_text(encoding="utf-8"))
    inputs = rio.get_inputs()
    county = inputs["county_mask"]
    waterclass = inputs["jrc_waterclass"]
    valid_obs = inputs["jrc_valid_obs"]

    hist = cfg["histogram"]
    hmin = hist["min"]
    hmax = hist["max"]
    nbins = int(hist["bins"])
    edges = [hmin + i * (hmax - hmin) / nbins for i in range(nbins + 1)]
    threshold_range = [cfg["threshold_range"][0], cfg["threshold_range"][1]]
    reducer = ee.Reducer.fixedHistogram(hmin, hmax, nbins, False).unweighted()
    rargs = _reduction_args(cfg, _window_region(ee, cfg))

    fully_masked = ee.Image.constant(0).updateMask(ee.Image.constant(0))

    results = {}
    hists = {}
    waters = {}
    for date in ("pre", "post"):
        vv = (ee.Image(cfg[date + "_id"]).select("VV").toDouble()
              .updateMask(county))
        raw = vv.reduceRegion(reducer=reducer, **rargs).getInfo().get("VV")
        counts = _fixed_histogram_counts(raw, hmin, hmax, nbins)
        split = kittler_split(counts, edges, threshold_range)
        results[date] = split
        hists[date] = counts
        if split["status"] == "OK":
            waters[date] = vv.lt(split["threshold"])
        else:
            waters[date] = fully_masked

    # JRC known: waterClass in {1,2,3} OR (waterClass masked AND valid_obs > 0).
    known = (waterclass.eq(1).Or(waterclass.eq(2)).Or(waterclass.eq(3)).unmask(0)
             .Or(waterclass.mask().Not().And(valid_obs.gt(0)).unmask(0)))
    permanent = waterclass.eq(3).unmask(0)

    both_ok = (results["pre"]["status"] == "OK"
               and results["post"]["status"] == "OK")
    if both_ok:
        flood = (waters["post"].And(waters["pre"].Not())
                 .And(permanent.Not()).updateMask(known))
    else:
        flood = fully_masked

    receipts = {
        "pre_water": rio.save_raster(waters["pre"], "pre_water"),
        "post_water": rio.save_raster(waters["post"], "post_water"),
        "flood": rio.save_raster(flood, "flood"),
    }

    def entry(date):
        split = results[date]
        ok = split["status"] == "OK"
        return {
            "status": split["status"],
            "split_index": int(split["split_index"]) if ok else None,
            "threshold": float(split["threshold"]) if ok else None,
            "criterion": float(split["criterion"]) if ok else None,
            "histogram_counts": list(hists[date]),
        }

    completed = all(receipts[name].get("status") == "completed"
                    for name in ("pre_water", "post_water", "flood"))
    status = "OK" if (both_ok and completed) else "NO_VALID_SPLIT"
    result = {
        "task_id": cfg["task_id"],
        "status": status,
        "pre": entry("pre"),
        "post": entry("post"),
        "outputs": {
            "pre_water": receipts["pre_water"],
            "post_water": receipts["post_water"],
            "flood": receipts["flood"],
        },
    }
    Path("result.json").write_text(json.dumps(result, allow_nan=False),
                                   encoding="utf-8")
    print("DONE", result["status"],
          result["pre"]["status"], result["pre"]["threshold"],
          result["post"]["status"], result["post"]["threshold"])


if __name__ == "__main__":
    main()
