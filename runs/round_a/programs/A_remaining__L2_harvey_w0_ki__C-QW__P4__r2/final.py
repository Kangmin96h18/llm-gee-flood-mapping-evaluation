"""L2 global Kittler pre/post flood workflow.

Module top level defines the pure function kittler_split() (no GEE, no I/O).
The main flow behind __main__ reads task.json, obtains inputs through
runner_io_s24.get_inputs(), computes one fixedHistogram per Sentinel-1 date
over the frozen window rectangle (county + VV observation masks only),
calls kittler_split() with the actual GEE results, builds water/flood
binary images from its return values, exports them with
runner_io_s24.save_raster(), and writes result.json.
"""

from __future__ import annotations

import json
import math
from pathlib import Path


def kittler_split(counts, bin_edges, threshold_range):
    """Pure Kittler-Illingworth minimum-J split on a fixed histogram.

    counts: B finite nonnegative counts (fractional allowed), B >= 1.
    bin_edges: B+1 strictly increasing finite bin edges.
    threshold_range: inclusive [lo, hi]; candidate s requires
        lo <= bin_edges[s+1] <= hi.

    Returns a dict with exactly the keys:
        status, split_index, threshold, criterion.
    """
    cts = [float(c) for c in counts]
    edges = [float(e) for e in bin_edges]
    lo = float(threshold_range[0])
    hi = float(threshold_range[1])
    b = len(cts)
    if b < 1:
        raise ValueError("counts must contain at least one bin")
    if len(edges) != b + 1:
        raise ValueError("bin_edges must contain len(counts) + 1 edges")
    if not all(math.isfinite(c) and c >= 0.0 for c in cts):
        raise ValueError("counts must be finite and nonnegative")
    if not all(math.isfinite(e) for e in edges):
        raise ValueError("bin edges must be finite")
    if not all(edges[i] < edges[i + 1] for i in range(b)):
        raise ValueError("bin edges must be strictly increasing")
    if not (math.isfinite(lo) and math.isfinite(hi)):
        raise ValueError("threshold_range must be finite")

    no_split = {
        "status": "NO_VALID_SPLIT",
        "split_index": None,
        "threshold": None,
        "criterion": None,
    }

    total = math.fsum(cts)
    if total <= 0.0:
        return no_split

    centers = [0.5 * (edges[i] + edges[i + 1]) for i in range(b)]

    candidates = []  # list of (s, J)
    for s in range(b - 1):
        boundary = edges[s + 1]
        if boundary < lo or boundary > hi:
            continue
        idx0 = range(0, s + 1)
        idx1 = range(s + 1, b)
        # A class has zero (non-positive) variance exactly when fewer than
        # two of its bins have a positive count; apply that rule directly.
        pos0 = sum(1 for i in idx0 if cts[i] > 0.0)
        pos1 = sum(1 for i in idx1 if cts[i] > 0.0)
        if pos0 < 2 or pos1 < 2:
            continue
        sum0 = math.fsum(cts[i] for i in idx0)
        sum1 = math.fsum(cts[i] for i in idx1)
        p0 = sum0 / total
        p1 = sum1 / total
        mean0 = math.fsum(cts[i] * centers[i] for i in idx0) / sum0
        mean1 = math.fsum(cts[i] * centers[i] for i in idx1) / sum1
        var0 = math.fsum(cts[i] * (centers[i] - mean0) ** 2 for i in idx0) / sum0
        var1 = math.fsum(cts[i] * (centers[i] - mean1) ** 2 for i in idx1) / sum1
        sig0 = math.sqrt(var0)
        sig1 = math.sqrt(var1)
        j = (1.0
             + 2.0 * (p0 * math.log(sig0) + p1 * math.log(sig1))
             - 2.0 * (p0 * math.log(p0) + p1 * math.log(p1)))
        if not math.isfinite(j):
            continue
        candidates.append((s, j))

    if not candidates:
        return no_split

    j_min = min(j for _, j in candidates)
    chosen_s = None
    chosen_j = None
    for s, j in candidates:
        if j <= j_min + 1e-12:
            chosen_s = s
            chosen_j = j
            break

    return {
        "status": "OK",
        "split_index": int(chosen_s),
        "threshold": float(edges[chosen_s + 1]),
        "criterion": float(chosen_j),
    }


def _json_number(value):
    """Finite Python number for JSON; whole numbers become integers."""
    f = float(value)
    if not math.isfinite(f):
        raise ValueError("non-finite value is not allowed in result.json")
    if f.is_integer() and abs(f) <= 2.0 ** 53:
        return int(f)
    return f


def _extract_counts(result, band, nbins, edges):
    """Convert a fixedHistogram reduceRegion result into nbins counts.

    Missing/null/empty reduction results become nbins zero counts;
    a malformed non-empty histogram is an error.
    """
    if result is None:
        return [0.0] * nbins
    if not isinstance(result, dict):
        raise ValueError("malformed histogram reduction result")
    if band in result:
        pairs = result[band]
    elif len(result) == 0:
        return [0.0] * nbins
    elif len(result) == 1:
        pairs = list(result.values())[0]
    else:
        raise ValueError("malformed histogram reduction result")
    if pairs is None:
        return [0.0] * nbins
    if not isinstance(pairs, (list, tuple)):
        raise ValueError("malformed histogram reduction result")
    if len(pairs) == 0:
        return [0.0] * nbins
    if len(pairs) != nbins:
        raise ValueError("malformed histogram: expected %d bins, got %d" % (nbins, len(pairs)))
    counts = []
    for i, pair in enumerate(pairs):
        if not isinstance(pair, (list, tuple)) or len(pair) != 2:
            raise ValueError("malformed histogram bin entry at index %d" % i)
        left = float(pair[0])
        count = float(pair[1])
        if not math.isfinite(left) or abs(left - edges[i]) > 1e-6:
            raise ValueError("histogram bin edge mismatch at index %d" % i)
        if not math.isfinite(count) or count < 0.0:
            raise ValueError("malformed histogram count at index %d" % i)
        counts.append(count)
    return counts


def _main():
    task = json.loads(Path("task.json").read_text(encoding="utf-8"))

    import runner_io_s24

    # Must be the first Earth Engine interaction in this process.
    inputs = runner_io_s24.get_inputs()

    import ee

    county = inputs["county_mask"]
    jrc_waterclass = inputs["jrc_waterclass"]
    jrc_valid_obs = inputs["jrc_valid_obs"]

    crs = task["crs"]
    transform = [float(v) for v in task["window_transform"]]
    width = int(task["width"])
    height = int(task["height"])
    x0 = transform[2]
    y0 = transform[5]
    x1 = x0 + transform[0] * width
    y1 = y0 + transform[4] * height
    rectangle = ee.Geometry.Rectangle(
        [min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1)],
        proj=ee.Projection(crs),
        geodesic=False,
    )

    hist_cfg = task["histogram"]
    hist_min = float(hist_cfg["min"])
    hist_max = float(hist_cfg["max"])
    hist_bins = int(hist_cfg["bins"])
    bin_edges = [hist_min + i * (hist_max - hist_min) / hist_bins for i in range(hist_bins + 1)]
    threshold_range = [float(task["threshold_range"][0]), float(task["threshold_range"][1])]
    max_pixels = int(task["max_pixels"])
    tile_scale = int(task["tile_scale"])

    def window_counts(image_id):
        vv = ee.Image(image_id).select("VV")  # already dB; keep observation mask
        masked = vv.updateMask(vv.mask().And(county.mask()))
        reducer = ee.Reducer.fixedHistogram(hist_min, hist_max, hist_bins, False).unweighted()
        result = masked.reduceRegion(
            reducer=reducer,
            geometry=rectangle,
            crs=crs,
            crsTransform=transform,
            maxPixels=max_pixels,
            tileScale=tile_scale,
            bestEffort=False,
        ).getInfo()
        return _extract_counts(result, "VV", hist_bins, bin_edges)

    pre_counts = window_counts(task["pre_id"])
    post_counts = window_counts(task["post_id"])

    pre_split = kittler_split(pre_counts, bin_edges, threshold_range)
    post_split = kittler_split(post_counts, bin_edges, threshold_range)

    pre_vv = ee.Image(task["pre_id"]).select("VV")
    post_vv = ee.Image(task["post_id"]).select("VV")

    pre_domain = pre_vv.mask().And(county.mask())
    post_domain = post_vv.mask().And(county.mask())

    unknown = ee.Image.constant(0).updateMask(ee.Image.constant(0))

    if pre_split["status"] == "OK":
        pre_water = pre_vv.lt(pre_split["threshold"]).updateMask(pre_domain)
    else:
        pre_water = unknown
    if post_split["status"] == "OK":
        post_water = post_vv.lt(post_split["threshold"]).updateMask(post_domain)
    else:
        post_water = unknown

    # JRC known: waterClass in {1,2,3} OR (waterClass masked AND valid_obs > 0).
    jrc_known = (
        jrc_waterclass.eq(1)
        .Or(jrc_waterclass.eq(2))
        .Or(jrc_waterclass.eq(3))
        .unmask(0)
        .Or(jrc_waterclass.mask().Not().And(jrc_valid_obs.unmask(0).gt(0)))
    )
    permanent = jrc_waterclass.unmask(0).eq(3)

    if pre_split["status"] == "OK" and post_split["status"] == "OK":
        flood_domain = county.mask().And(pre_vv.mask()).And(post_vv.mask()).And(jrc_known)
        flood = (
            post_water.And(pre_water.Not())
            .And(permanent.Not())
            .updateMask(flood_domain)
        )
    else:
        flood = unknown

    receipts = {
        "pre_water": runner_io_s24.save_raster(pre_water, "pre_water"),
        "post_water": runner_io_s24.save_raster(post_water, "post_water"),
        "flood": runner_io_s24.save_raster(flood, "flood"),
    }

    def date_block(split, counts):
        ok = split["status"] == "OK"
        return {
            "status": split["status"],
            "split_index": int(split["split_index"]) if ok else None,
            "threshold": float(split["threshold"]) if ok else None,
            "criterion": float(split["criterion"]) if ok else None,
            "histogram_counts": [_json_number(c) for c in counts],
        }

    both_ok = pre_split["status"] == "OK" and post_split["status"] == "OK"
    exports_completed = all(
        isinstance(receipts[name], dict) and receipts[name].get("status") == "completed"
        for name in ("pre_water", "post_water", "flood")
    )

    result = {
        "task_id": task["task_id"],
        "status": "OK" if (both_ok and exports_completed) else "NO_VALID_SPLIT",
        "pre": date_block(pre_split, pre_counts),
        "post": date_block(post_split, post_counts),
        "outputs": receipts,
    }

    Path("result.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    _main()
