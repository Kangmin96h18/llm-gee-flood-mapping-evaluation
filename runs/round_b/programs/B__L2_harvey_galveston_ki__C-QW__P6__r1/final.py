"""Task L2: global Kittler pre/post flood workflow.

Reads task.json, obtains the Earth Engine inputs through
runner_io_s24.get_inputs(), computes one fixed histogram of Sentinel-1 VV per
date over the frozen window rectangle, derives the Kittler-Illingworth split
with the pure function kittler_split(), classifies water/flood exactly where
the contract defines them, exports pre_water / post_water / flood with
runner_io_s24.save_raster() and writes result.json.

Importing this module does not initialise Earth Engine and does not run the
workflow; kittler_split performs no GEE, file or network access.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import ee

import runner_io_s24 as rio


def kittler_split(counts, bin_edges, threshold_range):
    """Pure Kittler-Illingworth minimum-error split of a fixed histogram.

    Parameters
    ----------
    counts : sequence of B finite nonnegative numbers (fractional counts
        allowed), B >= 1.
    bin_edges : sequence of B + 1 strictly increasing finite numbers.
    threshold_range : inclusive [lo, hi]; candidate splits s are restricted
        to lo <= bin_edges[s + 1] <= hi.

    Returns
    -------
    dict with exactly the keys status, split_index, threshold, criterion.
    For status 'OK', split_index is the zero-based index of the last bin of
    class 0, threshold = bin_edges[split_index + 1] and criterion is the
    objective J at that split. For status 'NO_VALID_SPLIT' the three
    numerical fields are None.
    """
    def finite(value, what):
        try:
            number = float(value)
        except (TypeError, ValueError):
            raise ValueError("%s must be numeric" % what)
        if math.isnan(number) or math.isinf(number):
            raise ValueError("%s must be finite" % what)
        return number

    c = [finite(v, "counts") for v in counts]
    if len(c) < 1:
        raise ValueError("counts must contain at least one bin")
    if any(v < 0.0 for v in c):
        raise ValueError("counts must be nonnegative")
    e = [finite(v, "bin_edges") for v in bin_edges]
    if len(e) != len(c) + 1:
        raise ValueError("bin_edges must have exactly len(counts) + 1 entries")
    if any(e[i + 1] <= e[i] for i in range(len(e) - 1)):
        raise ValueError("bin_edges must be increasing")
    bounds = list(threshold_range)
    if len(bounds) != 2:
        raise ValueError("threshold_range must be [lo, hi]")
    lo = finite(bounds[0], "threshold_range lo")
    hi = finite(bounds[1], "threshold_range hi")

    no_split = {"status": "NO_VALID_SPLIT", "split_index": None,
                "threshold": None, "criterion": None}

    B = len(c)
    total = math.fsum(c)
    if total <= 0.0:
        # all-zero counts (or empty histogram) -> no split
        return no_split

    centers = [0.5 * (e[i] + e[i + 1]) for i in range(B)]

    def class_moments(i0, i1):
        mass = math.fsum(c[i0:i1])
        if mass <= 0.0:
            return None  # empty class
        # A class has zero (non-positive) variance exactly when fewer than
        # two of its bins have a positive count; decide by that rule, not by
        # testing the floating-point variance against zero.
        if sum(1 for v in c[i0:i1] if v > 0.0) < 2:
            return None
        mean = math.fsum(c[i] * centers[i] for i in range(i0, i1)) / mass
        var = math.fsum(c[i] * (centers[i] - mean) ** 2
                        for i in range(i0, i1)) / mass  # population variance
        if var <= 0.0:
            return None
        return mass / total, var

    candidates = []
    for s in range(B - 1):
        edge = e[s + 1]
        if edge < lo or edge > hi:
            continue
        left = class_moments(0, s + 1)
        right = class_moments(s + 1, B)
        if left is None or right is None:
            continue
        p0, var0 = left
        p1, var1 = right
        sigma0 = math.sqrt(var0)
        sigma1 = math.sqrt(var1)
        j = (1.0
             + 2.0 * (p0 * math.log(sigma0) + p1 * math.log(sigma1))
             - 2.0 * (p0 * math.log(p0) + p1 * math.log(p1)))
        candidates.append((s, j))

    if not candidates:
        return no_split
    j_min = min(j for s, j in candidates)
    for s, j in candidates:  # candidates are in increasing s order
        if j <= j_min + 1e-12:
            return {"status": "OK", "split_index": int(s),
                    "threshold": float(e[s + 1]), "criterion": float(j)}
    return no_split


def _window_rectangle(cfg):
    """Axis-aligned window rectangle built from the frozen affine grid."""
    tr = cfg["window_transform"]
    x0 = float(tr[2])
    y0 = float(tr[5])
    width = int(cfg["width"])
    height = int(cfg["height"])
    x1 = x0 + float(tr[0]) * width + float(tr[1]) * height
    y1 = y0 + float(tr[3]) * width + float(tr[4]) * height
    coords = [min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1)]
    return ee.Geometry.Rectangle(coords, proj=ee.Projection(cfg["crs"]),
                                 geodesic=False)


def _reduction_kwargs(cfg, geometry):
    return {
        "geometry": geometry,
        "crs": cfg["crs"],
        "crsTransform": cfg["window_transform"],
        "maxPixels": int(cfg.get("max_pixels", 100000000)),
        "tileScale": int(cfg.get("tile_scale", 4)),
        "bestEffort": False,
    }


def _histogram_counts(raw, spec):
    """Transport a fixedHistogram reduction result into exactly `bins` counts.

    Missing/null/empty results become all-zero counts; a malformed non-empty
    result is an error.
    """
    lo = float(spec["min"])
    hi = float(spec["max"])
    bins = int(spec["bins"])
    counts = [0] * bins
    if raw is None:
        return counts
    if not isinstance(raw, (list, tuple)):
        raise ValueError("malformed histogram reduction result")
    if len(raw) == 0:
        return counts
    width = (hi - lo) / bins
    seen = set()
    for pair in raw:
        if not isinstance(pair, (list, tuple)) or len(pair) != 2:
            raise ValueError("malformed histogram entry")
        left, count = pair
        if (left is None or count is None
                or isinstance(left, bool) or isinstance(count, bool)):
            raise ValueError("malformed histogram entry")
        try:
            left = float(left)
            count = float(count)
        except (TypeError, ValueError):
            raise ValueError("malformed histogram entry")
        if not math.isfinite(left) or not math.isfinite(count) or count < 0.0:
            raise ValueError("malformed histogram entry")
        position = (left - lo) / width
        index = int(round(position))
        if index < 0 or index >= bins or abs(position - index) > 1e-6:
            raise ValueError("histogram bin edge does not match the fixed layout")
        if index in seen:
            raise ValueError("duplicate histogram bin")
        seen.add(index)
        counts[index] = int(count) if count.is_integer() else count
    return counts


def main():
    cfg = json.loads(Path("task.json").read_text(encoding="utf-8"))
    inputs = rio.get_inputs()  # initialises Earth Engine; first EE-related call
    county = inputs["county_mask"]
    jrc_wc = inputs["jrc_waterclass"]
    jrc_obs = inputs["jrc_valid_obs"]

    spec = cfg["histogram"]
    lo = float(spec["min"])
    hi = float(spec["max"])
    bins = int(spec["bins"])
    bin_edges = [lo + i * (hi - lo) / bins for i in range(bins + 1)]
    geometry = _window_rectangle(cfg)
    reducer = ee.Reducer.fixedHistogram(lo, hi, bins, False).unweighted()

    # Sentinel-1 VV (already dB): keep each scene's observation mask, add the
    # county mask, no filtering or other scientific processing.
    vv = {}
    for date in ("pre", "post"):
        scene = ee.Image(cfg[date + "_id"]).select("VV").toDouble()
        vv[date] = scene.updateMask(county)

    all_masked = ee.Image.constant(0).updateMask(ee.Image.constant(0))

    dates = {}
    waters = {}
    for date in ("pre", "post"):
        reduced = vv[date].reduceRegion(
            reducer=reducer, **_reduction_kwargs(cfg, geometry)).getInfo()
        raw = reduced.get("VV") if isinstance(reduced, dict) else None
        counts = _histogram_counts(raw, spec)
        split = kittler_split(counts, bin_edges, cfg["threshold_range"])
        dates[date] = {
            "status": split["status"],
            "split_index": split["split_index"],
            "threshold": split["threshold"],
            "criterion": split["criterion"],
            "histogram_counts": counts,
        }
        if split["status"] == "OK":
            # strict inequality: equality with the threshold is non-water;
            # defined at every county pixel valid on this date.
            waters[date] = vv[date].lt(split["threshold"])
        else:
            waters[date] = all_masked

    # JRC known = waterClass in {1,2,3} OR (waterClass masked AND valid_obs > 0)
    known = (jrc_wc.eq(1).Or(jrc_wc.eq(2)).Or(jrc_wc.eq(3)).unmask(0)
             .Or(jrc_wc.mask().Not().And(jrc_obs.gt(0)).unmask(0)))
    permanent = jrc_wc.eq(3).unmask(0)

    both_ok = (dates["pre"]["status"] == "OK"
               and dates["post"]["status"] == "OK")
    if both_ok:
        flood_domain = (county.And(vv["pre"].mask())
                        .And(vv["post"].mask()).And(known))
        flood = (waters["post"].And(waters["pre"].Not())
                 .And(permanent.Not()).updateMask(flood_domain))
    else:
        flood = all_masked

    outputs = {
        "pre_water": rio.save_raster(waters["pre"], "pre_water"),
        "post_water": rio.save_raster(waters["post"], "post_water"),
        "flood": rio.save_raster(flood, "flood"),
    }
    exports_completed = all(
        isinstance(outputs[name], dict) and outputs[name].get("status") == "completed"
        for name in ("pre_water", "post_water", "flood")
    )
    status = "OK" if (both_ok and exports_completed) else "NO_VALID_SPLIT"
    result = {
        "task_id": cfg["task_id"],
        "status": status,
        "pre": dates["pre"],
        "post": dates["post"],
        "outputs": outputs,
    }
    Path("result.json").write_text(json.dumps(result, allow_nan=False),
                                   encoding="utf-8")
    print("SOLUTION_DONE", cfg["task_id"], status,
          dates["pre"]["split_index"], dates["pre"]["threshold"],
          dates["post"]["split_index"], dates["post"]["threshold"])


if __name__ == "__main__":
    main()