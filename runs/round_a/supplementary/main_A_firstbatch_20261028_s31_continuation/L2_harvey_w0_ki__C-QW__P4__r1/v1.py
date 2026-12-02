"""Solution for task L2_harvey_w0_ki: global Kittler pre/post flood workflow.

The module-level pure function kittler_split() performs the Kittler-Maler-Sanchez
minimum-error threshold search on a fixed histogram. The main flow (behind
``if __name__ == "__main__":``) reads task.json, obtains the frozen inputs from
runner_io_s24, computes one fixed histogram per Sentinel-1 date over the full
window rectangle (county mask AND VV observation mask, no JRC condition), calls
the pure function with the actual GEE results, builds the water/flood images
from its return values, exports the three allowed rasters with
runner_io_s24.save_raster and writes result.json.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np


def kittler_split(counts, bin_edges, threshold_range):
    """Pure Kittler-Maler-Sanchez split search. No GEE calls, no file/network I/O.

    Parameters
    ----------
    counts : sequence of B finite nonnegative numbers (fractional allowed)
    bin_edges : sequence of B+1 finite strictly increasing bin edges
    threshold_range : inclusive [lo, hi]; candidates restricted to
        lo <= bin_edges[s+1] <= hi

    Returns
    -------
    dict with exactly the keys status, split_index, threshold, criterion.
    status is "OK" (split_index = last bin index of class 0, threshold =
    bin_edges[split_index+1], criterion = J at the chosen split) or
    "NO_VALID_SPLIT" with all three numerical fields None.
    """
    c = np.asarray(counts, dtype=float)
    e = np.asarray(bin_edges, dtype=float)
    if c.ndim != 1:
        raise ValueError("counts must be a 1-D sequence")
    if e.ndim != 1:
        raise ValueError("bin_edges must be a 1-D sequence")
    b = int(c.size)
    if b < 1:
        raise ValueError("counts must contain at least one bin")
    if int(e.size) != b + 1:
        raise ValueError("bin_edges must contain exactly len(counts) + 1 edges")
    if not np.all(np.isfinite(c)):
        raise ValueError("counts must be finite")
    if np.any(c < 0.0):
        raise ValueError("counts must be nonnegative")
    if not np.all(np.isfinite(e)):
        raise ValueError("bin_edges must be finite")
    if b >= 1 and np.any(np.diff(e) <= 0.0):
        raise ValueError("bin_edges must be strictly increasing")
    rng = list(threshold_range)
    if len(rng) != 2:
        raise ValueError("threshold_range must contain exactly two entries")
    lo = float(rng[0])
    hi = float(rng[1])
    if not (math.isfinite(lo) and math.isfinite(hi)):
        raise ValueError("threshold_range entries must be finite")
    if lo > hi:
        raise ValueError("threshold_range lo must be <= hi")

    no_split = {
        "status": "NO_VALID_SPLIT",
        "split_index": None,
        "threshold": None,
        "criterion": None,
    }

    total = float(np.sum(c))
    if not (total > 0.0) or not math.isfinite(total):
        # All-zero counts: no acceptable split exists.
        return no_split

    # Bin centres x_i = (edge_i + edge_{i+1}) / 2.
    x = 0.5 * (e[:-1] + e[1:])

    # Prefix sums of counts and count-weighted centres.
    csum = np.concatenate(([0.0], np.cumsum(c)))
    cx = np.concatenate(([0.0], np.cumsum(c * x)))
    pos = (c > 0.0).astype(np.int64)
    psum = np.concatenate(([0], np.cumsum(pos)))

    candidates = []
    for s in range(b - 1):
        thr = float(e[s + 1])
        if thr < lo or thr > hi:
            continue
        n0 = float(csum[s + 1])
        n1 = total - n0
        p0 = int(psum[s + 1])
        p1 = int(psum[b]) - p0
        # A class is empty or has non-positive variance exactly when fewer than
        # two of its bins carry a positive count (applied directly, not via a
        # floating-point variance test).
        if p0 < 2 or p1 < 2:
            continue
        mu0 = float(cx[s + 1]) / n0
        seg0 = c[: s + 1]
        xs0 = x[: s + 1]
        var0 = float(np.sum(seg0 * (xs0 - mu0) ** 2)) / n0
        seg1 = c[s + 1 :]
        xs1 = x[s + 1 :]
        mu1 = float(np.sum(seg1 * xs1)) / n1
        var1 = float(np.sum(seg1 * (xs1 - mu1) ** 2)) / n1
        if not (var0 > 0.0 and var1 > 0.0 and math.isfinite(var0) and math.isfinite(var1)):
            continue  # defensive; excluded already by the positive-bin rule
        big_p0 = n0 / total
        big_p1 = n1 / total
        sigma0 = math.sqrt(var0)
        sigma1 = math.sqrt(var1)
        j = (
            1.0
            + 2.0 * (big_p0 * math.log(sigma0) + big_p1 * math.log(sigma1))
            - 2.0 * (big_p0 * math.log(big_p0) + big_p1 * math.log(big_p1))
        )
        if not math.isfinite(j):
            continue
        candidates.append((s, thr, j))

    if not candidates:
        return no_split

    j_min = min(item[2] for item in candidates)
    for s, thr, j in candidates:  # candidates are in increasing s order
        if j <= j_min + 1e-12:
            return {
                "status": "OK",
                "split_index": int(s),
                "threshold": float(thr),
                "criterion": float(j),
            }
    return no_split  # unreachable


def _counts_from_reduction(result, nbins):
    """Extract fixed-histogram counts from a reduceRegion result.

    Missing/null/empty reduction results yield nbins zero counts; a malformed
    non-empty histogram raises an error.
    """
    zeros = [0.0] * nbins
    if result is None:
        return zeros
    if not isinstance(result, dict):
        getter = getattr(result, "getInfo", None)
        if callable(getter):
            result = getter()
        else:
            raise ValueError("unexpected reduction result type")
        if result is None:
            return zeros
        if not isinstance(result, dict):
            raise ValueError("unexpected reduction result type")
    counts = result.get("histogram")
    if counts is None:
        matches = [k for k in result.keys() if "histogram" in str(k).lower()]
        if len(matches) == 1:
            counts = result[matches[0]]
    if counts is None:
        return zeros
    if not isinstance(counts, (list, tuple)):
        getter = getattr(counts, "getInfo", None)
        if callable(getter):
            counts = getter()
    if counts is None:
        return zeros
    if not isinstance(counts, (list, tuple)):
        raise ValueError("malformed histogram result")
    if len(counts) == 0:
        return zeros
    if len(counts) != nbins:
        raise ValueError("histogram reduction returned the wrong number of bins")
    out = []
    for v in counts:
        if v is None or isinstance(v, (bool, str, bytes)):
            raise ValueError("malformed histogram value")
        fv = float(v)
        if not math.isfinite(fv) or fv < 0.0:
            raise ValueError("malformed histogram value")
        out.append(fv)
    return out


def _window_rect(ee, task):
    """Axis-aligned window rectangle from the frozen affine grid."""
    a, b, c, d, e, f = [float(v) for v in task["window_transform"]]
    w = int(task["width"])
    h = int(task["height"])
    x_top_left = c
    y_top_left = f
    x_bottom_right = c + a * w + b * h
    y_bottom_right = f + d * w + e * h
    coords = [
        min(x_top_left, x_bottom_right),
        min(y_top_left, y_bottom_right),
        max(x_top_left, x_bottom_right),
        max(y_top_left, y_bottom_right),
    ]
    return ee.Geometry.Rectangle(coords, proj=ee.Projection(task["crs"]), geodesic=False)


def _fully_masked(ee):
    """Single-band image with unmasked value 0 nowhere (mask 0 everywhere)."""
    return ee.Image.constant(0).updateMask(ee.Image.constant(0))


def _json_number(v):
    fv = float(v)
    if fv.is_integer():
        return int(fv)
    return fv


def main():
    task = json.loads(Path("task.json").read_text(encoding="utf-8"))

    import runner_io_s24

    # get_inputs() initialises Earth Engine and must precede any other EE call.
    inputs = runner_io_s24.get_inputs()

    import ee

    county = inputs["county_mask"]
    rect = _window_rect(ee, task)

    hist_cfg = task["histogram"]
    hmin = float(hist_cfg["min"])
    hmax = float(hist_cfg["max"])
    nbins = int(hist_cfg["bins"])
    step = (hmax - hmin) / nbins
    edges = [hmin + i * step for i in range(nbins + 1)]
    thr_range = [float(task["threshold_range"][0]), float(task["threshold_range"][1])]

    reducer = ee.Reducer.fixedHistogram(hmin, hmax, nbins, False).unweighted()

    dates = {}
    for key in ("pre", "post"):
        vv = ee.Image(task[key + "_id"]).select("VV")  # already dB, no filtering
        # Statistics domain: county AND the scene's own VV observation mask.
        masked_vv = vv.updateMask(vv.mask().And(county.mask()))
        result = masked_vv.reduceRegion(
            reducer=reducer,
            geometry=rect,
            crs=task["crs"],
            crsTransform=task["window_transform"],
            maxPixels=int(task["max_pixels"]),
            tileScale=int(task["tile_scale"]),
            bestEffort=False,
        )
        counts = _counts_from_reduction(result, nbins)
        split = kittler_split(counts, edges, thr_range)
        dates[key] = {"vv": vv, "counts": counts, "split": split}

    pre_ok = dates["pre"]["split"]["status"] == "OK"
    post_ok = dates["post"]["split"]["status"] == "OK"

    # Per-date water: VV < threshold (equality is non-water), defined at every
    # county pixel valid on that date; entirely masked when the date is not OK.
    waters = {}
    for key in ("pre", "post"):
        d = dates[key]
        if d["split"]["status"] == "OK":
            vv = d["vv"]
            waters[key] = vv.lt(d["split"]["threshold"]).updateMask(
                county.mask().And(vv.mask())
            )
        else:
            waters[key] = _fully_masked(ee)

    # Flood = post_water AND NOT pre_water AND NOT permanent, defined only where
    # county, both VV observations, JRC known and both thresholds are valid.
    if pre_ok and post_ok:
        wc = inputs["jrc_waterclass"]
        obs = inputs["jrc_valid_obs"]
        wcu = wc.unmask(0)
        # JRC known: waterClass in {1,2,3} OR (waterClass masked AND valid_obs > 0).
        known = wcu.gte(1).And(wcu.lte(3)).Or(wc.mask().eq(0).And(obs.unmask(0).gt(0)))
        permanent = wcu.eq(3)
        vv_pre = dates["pre"]["vv"]
        vv_post = dates["post"]["vv"]
        value = (
            vv_post.lt(dates["post"]["split"]["threshold"])
            .And(vv_pre.lt(dates["pre"]["split"]["threshold"]).Not())
            .And(permanent.Not())
        )
        valid = county.mask().And(vv_pre.mask()).And(vv_post.mask()).And(known)
        flood = value.updateMask(valid)
    else:
        flood = _fully_masked(ee)

    receipts = {
        "pre_water": runner_io_s24.save_raster(waters["pre"], "pre_water"),
        "post_water": runner_io_s24.save_raster(waters["post"], "post_water"),
        "flood": runner_io_s24.save_raster(flood, "flood"),
    }

    exports_completed = all(
        isinstance(receipts[name], dict) and receipts[name].get("status") == "completed"
        for name in ("pre_water", "post_water", "flood")
    )
    top_status = "OK" if (pre_ok and post_ok and exports_completed) else "NO_VALID_SPLIT"

    def date_block(key):
        split = dates[key]["split"]
        return {
            "status": split["status"],
            "split_index": None if split["split_index"] is None else int(split["split_index"]),
            "threshold": None if split["threshold"] is None else float(split["threshold"]),
            "criterion": None if split["criterion"] is None else float(split["criterion"]),
            "histogram_counts": [_json_number(v) for v in dates[key]["counts"]],
        }

    result = {
        "task_id": task["task_id"],
        "status": top_status,
        "pre": date_block("pre"),
        "post": date_block("post"),
        "outputs": receipts,
    }
    Path("result.json").write_text(
        json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
