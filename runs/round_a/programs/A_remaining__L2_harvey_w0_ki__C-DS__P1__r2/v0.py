#!/usr/bin/env python3
"""L2 global Kittler pre/post flood workflow (Harvey window, Harris County)."""

from __future__ import annotations

import json
import math
from pathlib import Path

__all__ = ["kittler_split"]


# ---------------------------------------------------------------------------
# Pure function
# ---------------------------------------------------------------------------
def _no_split() -> dict:
    return {
        "status": "NO_VALID_SPLIT",
        "split_index": None,
        "threshold": None,
        "criterion": None,
    }


def kittler_split(counts, bin_edges, threshold_range):
    """Kittler minimum-error-threshold split over a fixed histogram.

    Parameters
    ----------
    counts : sequence of B finite non-negative numbers (fractional allowed)
    bin_edges : sequence of B+1 finite, strictly increasing bin edges
    threshold_range : (lo, hi) inclusive candidate boundary range

    Returns
    -------
    dict with exactly status, split_index, threshold, criterion
    """
    counts = [float(c) for c in counts]
    edges = [float(e) for e in bin_edges]
    B = len(counts)

    if len(edges) != B + 1:
        raise ValueError("bin_edges must have len(counts)+1 entries")

    total = 0.0
    for c in counts:
        if not math.isfinite(c) or c < 0.0:
            raise ValueError("counts must be finite and non-negative")
        total += c

    for i in range(B):
        if not math.isfinite(edges[i]) or not math.isfinite(edges[i + 1]):
            raise ValueError("bin_edges must be finite")
        if not edges[i] < edges[i + 1]:
            raise ValueError("bin_edges must be strictly increasing")

    lo = float(threshold_range[0])
    hi = float(threshold_range[1])

    if B < 2 or total <= 0.0:
        return _no_split()

    centres = [(edges[i] + edges[i + 1]) * 0.5 for i in range(B)]

    n_pref = [0.0] * (B + 1)
    nx_pref = [0.0] * (B + 1)
    nx2_pref = [0.0] * (B + 1)
    pos_pref = [0] * (B + 1)

    for i in range(B):
        c = counts[i]
        x = centres[i]
        n_pref[i + 1] = n_pref[i] + c
        nx_pref[i + 1] = nx_pref[i] + c * x
        nx2_pref[i + 1] = nx2_pref[i] + c * x * x
        pos_pref[i + 1] = pos_pref[i] + (1 if c > 0.0 else 0)

    n_total = n_pref[B]
    n_pos_total = pos_pref[B]

    candidates = []
    for s in range(0, B - 1):
        boundary = edges[s + 1]
        if boundary < lo or boundary > hi:
            continue

        n0 = n_pref[s + 1]
        n1 = n_total - n0
        if n0 <= 0.0 or n1 <= 0.0:
            continue

        # A class has zero (non-positive) variance exactly when fewer than two
        # of its bins hold a positive count.
        if pos_pref[s + 1] < 2 or (n_pos_total - pos_pref[s + 1]) < 2:
            continue

        m0 = nx_pref[s + 1] / n0
        m1 = (nx_pref[B] - nx_pref[s + 1]) / n1
        v0 = nx2_pref[s + 1] / n0 - m0 * m0
        v1 = (nx2_pref[B] - nx2_pref[s + 1]) / n1 - m1 * m1
        if v0 <= 0.0 or v1 <= 0.0:
            continue

        sd0 = math.sqrt(v0)
        sd1 = math.sqrt(v1)
        p0 = n0 / n_total
        p1 = n1 / n_total

        J = (
            1.0
            + 2.0 * (p0 * math.log(sd0) + p1 * math.log(sd1))
            - 2.0 * (p0 * math.log(p0) + p1 * math.log(p1))
        )
        candidates.append((s, boundary, J))

    if not candidates:
        return _no_split()

    j_min = min(item[2] for item in candidates)
    for s, boundary, J in candidates:
        if J <= j_min + 1e-12:
            return {
                "status": "OK",
                "split_index": int(s),
                "threshold": float(boundary),
                "criterion": float(J),
            }
    return _no_split()


# ---------------------------------------------------------------------------
# Earth Engine helpers (never executed at import time)
# ---------------------------------------------------------------------------
def _window_geometry(ee, task):
    a, b, c, d, e, f = [float(v) for v in task["window_transform"]]
    w = float(task["width"])
    h = float(task["height"])
    x0 = c
    y0 = f
    x1 = c + a * w
    y1 = f + e * h
    coords = [[x0, y0], [x1, y0], [x1, y1], [x0, y1], [x0, y0]]
    return ee.Geometry.Rectangle(
        coords, proj=ee.Projection(task["crs"]), geodesic=False
    )


def _parse_hist(info, nbins):
    """Turn a reduceRegion(fixedHistogram) result into a list of counts."""
    if not info:
        return [0] * nbins
    hist = info.get("VV")
    if hist is None and len(info) == 1:
        hist = next(iter(info.values()))
    if hist is None:
        return [0] * nbins
    if not isinstance(hist, (list, tuple)) or len(hist) == 0:
        return [0] * nbins

    counts = []
    for pair in hist:
        if not isinstance(pair, (list, tuple)) or len(pair) != 2:
            raise ValueError("malformed histogram entry")
        counts.append(int(round(float(pair[1]))))
    if len(counts) != nbins:
        raise ValueError("malformed histogram length")
    return counts


def _histogram_counts(ee, image, geom, task):
    nbins = int(task["histogram"]["bins"])
    hmin = float(task["histogram"]["min"])
    hmax = float(task["histogram"]["max"])

    reducer = ee.Reducer.fixedHistogram(hmin, hmax, nbins, False).unweighted()
    banded = image.rename("VV")
    result = banded.reduceRegion(
        reducer=reducer,
        geometry=geom,
        crs=task["crs"],
        crsTransform=list(task["window_transform"]),
        maxPixels=int(task["max_pixels"]),
        tileScale=float(task["tile_scale"]),
        bestEffort=False,
    )
    return _parse_hist(result.getInfo(), nbins)


def _blank_image(ee):
    """Fully masked single-band image (mask 0 everywhere)."""
    return ee.Image(0).updateMask(ee.Image(0))


def _water_image(vv, threshold, county_mask_img):
    return vv.lt(threshold).updateMask(county_mask_img)


def _date_entry(res, counts):
    return {
        "status": res["status"],
        "split_index": res["split_index"],
        "threshold": res["threshold"],
        "criterion": res["criterion"],
        "histogram_counts": [int(c) for c in counts],
    }


# ---------------------------------------------------------------------------
# Main flow
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import ee
    import runner_io_s24

    task = json.loads(Path("task.json").read_text(encoding="utf-8"))

    inputs = runner_io_s24.get_inputs()
    county = ee.Image(inputs["county_mask"]).rename("county")
    jrc_wc = ee.Image(inputs["jrc_waterclass"])
    jrc_obs = ee.Image(inputs["jrc_valid_obs"])

    cmask = county.mask()  # 1 inside county, 0 outside (unmasked image)

    geom = _window_geometry(ee, task)

    nbins = int(task["histogram"]["bins"])
    hmin = float(task["histogram"]["min"])
    hmax = float(task["histogram"]["max"])
    step = (hmax - hmin) / float(nbins)
    edges = [hmin + i * step for i in range(nbins + 1)]
    trange = (
        float(task["threshold_range"][0]),
        float(task["threshold_range"][1]),
    )

    vv_pre = ee.Image(task["pre_id"]).select(["VV"])
    vv_post = ee.Image(task["post_id"]).select(["VV"])

    # Histograms: full window rectangle, county + observation masks, VV only.
    pre_counts = _histogram_counts(ee, vv_pre.updateMask(cmask), geom, task)
    post_counts = _histogram_counts(ee, vv_post.updateMask(cmask), geom, task)

    pre_res = kittler_split(pre_counts, edges, trange)
    post_res = kittler_split(post_counts, edges, trange)

    pre_ok = pre_res["status"] == "OK"
    post_ok = post_res["status"] == "OK"

    pre_water = (
        _water_image(vv_pre, pre_res["threshold"], cmask)
        if pre_ok
        else _blank_image(ee)
    )
    post_water = (
        _water_image(vv_post, post_res["threshold"], cmask)
        if post_ok
        else _blank_image(ee)
    )

    if pre_ok and post_ok:
        # JRC known: waterClass in {1,2,3} OR (masked waterClass AND valid_obs>0)
        has_wc = jrc_wc.mask().gt(0)
        wc_val = jrc_wc.unmask(0)
        known_class = has_wc.And(wc_val.gte(1)).And(wc_val.lte(3))
        known_obs = has_wc.Not().And(jrc_obs.unmask(0).gt(0))
        known = known_class.Or(known_obs)
        permanent = wc_val.eq(3)

        pre_valid = vv_pre.mask().gt(0)
        post_valid = vv_post.mask().gt(0)
        domain = cmask.And(pre_valid).And(post_valid).And(known)

        flood_val = (
            post_water.unmask(0)
            .And(pre_water.unmask(0).Not())
            .And(permanent.Not())
        )
        flood = flood_val.updateMask(domain)
    else:
        flood = _blank_image(ee)

    receipt_pre = runner_io_s24.save_raster(pre_water.rename("pre_water"), "pre_water")
    receipt_post = runner_io_s24.save_raster(
        post_water.rename("post_water"), "post_water"
    )
    receipt_flood = runner_io_s24.save_raster(flood.rename("flood"), "flood")

    exports_ok = all(
        isinstance(r, dict) and r.get("status") == "completed"
        for r in (receipt_pre, receipt_post, receipt_flood)
    )
    top_status = "OK" if (pre_ok and post_ok and exports_ok) else "NO_VALID_SPLIT"

    result = {
        "task_id": task["task_id"],
        "status": top_status,
        "pre": _date_entry(pre_res, pre_counts),
        "post": _date_entry(post_res, post_counts),
        "outputs": {
            "pre_water": receipt_pre,
            "post_water": receipt_post,
            "flood": receipt_flood,
        },
    }

    Path("result.json").write_text(
        json.dumps(result, indent=2, allow_nan=False), encoding="utf-8"
    )
