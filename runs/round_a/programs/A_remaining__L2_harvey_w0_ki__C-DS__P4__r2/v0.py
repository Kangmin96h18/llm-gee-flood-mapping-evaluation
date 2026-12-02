#!/usr/bin/env python3
"""L2: global Kittler pre/post flood workflow (solution.py)."""

from __future__ import annotations

import json
import math
from pathlib import Path


# ---------------------------------------------------------------------------
# Pure function (no GEE, no I/O)
# ---------------------------------------------------------------------------
def kittler_split(counts, bin_edges, threshold_range):
    """Global Kittler (minimum-error) threshold from a histogram.

    counts          : B finite nonnegative counts (fractional allowed)
    bin_edges       : B+1 increasing finite bin edges
    threshold_range : inclusive (lo, hi) range of admissible split boundaries

    Returns {"status", "split_index", "threshold", "criterion"} only.
    """
    counts = [float(c) for c in counts]
    edges = [float(e) for e in bin_edges]
    lo = float(threshold_range[0])
    hi = float(threshold_range[1])

    no_result = {
        "status": "NO_VALID_SPLIT",
        "split_index": None,
        "threshold": None,
        "criterion": None,
    }

    n_bins = len(counts)
    if n_bins < 1 or len(edges) != n_bins + 1:
        raise ValueError("counts must have B entries and bin_edges B+1 entries")

    total = math.fsum(counts)
    if not (total > 0.0):
        return no_result

    centres = [(edges[i] + edges[i + 1]) / 2.0 for i in range(n_bins)]

    candidates = []  # (split_index, J) in increasing split order
    for s in range(n_bins - 1):
        boundary = edges[s + 1]
        if boundary < lo or boundary > hi:
            continue
        low_counts = counts[: s + 1]
        high_counts = counts[s + 1:]
        n0 = math.fsum(low_counts)
        n1 = math.fsum(high_counts)
        if n0 <= 0.0 or n1 <= 0.0:
            continue
        # A class has zero variance exactly when fewer than two of its bins
        # carry a positive count. Apply that rule directly.
        if sum(1 for c in low_counts if c > 0.0) < 2:
            continue
        if sum(1 for c in high_counts if c > 0.0) < 2:
            continue

        m0 = math.fsum(c * centres[i] for i, c in enumerate(low_counts)) / n0
        v0 = math.fsum(c * (centres[i] - m0) ** 2
                       for i, c in enumerate(low_counts)) / n0
        m1 = math.fsum(c * centres[s + 1 + i] for i, c in enumerate(high_counts)) / n1
        v1 = math.fsum(c * (centres[s + 1 + i] - m1) ** 2
                       for i, c in enumerate(high_counts)) / n1
        if not (v0 > 0.0 and v1 > 0.0):
            continue

        p0 = n0 / total
        p1 = n1 / total
        try:
            criterion = (
                1.0
                + 2.0 * (p0 * math.log(math.sqrt(v0)) + p1 * math.log(math.sqrt(v1)))
                - 2.0 * (p0 * math.log(p0) + p1 * math.log(p1))
            )
        except ValueError:
            continue
        if not math.isfinite(criterion):
            continue
        candidates.append((s, criterion))

    if not candidates:
        return no_result

    best = min(j for _, j in candidates)
    for s, j in candidates:  # increasing s -> smallest qualifying index
        if j <= best + 1e-12:
            return {
                "status": "OK",
                "split_index": int(s),
                "threshold": float(edges[s + 1]),
                "criterion": float(j),
            }
    return no_result


# ---------------------------------------------------------------------------
# Helpers for the main flow
# ---------------------------------------------------------------------------
def _window_rectangle(ee, task):
    a, b, c, d, e, f = [float(v) for v in task["window_transform"]]
    width = int(task["width"])
    height = int(task["height"])
    x0 = c
    y0 = f
    x1 = a * width + b * height + c
    y1 = d * width + e * height + f
    xmin, xmax = (x0, x1) if x0 <= x1 else (x1, x0)
    ymin, ymax = (y0, y1) if y0 <= y1 else (y1, y0)
    coords = [
        [xmin, ymin],
        [xmin, ymax],
        [xmax, ymax],
        [xmax, ymin],
    ]
    return ee.Geometry.Rectangle(
        coords, proj=ee.Projection(task["crs"]), geodesic=False
    )


def _histogram_counts(raw, n_bins):
    """Return the B counts of a fixedHistogram reduction result."""
    if raw is None:
        return [0] * n_bins
    if not isinstance(raw, (list, tuple)):
        raise ValueError("malformed histogram result")
    if len(raw) == 0:
        return [0] * n_bins
    if len(raw) != n_bins:
        raise ValueError("malformed histogram result: wrong bin count")
    counts = []
    for item in raw:
        if not isinstance(item, (list, tuple)) or len(item) < 2:
            raise ValueError("malformed histogram result: bad bin entry")
        value = item[1]
        if value is None:
            raise ValueError("malformed histogram result: null count")
        value = float(value)
        if not math.isfinite(value) or value < 0.0:
            raise ValueError("malformed histogram result: bad count")
        counts.append(value)
    return counts


def _json_count(value):
    fvalue = float(value)
    if not math.isfinite(fvalue):
        raise ValueError("non-finite histogram count")
    if fvalue.is_integer():
        return int(fvalue)
    return fvalue


def _mask_argument(image):
    """Mask image whose mask band equals its 0/1 values."""
    return image.selfMask()


def _empty_masked(ee, name):
    return ee.Image.constant(0).selfMask().rename(name)


# ---------------------------------------------------------------------------
# Main flow
# ---------------------------------------------------------------------------
def main():
    import ee
    import runner_io_s24

    task = json.loads(Path("task.json").read_text(encoding="utf-8"))

    inputs = runner_io_s24.get_inputs()
    county = ee.Image(inputs["county_mask"])
    waterclass = ee.Image(inputs["jrc_waterclass"])
    valid_obs = ee.Image(inputs["jrc_valid_obs"])

    hmin = float(task["histogram"]["min"])
    hmax = float(task["histogram"]["max"])
    n_bins = int(task["histogram"]["bins"])
    bin_edges = [hmin + i * (hmax - hmin) / n_bins for i in range(n_bins + 1)]
    threshold_range = [
        float(task["threshold_range"][0]),
        float(task["threshold_range"][1]),
    ]

    rectangle = _window_rectangle(ee, task)
    county_band = county.mask()  # 1 inside the county, 0 outside (full mask)
    county_mask_arg = _mask_argument(county_band)

    def date_histogram(scene_id):
        vv = ee.Image(scene_id).select("VV")
        domain = vv.updateMask(county_mask_arg)
        reducer = ee.Reducer.fixedHistogram(hmin, hmax, n_bins, False).unweighted()
        info = domain.reduceRegion(
            reducer=reducer,
            geometry=rectangle,
            crs=task["crs"],
            crsTransform=task["window_transform"],
            maxPixels=int(task["max_pixels"]),
            tileScale=int(task["tile_scale"]),
            bestEffort=False,
        ).getInfo()
        raw = info.get("VV") if isinstance(info, dict) else None
        return _histogram_counts(raw, n_bins)

    pre_counts = date_histogram(task["pre_id"])
    post_counts = date_histogram(task["post_id"])

    pre_split = kittler_split(pre_counts, bin_edges, threshold_range)
    post_split = kittler_split(post_counts, bin_edges, threshold_range)

    pre_ok = pre_split["status"] == "OK"
    post_ok = post_split["status"] == "OK"

    # Water images -------------------------------------------------------
    if pre_ok:
        pre_water = (
            ee.Image(task["pre_id"])
            .select("VV")
            .lt(float(pre_split["threshold"]))
            .updateMask(county_mask_arg)
            .rename("water")
        )
    else:
        pre_water = _empty_masked(ee, "water")

    if post_ok:
        post_water = (
            ee.Image(task["post_id"])
            .select("VV")
            .lt(float(post_split["threshold"]))
            .updateMask(county_mask_arg)
            .rename("water")
        )
    else:
        post_water = _empty_masked(ee, "water")

    # Flood image --------------------------------------------------------
    if pre_ok and post_ok:
        in_class = waterclass.gte(1).And(waterclass.lte(3)).unmask(0)
        class_missing = waterclass.mask().Not()
        obs_positive = valid_obs.gt(0).unmask(0)
        known = in_class.Or(class_missing.And(obs_positive))
        permanent = waterclass.eq(3).unmask(0)
        flood = (
            post_water.And(pre_water.Not())
            .And(permanent.Not())
            .updateMask(_mask_argument(known))
            .rename("flood")
        )
    else:
        flood = _empty_masked(ee, "flood")

    # Exports ------------------------------------------------------------
    receipts = {}
    receipts["pre_water"] = runner_io_s24.save_raster(pre_water, "pre_water")
    receipts["post_water"] = runner_io_s24.save_raster(post_water, "post_water")
    receipts["flood"] = runner_io_s24.save_raster(flood, "flood")

    def date_entry(counts, split):
        return {
            "status": split["status"],
            "split_index": (
                None if split["split_index"] is None else int(split["split_index"])
            ),
            "threshold": (
                None if split["threshold"] is None else float(split["threshold"])
            ),
            "criterion": (
                None if split["criterion"] is None else float(split["criterion"])
            ),
            "histogram_counts": [_json_count(c) for c in counts],
        }

    all_ok = pre_ok and post_ok
    exports_ok = all(
        isinstance(receipt, dict) and receipt.get("status") == "completed"
        for receipt in receipts.values()
    )
    status = "OK" if (all_ok and exports_ok) else "NO_VALID_SPLIT"

    result = {
        "task_id": task["task_id"],
        "status": status,
        "pre": date_entry(pre_counts, pre_split),
        "post": date_entry(post_counts, post_split),
        "outputs": {
            "pre_water": receipts["pre_water"],
            "post_water": receipts["post_water"],
            "flood": receipts["flood"],
        },
    }

    Path("result.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False),
        encoding="utf-8",
    )
    return result


if __name__ == "__main__":
    main()
