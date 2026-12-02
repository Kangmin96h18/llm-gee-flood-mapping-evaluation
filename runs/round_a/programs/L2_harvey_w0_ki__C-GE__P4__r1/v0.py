from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Sequence


def kittler_split(
    counts: Sequence[float],
    bin_edges: Sequence[float],
    threshold_range: Sequence[float],
) -> dict[str, Any]:
    """Compute the minimum-error Kittler-Illingworth split for a binned histogram."""
    if counts is None or bin_edges is None or threshold_range is None:
        raise ValueError("counts, bin_edges, and threshold_range must not be None")

    counts_list = [float(c) for c in counts]
    edges_list = [float(e) for e in bin_edges]
    range_list = [float(r) for r in threshold_range]

    b_count = len(counts_list)
    if b_count < 1:
        raise ValueError("counts must contain at least 1 bin")
    if len(edges_list) != b_count + 1:
        raise ValueError("bin_edges must have length len(counts) + 1")
    if len(range_list) != 2:
        raise ValueError("threshold_range must have length 2")

    lo, hi = range_list[0], range_list[1]
    if not (math.isfinite(lo) and math.isfinite(hi)) or lo > hi:
        raise ValueError("threshold_range must be finite [lo, hi] with lo <= hi")

    for c in counts_list:
        if not math.isfinite(c) or c < 0.0:
            raise ValueError("counts must be finite and nonnegative")

    for i, e in enumerate(edges_list):
        if not math.isfinite(e):
            raise ValueError("bin_edges must be finite")
        if i > 0 and not (edges_list[i - 1] < e):
            raise ValueError("bin_edges must be strictly increasing")

    total_count = math.fsum(counts_list)
    if total_count <= 0.0 or b_count < 2:
        return {
            "status": "NO_VALID_SPLIT",
            "split_index": None,
            "threshold": None,
            "criterion": None,
        }

    centers = [0.5 * (edges_list[i] + edges_list[i + 1]) for i in range(b_count)]

    candidates: list[tuple[int, float]] = []
    for s in range(b_count - 1):
        boundary = edges_list[s + 1]
        if boundary < lo or boundary > hi:
            continue

        c0 = counts_list[: s + 1]
        c1 = counts_list[s + 1 :]

        pos0 = sum(1 for c in c0 if c > 0.0)
        pos1 = sum(1 for c in c1 if c > 0.0)
        if pos0 < 2 or pos1 < 2:
            continue

        n0 = math.fsum(c0)
        n1 = math.fsum(c1)
        if n0 <= 0.0 or n1 <= 0.0:
            continue

        x0 = centers[: s + 1]
        x1 = centers[s + 1 :]

        mu0 = math.fsum(c * x for c, x in zip(c0, x0)) / n0
        mu1 = math.fsum(c * x for c, x in zip(c1, x1)) / n1

        var0 = math.fsum(c * (x - mu0) * (x - mu0) for c, x in zip(c0, x0)) / n0
        var1 = math.fsum(c * (x - mu1) * (x - mu1) for c, x in zip(c1, x1)) / n1

        if var0 <= 0.0 or var1 <= 0.0:
            continue

        sigma0 = math.sqrt(var0)
        sigma1 = math.sqrt(var1)
        p0 = n0 / total_count
        p1 = n1 / total_count

        j_val = (
            1.0
            + 2.0 * (p0 * math.log(sigma0) + p1 * math.log(sigma1))
            - 2.0 * (p0 * math.log(p0) + p1 * math.log(p1))
        )
        if math.isfinite(j_val):
            candidates.append((s, j_val))

    if not candidates:
        return {
            "status": "NO_VALID_SPLIT",
            "split_index": None,
            "threshold": None,
            "criterion": None,
        }

    j_min = min(j_val for _, j_val in candidates)
    best_s, best_j = next((s, j_val) for s, j_val in candidates if j_val <= j_min + 1e-12)

    return {
        "status": "OK",
        "split_index": int(best_s),
        "threshold": float(edges_list[best_s + 1]),
        "criterion": float(best_j),
    }


def _extract_histogram_counts(
    raw_hist: Any, expected_bins: int, h_min: float, h_max: float
) -> list[int | float]:
    if raw_hist is None or raw_hist == []:
        return [0] * expected_bins
    if not isinstance(raw_hist, list) or len(raw_hist) != expected_bins:
        raise ValueError(f"Malformed histogram: expected {expected_bins} bins")

    step = (h_max - h_min) / float(expected_bins)
    counts: list[int | float] = []
    for i, row in enumerate(raw_hist):
        if not isinstance(row, (list, tuple)) or len(row) != 2:
            raise ValueError(f"Malformed histogram bin at index {i}")
        edge_val, count_val = float(row[0]), float(row[1])
        expected_edge = h_min + i * step
        if not math.isfinite(edge_val) or abs(edge_val - expected_edge) > 1e-6:
            raise ValueError(f"Histogram bin edge mismatch at index {i}: {edge_val} vs {expected_edge}")
        if not math.isfinite(count_val) or count_val < 0.0:
            raise ValueError(f"Invalid histogram count at index {i}: {count_val}")
        if count_val.is_integer():
            counts.append(int(round(count_val)))
        else:
            counts.append(float(count_val))
    return counts


def main() -> None:
    import ee
    import runner_io_s24

    task = json.loads(Path("task.json").read_text(encoding="utf-8"))
    inputs = runner_io_s24.get_inputs()

    county_mask = inputs["county_mask"]
    jrc_waterclass = inputs["jrc_waterclass"]
    jrc_valid_obs = inputs["jrc_valid_obs"]

    crs = task["crs"]
    transform = task["window_transform"]
    width = int(task["width"])
    height = int(task["height"])

    a, b, c, d, e, f = [float(x) for x in transform]
    if b != 0.0 or d != 0.0:
        raise ValueError("Expected axis-aligned window_transform")

    x0, x1 = c, c + width * a
    y0, y1 = f, f + height * e
    xmin, xmax = min(x0, x1), max(x0, x1)
    ymin, ymax = min(y0, y1), max(y0, y1)

    window_geom = ee.Geometry.Rectangle(
        [xmin, ymin, xmax, ymax],
        proj=ee.Projection(crs),
        geodesic=False,
    )

    hist_cfg = task["histogram"]
    h_min = float(hist_cfg["min"])
    h_max = float(hist_cfg["max"])
    h_bins = int(hist_cfg["bins"])
    bin_edges = [h_min + i * ((h_max - h_min) / float(h_bins)) for i in range(h_bins + 1)]
    threshold_range = [float(task["threshold_range"][0]), float(task["threshold_range"][1])]

    reducer = ee.Reducer.fixedHistogram(h_min, h_max, h_bins, False).unweighted()

    pre_vv = ee.Image(task["pre_id"]).select("VV")
    post_vv = ee.Image(task["post_id"]).select("VV")

    pre_masked = pre_vv.updateMask(county_mask)
    post_masked = post_vv.updateMask(county_mask)

    pre_red = pre_masked.reduceRegion(
        reducer=reducer,
        geometry=window_geom,
        crs=crs,
        crsTransform=transform,
        maxPixels=int(task["max_pixels"]),
        tileScale=int(task["tile_scale"]),
        bestEffort=False,
    ).getInfo()

    post_red = post_masked.reduceRegion(
        reducer=reducer,
        geometry=window_geom,
        crs=crs,
        crsTransform=transform,
        maxPixels=int(task["max_pixels"]),
        tileScale=int(task["tile_scale"]),
        bestEffort=False,
    ).getInfo()

    pre_counts = _extract_histogram_counts(pre_red.get("VV") if pre_red else None, h_bins, h_min, h_max)
    post_counts = _extract_histogram_counts(post_red.get("VV") if post_red else None, h_bins, h_min, h_max)

    pre_split = kittler_split(pre_counts, bin_edges, threshold_range)
    post_split = kittler_split(post_counts, bin_edges, threshold_range)

    county_valid = county_mask.mask().gt(0)
    pre_valid = county_valid.And(pre_vv.mask().gt(0))
    post_valid = county_valid.And(post_vv.mask().gt(0))

    wc_mask = jrc_waterclass.mask().gt(0)
    wc_val = jrc_waterclass.unmask(0)
    obs_mask = jrc_valid_obs.mask().gt(0)
    obs_val = jrc_valid_obs.unmask(0)

    jrc_known = wc_mask.And(wc_val.gte(1)).And(wc_val.lte(3)).Or(
        wc_mask.Not().And(obs_mask).And(obs_val.gt(0))
    )
    permanent = wc_mask.And(wc_val.eq(3))

    pre_ok = pre_split["status"] == "OK"
    post_ok = post_split["status"] == "OK"

    if pre_ok:
        pre_water_raw = pre_vv.lt(float(pre_split["threshold"]))
        pre_water_img = pre_water_raw.updateMask(pre_valid).rename("pre_water")
    else:
        pre_water_raw = None
        pre_water_img = ee.Image(0).updateMask(ee.Image(0)).rename("pre_water")

    if post_ok:
        post_water_raw = post_vv.lt(float(post_split["threshold"]))
        post_water_img = post_water_raw.updateMask(post_valid).rename("post_water")
    else:
        post_water_raw = None
        post_water_img = ee.Image(0).updateMask(ee.Image(0)).rename("post_water")

    if pre_ok and post_ok:
        flood_valid = pre_valid.And(post_valid).And(jrc_known)
        flood_raw = post_water_raw.And(pre_water_raw.Not()).And(permanent.Not())
        flood_img = flood_raw.updateMask(flood_valid).rename("flood")
    else:
        flood_img = ee.Image(0).updateMask(ee.Image(0)).rename("flood")

    pre_receipt = runner_io_s24.save_raster(pre_water_img, "pre_water")
    post_receipt = runner_io_s24.save_raster(post_water_img, "post_water")
    flood_receipt = runner_io_s24.save_raster(flood_img, "flood")

    if pre_ok and pre_receipt.get("value_counts", {}).get("0", 0) <= 0:
        raise RuntimeError("pre_water is OK but contains no classified zeros")
    if post_ok and post_receipt.get("value_counts", {}).get("0", 0) <= 0:
        raise RuntimeError("post_water is OK but contains no classified zeros")

    exports_ok = all(
        r.get("status") == "completed" for r in (pre_receipt, post_receipt, flood_receipt)
    )
    overall_status = "OK" if (pre_ok and post_ok and exports_ok) else "NO_VALID_SPLIT"

    result = {
        "task_id": task["task_id"],
        "status": overall_status,
        "pre": {
            "status": pre_split["status"],
            "split_index": pre_split["split_index"],
            "threshold": pre_split["threshold"],
            "criterion": pre_split["criterion"],
            "histogram_counts": pre_counts,
        },
        "post": {
            "status": post_split["status"],
            "split_index": post_split["split_index"],
            "threshold": post_split["threshold"],
            "criterion": post_split["criterion"],
            "histogram_counts": post_counts,
        },
        "outputs": {
            "pre_water": pre_receipt,
            "post_water": post_receipt,
            "flood": flood_receipt,
        },
    }

    Path("result.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
