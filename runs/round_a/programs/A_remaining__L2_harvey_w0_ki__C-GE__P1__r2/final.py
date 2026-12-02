from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Sequence

import numpy as np


def _no_valid_split() -> dict[str, Any]:
    return {
        "status": "NO_VALID_SPLIT",
        "split_index": None,
        "threshold": None,
        "criterion": None,
    }


def kittler_split(
    counts: Sequence[float],
    bin_edges: Sequence[float],
    threshold_range: Sequence[float],
) -> dict[str, Any]:
    """Compute minimum-error Kittler-Illingworth split on a binned histogram."""
    c_arr = np.asarray(counts, dtype=np.float64)
    e_arr = np.asarray(bin_edges, dtype=np.float64)
    t_arr = np.asarray(threshold_range, dtype=np.float64)

    if c_arr.ndim != 1 or e_arr.ndim != 1 or t_arr.ndim != 1:
        raise ValueError("counts, bin_edges, and threshold_range must be 1D sequences")
    b_count = int(c_arr.size)
    if b_count < 1 or int(e_arr.size) != b_count + 1 or int(t_arr.size) != 2:
        raise ValueError("invalid lengths for counts, bin_edges, or threshold_range")
    if not (np.all(np.isfinite(c_arr)) and np.all(np.isfinite(e_arr)) and np.all(np.isfinite(t_arr))):
        raise ValueError("inputs must be finite")
    if np.any(c_arr < 0.0):
        raise ValueError("counts must be non-negative")
    if np.any(np.diff(e_arr) <= 0.0):
        raise ValueError("bin_edges must be strictly increasing")

    lo = float(t_arr[0])
    hi = float(t_arr[1])
    if lo > hi or b_count < 2:
        return _no_valid_split()

    total_count = float(np.sum(c_arr))
    if total_count <= 0.0:
        return _no_valid_split()

    centers = 0.5 * (e_arr[:-1] + e_arr[1:])
    candidates: list[tuple[int, float, float]] = []

    for s in range(b_count - 1):
        threshold = float(e_arr[s + 1])
        if threshold < lo or threshold > hi:
            continue

        c0 = c_arr[: s + 1]
        c1 = c_arr[s + 1 :]

        if int(np.count_nonzero(c0 > 0.0)) < 2 or int(np.count_nonzero(c1 > 0.0)) < 2:
            continue

        n0 = float(np.sum(c0))
        n1 = float(np.sum(c1))
        if n0 <= 0.0 or n1 <= 0.0:
            continue

        n_total = n0 + n1
        p0 = n0 / n_total
        p1 = n1 / n_total

        x0 = centers[: s + 1]
        x1 = centers[s + 1 :]

        mu0 = float(np.sum(c0 * x0)) / n0
        mu1 = float(np.sum(c1 * x1)) / n1

        var0 = float(np.sum(c0 * (x0 - mu0) ** 2)) / n0
        var1 = float(np.sum(c1 * (x1 - mu1) ** 2)) / n1
        if var0 <= 0.0 or var1 <= 0.0:
            continue

        sigma0 = math.sqrt(var0)
        sigma1 = math.sqrt(var1)

        j_val = (
            1.0
            + 2.0 * (p0 * math.log(sigma0) + p1 * math.log(sigma1))
            - 2.0 * (p0 * math.log(p0) + p1 * math.log(p1))
        )
        if math.isfinite(j_val):
            candidates.append((int(s), threshold, float(j_val)))

    if not candidates:
        return _no_valid_split()

    j_min = min(item[2] for item in candidates)
    cutoff = j_min + 1e-12
    for s_idx, thresh, j_val in candidates:
        if j_val <= cutoff:
            return {
                "status": "OK",
                "split_index": int(s_idx),
                "threshold": float(thresh),
                "criterion": float(j_val),
            }

    return _no_valid_split()


def _extract_histogram_counts(raw_hist: Any, num_bins: int) -> list[int | float]:
    if raw_hist is None:
        return [0] * num_bins
    if not isinstance(raw_hist, list):
        raise ValueError("malformed histogram reduction output: expected list")
    if len(raw_hist) == 0:
        return [0] * num_bins
    if len(raw_hist) != num_bins:
        raise ValueError(f"malformed histogram length: expected {num_bins}, got {len(raw_hist)}")

    counts: list[int | float] = []
    for row in raw_hist:
        if not isinstance(row, (list, tuple)) or len(row) != 2:
            raise ValueError("malformed histogram entry")
        val = float(row[1])
        if not math.isfinite(val) or val < 0.0:
            raise ValueError("invalid histogram bin count")
        rounded = round(val)
        if abs(val - rounded) <= 1e-9:
            counts.append(int(rounded))
        else:
            counts.append(float(val))
    return counts


def _window_rectangle(ee_mod: Any, task: dict[str, Any]) -> Any:
    a, b, c, d, e, f = [float(v) for v in task["window_transform"]]
    if b != 0.0 or d != 0.0:
        raise ValueError("window_transform must be axis-aligned")
    width = int(task["width"])
    height = int(task["height"])
    x0 = c
    x1 = c + a * width
    y0 = f
    y1 = f + e * height
    coords = [min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1)]
    return ee_mod.Geometry.Rectangle(
        coords,
        proj=ee_mod.Projection(task["crs"]),
        geodesic=False,
    )


def _reduce_date_histogram(
    ee_mod: Any,
    vv_image: Any,
    county_mask: Any,
    window_rect: Any,
    task: dict[str, Any],
) -> list[int | float]:
    hist_cfg = task["histogram"]
    h_min = float(hist_cfg["min"])
    h_max = float(hist_cfg["max"])
    h_bins = int(hist_cfg["bins"])

    reducer = ee_mod.Reducer.fixedHistogram(h_min, h_max, h_bins, False).unweighted()
    masked_vv = vv_image.updateMask(county_mask)
    reduction = masked_vv.reduceRegion(
        reducer=reducer,
        geometry=window_rect,
        crs=task["crs"],
        crsTransform=task["window_transform"],
        bestEffort=False,
        maxPixels=int(task["max_pixels"]),
        tileScale=int(task["tile_scale"]),
    ).getInfo()

    raw_hist = None if reduction is None else reduction.get("VV")
    return _extract_histogram_counts(raw_hist, h_bins)


def main() -> None:
    import runner_io_s24

    task = json.loads(Path("task.json").read_text(encoding="utf-8"))
    inputs = runner_io_s24.get_inputs()
    import ee

    county_mask = inputs["county_mask"]
    jrc_waterclass = inputs["jrc_waterclass"]
    jrc_valid_obs = inputs["jrc_valid_obs"]

    window_rect = _window_rectangle(ee, task)

    hist_cfg = task["histogram"]
    h_min = float(hist_cfg["min"])
    h_max = float(hist_cfg["max"])
    h_bins = int(hist_cfg["bins"])
    step = (h_max - h_min) / h_bins
    bin_edges = [h_min + i * step for i in range(h_bins + 1)]
    threshold_range = [float(task["threshold_range"][0]), float(task["threshold_range"][1])]

    pre_vv = ee.Image(task["pre_id"]).select("VV")
    post_vv = ee.Image(task["post_id"]).select("VV")

    pre_counts = _reduce_date_histogram(ee, pre_vv, county_mask, window_rect, task)
    post_counts = _reduce_date_histogram(ee, post_vv, county_mask, window_rect, task)

    pre_split = kittler_split(pre_counts, bin_edges, threshold_range)
    post_split = kittler_split(post_counts, bin_edges, threshold_range)

    county_valid = county_mask.mask().gt(0)
    pre_valid = pre_vv.mask().gt(0)
    post_valid = post_vv.mask().gt(0)

    wc_has_mask = jrc_waterclass.mask().gt(0)
    wc_val = jrc_waterclass.unmask(0)
    wc_in_123 = wc_has_mask.And(wc_val.gte(1)).And(wc_val.lte(3))

    obs_has_mask = jrc_valid_obs.mask().gt(0)
    obs_pos = obs_has_mask.And(jrc_valid_obs.unmask(0).gt(0))
    wc_masked_valid_obs = wc_has_mask.Not().And(obs_pos)

    jrc_known = wc_in_123.Or(wc_masked_valid_obs)
    permanent_water = wc_has_mask.And(wc_val.eq(3))

    pre_ok = pre_split["status"] == "OK"
    post_ok = post_split["status"] == "OK"

    if pre_ok:
        pre_thresh = float(pre_split["threshold"])
        pre_water_val = pre_vv.unmask(0).lt(pre_thresh)
        pre_water_img = pre_water_val.updateMask(county_valid.And(pre_valid)).rename("pre_water")
    else:
        pre_water_img = ee.Image(0).updateMask(ee.Image(0)).rename("pre_water")

    if post_ok:
        post_thresh = float(post_split["threshold"])
        post_water_val = post_vv.unmask(0).lt(post_thresh)
        post_water_img = post_water_val.updateMask(county_valid.And(post_valid)).rename("post_water")
    else:
        post_water_img = ee.Image(0).updateMask(ee.Image(0)).rename("post_water")

    if pre_ok and post_ok:
        flood_val = post_water_val.And(pre_water_val.Not()).And(permanent_water.Not())
        flood_mask = county_valid.And(pre_valid).And(post_valid).And(jrc_known)
        flood_img = flood_val.updateMask(flood_mask).rename("flood")
    else:
        flood_img = ee.Image(0).updateMask(ee.Image(0)).rename("flood")

    pre_receipt = runner_io_s24.save_raster(pre_water_img, "pre_water")
    post_receipt = runner_io_s24.save_raster(post_water_img, "post_water")
    flood_receipt = runner_io_s24.save_raster(flood_img, "flood")

    if pre_ok and pre_receipt.get("value_counts", {}).get("0", 0) <= 0:
        pre_ok = False
        pre_split = _no_valid_split()
    if post_ok and post_receipt.get("value_counts", {}).get("0", 0) <= 0:
        post_ok = False
        post_split = _no_valid_split()

    exports_ok = (
        pre_receipt.get("status") == "completed"
        and post_receipt.get("status") == "completed"
        and flood_receipt.get("status") == "completed"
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
        json.dumps(result, indent=2, allow_nan=False),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
