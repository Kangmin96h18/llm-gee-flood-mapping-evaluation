from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np


def kittler_split(
    counts: Any,
    bin_edges: Any,
    threshold_range: Any,
) -> dict[str, Any]:
    """Compute global Kittler-Illingworth minimum-error threshold on a histogram."""
    c_arr = np.asarray(counts, dtype=np.float64)
    e_arr = np.asarray(bin_edges, dtype=np.float64)
    t_arr = np.asarray(threshold_range, dtype=np.float64)

    if c_arr.ndim != 1 or e_arr.ndim != 1 or t_arr.ndim != 1:
        raise ValueError("counts, bin_edges, and threshold_range must be 1D")
    b_count = int(c_arr.size)
    if b_count < 1 or int(e_arr.size) != b_count + 1 or int(t_arr.size) != 2:
        raise ValueError("invalid lengths for counts, bin_edges, or threshold_range")
    if not (np.all(np.isfinite(c_arr)) and np.all(np.isfinite(e_arr)) and np.all(np.isfinite(t_arr))):
        raise ValueError("inputs must be finite")
    if np.any(c_arr < 0.0):
        raise ValueError("counts must be nonnegative")
    if np.any(np.diff(e_arr) <= 0.0):
        raise ValueError("bin_edges must be strictly increasing")
    lo = float(t_arr[0])
    hi = float(t_arr[1])
    if lo > hi:
        raise ValueError("threshold_range must have lo <= hi")

    no_split = {
        "status": "NO_VALID_SPLIT",
        "split_index": None,
        "threshold": None,
        "criterion": None,
    }

    total_count = float(np.sum(c_arr))
    if b_count < 2 or total_count <= 0.0:
        return no_split

    centers = 0.5 * (e_arr[:-1] + e_arr[1:])
    candidates: list[tuple[int, float]] = []

    for s in range(b_count - 1):
        boundary = float(e_arr[s + 1])
        if boundary < lo or boundary > hi:
            continue

        c0 = c_arr[: s + 1]
        c1 = c_arr[s + 1 :]

        if int(np.count_nonzero(c0 > 0.0)) < 2 or int(np.count_nonzero(c1 > 0.0)) < 2:
            continue

        w0 = float(np.sum(c0))
        w1 = float(np.sum(c1))
        if w0 <= 0.0 or w1 <= 0.0:
            continue

        w_tot = w0 + w1
        p0 = w0 / w_tot
        p1 = w1 / w_tot

        x0 = centers[: s + 1]
        x1 = centers[s + 1 :]

        mu0 = float(np.sum(c0 * x0)) / w0
        mu1 = float(np.sum(c1 * x1)) / w1

        var0 = float(np.sum(c0 * (x0 - mu0) ** 2)) / w0
        var1 = float(np.sum(c1 * (x1 - mu1) ** 2)) / w1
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
            candidates.append((s, float(j_val)))

    if not candidates:
        return no_split

    j_min = min(j for _, j in candidates)
    tol = 1e-12
    chosen_s, chosen_j = next((s, j) for s, j in candidates if j <= j_min + tol)

    return {
        "status": "OK",
        "split_index": int(chosen_s),
        "threshold": float(e_arr[chosen_s + 1]),
        "criterion": float(chosen_j),
    }


def _extract_histogram_counts(raw_hist: Any, n_bins: int) -> list[int]:
    if raw_hist is None:
        return [0] * n_bins
    if not isinstance(raw_hist, list):
        raise ValueError("malformed histogram reduction output: expected a list")
    if len(raw_hist) == 0:
        return [0] * n_bins
    if len(raw_hist) != n_bins:
        raise ValueError(f"malformed histogram length: expected {n_bins}, got {len(raw_hist)}")
    counts: list[int] = []
    for row in raw_hist:
        if not isinstance(row, (list, tuple)) or len(row) != 2:
            raise ValueError("malformed histogram bin entry")
        cnt = float(row[1])
        if not math.isfinite(cnt) or cnt < 0.0:
            raise ValueError("invalid histogram count value")
        counts.append(int(round(cnt)))
    return counts


def _make_window_rect(ee: Any, task: dict[str, Any]) -> Any:
    a, b, c, d, e, f = [float(v) for v in task["window_transform"]]
    if b != 0.0 or d != 0.0:
        raise ValueError("window_transform must be axis-aligned")
    width = int(task["width"])
    height = int(task["height"])
    x0 = c
    x1 = c + a * width
    y0 = f + e * height
    y1 = f
    coords = [min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1)]
    return ee.Geometry.Rectangle(coords, proj=ee.Projection(task["crs"]), geodesic=False)


def main() -> None:
    import runner_io_s24

    task = json.loads(Path("task.json").read_text(encoding="utf-8"))
    inputs = runner_io_s24.get_inputs()

    import ee

    county_mask = inputs["county_mask"]
    jrc_waterclass = inputs["jrc_waterclass"]
    jrc_valid_obs = inputs["jrc_valid_obs"]

    hist_cfg = task["histogram"]
    hist_min = float(hist_cfg["min"])
    hist_max = float(hist_cfg["max"])
    hist_bins = int(hist_cfg["bins"])
    threshold_range = [float(task["threshold_range"][0]), float(task["threshold_range"][1])]

    bin_edges = [
        hist_min + i * ((hist_max - hist_min) / hist_bins)
        for i in range(hist_bins + 1)
    ]

    window_rect = _make_window_rect(ee, task)
    reducer = ee.Reducer.fixedHistogram(hist_min, hist_max, hist_bins, False).unweighted()

    pre_vv = ee.Image(task["pre_id"]).select("VV")
    post_vv = ee.Image(task["post_id"]).select("VV")

    pre_masked_vv = pre_vv.updateMask(county_mask)
    post_masked_vv = post_vv.updateMask(county_mask)

    pre_red = pre_masked_vv.reduceRegion(
        reducer=reducer,
        geometry=window_rect,
        crs=task["crs"],
        crsTransform=task["window_transform"],
        maxPixels=int(task["max_pixels"]),
        tileScale=int(task["tile_scale"]),
        bestEffort=False,
    ).getInfo()

    post_red = post_masked_vv.reduceRegion(
        reducer=reducer,
        geometry=window_rect,
        crs=task["crs"],
        crsTransform=task["window_transform"],
        maxPixels=int(task["max_pixels"]),
        tileScale=int(task["tile_scale"]),
        bestEffort=False,
    ).getInfo()

    pre_counts = _extract_histogram_counts(pre_red.get("VV") if isinstance(pre_red, dict) else None, hist_bins)
    post_counts = _extract_histogram_counts(post_red.get("VV") if isinstance(post_red, dict) else None, hist_bins)

    pre_split = kittler_split(pre_counts, bin_edges, threshold_range)
    post_split = kittler_split(post_counts, bin_edges, threshold_range)

    county_valid = county_mask.mask().gt(0)
    pre_valid = county_valid.And(pre_vv.mask().gt(0))
    post_valid = county_valid.And(post_vv.mask().gt(0))

    wc_mask = jrc_waterclass.mask().gt(0)
    wc_val = jrc_waterclass.unmask(0)
    obs_mask = jrc_valid_obs.mask().gt(0)
    obs_val = jrc_valid_obs.unmask(0)

    jrc_known = (
        wc_mask.And(wc_val.gte(1)).And(wc_val.lte(3))
    ).Or(
        wc_mask.Not().And(obs_mask).And(obs_val.gt(0))
    )
    permanent = wc_mask.And(wc_val.eq(3))

    if pre_split["status"] == "OK":
        pre_water_raw = pre_vv.unmask(0).lt(float(pre_split["threshold"]))
        pre_water_img = pre_water_raw.updateMask(pre_valid).rename("pre_water")
    else:
        pre_water_img = ee.Image(0).updateMask(ee.Image(0)).rename("pre_water")

    if post_split["status"] == "OK":
        post_water_raw = post_vv.unmask(0).lt(float(post_split["threshold"]))
        post_water_img = post_water_raw.updateMask(post_valid).rename("post_water")
    else:
        post_water_img = ee.Image(0).updateMask(ee.Image(0)).rename("post_water")

    if pre_split["status"] == "OK" and post_split["status"] == "OK":
        flood_valid = pre_valid.And(post_valid).And(jrc_known)
        flood_raw = (
            post_vv.unmask(0).lt(float(post_split["threshold"]))
            .And(pre_vv.unmask(0).lt(float(pre_split["threshold"])).Not())
            .And(permanent.Not())
        )
        flood_img = flood_raw.updateMask(flood_valid).rename("flood")
    else:
        flood_img = ee.Image(0).updateMask(ee.Image(0)).rename("flood")

    pre_receipt = runner_io_s24.save_raster(pre_water_img, "pre_water")
    post_receipt = runner_io_s24.save_raster(post_water_img, "post_water")
    flood_receipt = runner_io_s24.save_raster(flood_img, "flood")

    if pre_split["status"] == "OK" and int(pre_receipt.get("value_counts", {}).get("0", 0)) <= 0:
        raise RuntimeError("pre_water is OK but contains no classified zeros")
    if post_split["status"] == "OK" and int(post_receipt.get("value_counts", {}).get("0", 0)) <= 0:
        raise RuntimeError("post_water is OK but contains no classified zeros")

    exports_ok = all(
        r.get("status") == "completed"
        for r in (pre_receipt, post_receipt, flood_receipt)
    )
    overall_status = (
        "OK"
        if (pre_split["status"] == "OK" and post_split["status"] == "OK" and exports_ok)
        else "NO_VALID_SPLIT"
    )

    result = {
        "task_id": task["task_id"],
        "status": overall_status,
        "pre": {
            "status": pre_split["status"],
            "split_index": None if pre_split["split_index"] is None else int(pre_split["split_index"]),
            "threshold": None if pre_split["threshold"] is None else float(pre_split["threshold"]),
            "criterion": None if pre_split["criterion"] is None else float(pre_split["criterion"]),
            "histogram_counts": [int(c) for c in pre_counts],
        },
        "post": {
            "status": post_split["status"],
            "split_index": None if post_split["split_index"] is None else int(post_split["split_index"]),
            "threshold": None if post_split["threshold"] is None else float(post_split["threshold"]),
            "criterion": None if post_split["criterion"] is None else float(post_split["criterion"]),
            "histogram_counts": [int(c) for c in post_counts],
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
