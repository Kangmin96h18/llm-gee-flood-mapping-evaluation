from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Sequence

import numpy as np


def kittler_split(
    counts: Sequence[float],
    bin_edges: Sequence[float],
    threshold_range: Sequence[float],
) -> dict[str, Any]:
    """Compute the global Kittler minimum-error threshold split for a histogram."""
    c_arr = np.asarray(counts, dtype=np.float64)
    edges_arr = np.asarray(bin_edges, dtype=np.float64)
    if c_arr.ndim != 1 or edges_arr.ndim != 1:
        raise ValueError("counts and bin_edges must be 1-D sequences")
    b_count = int(c_arr.size)
    if b_count < 1 or int(edges_arr.size) != b_count + 1:
        raise ValueError("invalid counts and bin_edges lengths")
    if not (np.all(np.isfinite(c_arr)) and np.all(c_arr >= 0.0)):
        raise ValueError("counts must be finite and nonnegative")
    if not (np.all(np.isfinite(edges_arr)) and np.all(np.diff(edges_arr) > 0.0)):
        raise ValueError("bin_edges must be strictly increasing finite values")
    if len(threshold_range) != 2:
        raise ValueError("threshold_range must have length 2")
    lo = float(threshold_range[0])
    hi = float(threshold_range[1])
    if not (math.isfinite(lo) and math.isfinite(hi)) or lo > hi:
        raise ValueError("invalid threshold_range")

    no_split = {
        "status": "NO_VALID_SPLIT",
        "split_index": None,
        "threshold": None,
        "criterion": None,
    }

    if b_count < 2:
        return no_split

    total_count = float(np.sum(c_arr))
    if total_count <= 0.0:
        return no_split

    centers = 0.5 * (edges_arr[:-1] + edges_arr[1:])
    candidates: list[tuple[int, float, float]] = []

    for s in range(b_count - 1):
        thresh = float(edges_arr[s + 1])
        if thresh < lo or thresh > hi:
            continue

        c0 = c_arr[: s + 1]
        c1 = c_arr[s + 1 :]

        # A class has non-positive variance iff fewer than two of its bins have a positive count
        if int(np.count_nonzero(c0 > 0.0)) < 2 or int(np.count_nonzero(c1 > 0.0)) < 2:
            continue

        w0 = float(np.sum(c0))
        w1 = float(np.sum(c1))
        if w0 <= 0.0 or w1 <= 0.0:
            continue

        p0 = w0 / total_count
        p1 = w1 / total_count

        x0 = centers[: s + 1]
        x1 = centers[s + 1 :]

        mu0 = float(np.sum(c0 * x0) / w0)
        mu1 = float(np.sum(c1 * x1) / w1)

        var0 = float(np.sum(c0 * ((x0 - mu0) ** 2)) / w0)
        var1 = float(np.sum(c1 * ((x1 - mu1) ** 2)) / w1)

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
            candidates.append((s, thresh, float(j_val)))

    if not candidates:
        return no_split

    j_min = min(item[2] for item in candidates)
    for s, thresh, j_val in candidates:
        if j_val <= j_min + 1e-12:
            return {
                "status": "OK",
                "split_index": int(s),
                "threshold": float(thresh),
                "criterion": float(j_val),
            }

    return no_split


def _extract_histogram_counts(raw_hist: Any, num_bins: int) -> list[int | float]:
    if raw_hist is None or raw_hist == []:
        return [0] * num_bins
    if not isinstance(raw_hist, list) or len(raw_hist) != num_bins:
        raise ValueError(f"Malformed histogram returned from Earth Engine: {raw_hist!r}")
    out: list[int | float] = []
    for row in raw_hist:
        if not isinstance(row, (list, tuple)) or len(row) != 2:
            raise ValueError(f"Malformed histogram bin entry: {row!r}")
        val = float(row[1])
        if not math.isfinite(val) or val < 0.0:
            raise ValueError(f"Invalid histogram count: {row[1]!r}")
        rounded = round(val)
        if abs(val - rounded) < 1e-9:
            out.append(int(rounded))
        else:
            out.append(float(val))
    return out


def main() -> None:
    import runner_io_s24
    import ee

    task = json.loads(Path("task.json").read_text(encoding="utf-8"))
    inputs = runner_io_s24.get_inputs()

    county_mask = inputs["county_mask"]
    jrc_waterclass = inputs["jrc_waterclass"]
    jrc_valid_obs = inputs["jrc_valid_obs"]

    crs = task["crs"]
    transform = task["window_transform"]
    width = int(task["width"])
    height = int(task["height"])

    x0 = float(transform[2])
    y0 = float(transform[5])
    x1 = x0 + width * float(transform[0])
    y1 = y0 + height * float(transform[4])
    xmin, xmax = min(x0, x1), max(x0, x1)
    ymin, ymax = min(y0, y1), max(y0, y1)

    window_rect = ee.Geometry.Rectangle(
        [xmin, ymin, xmax, ymax],
        proj=ee.Projection(crs),
        geodesic=False,
    )

    hist_cfg = task["histogram"]
    h_min = float(hist_cfg["min"])
    h_max = float(hist_cfg["max"])
    h_bins = int(hist_cfg["bins"])
    bin_edges = [h_min + i * ((h_max - h_min) / h_bins) for i in range(h_bins + 1)]
    threshold_range = [float(task["threshold_range"][0]), float(task["threshold_range"][1])]

    max_pixels = int(task["max_pixels"])
    tile_scale = int(task["tile_scale"])

    pre_vv = ee.Image(task["pre_id"]).select("VV")
    post_vv = ee.Image(task["post_id"]).select("VV")

    reducer = ee.Reducer.fixedHistogram(h_min, h_max, h_bins, False).unweighted()

    pre_red = pre_vv.updateMask(county_mask).reduceRegion(
        reducer=reducer,
        geometry=window_rect,
        crs=crs,
        crsTransform=transform,
        maxPixels=max_pixels,
        tileScale=tile_scale,
        bestEffort=False,
    ).getInfo()

    post_red = post_vv.updateMask(county_mask).reduceRegion(
        reducer=reducer,
        geometry=window_rect,
        crs=crs,
        crsTransform=transform,
        maxPixels=max_pixels,
        tileScale=tile_scale,
        bestEffort=False,
    ).getInfo()

    pre_counts = _extract_histogram_counts(
         None if pre_red is None else pre_red.get("VV"), h_bins
    )
    post_counts = _extract_histogram_counts(
        None if post_red is None else post_red.get("VV"), h_bins
    )

    pre_split = kittler_split(pre_counts, bin_edges, threshold_range)
    post_split = kittler_split(post_counts, bin_edges, threshold_range)

    masked_empty = ee.Image.constant(0).updateMask(ee.Image.constant(0)).toUint8()

    if pre_split["status"] == "OK":
        pre_water_img = (
            pre_vv.lt(float(pre_split["threshold"]))
            .updateMask(county_mask)
            .rename("pre_water")
        )
    else:
        pre_water_img = masked_empty.rename("pre_water")

    if post_split["status"] == "OK":
        post_water_img = (
            post_vv.lt(float(post_split["threshold"]))
            .updateMask(county_mask)
            .rename("post_water")
        )
    else:
        post_water_img = masked_empty.rename("post_water")

    # JRC known = waterClass in {1,2,3} OR (waterClass masked AND valid_obs > 0)
    wc_mask = jrc_waterclass.mask().gt(0)
    wc_raw = jrc_waterclass.unmask(-1)
    obs_pos = jrc_valid_obs.mask().gt(0).And(jrc_valid_obs.unmask(0).gt(0))

    wc_in_123 = wc_mask.And(wc_raw.gte(1)).And(wc_raw.lte(3))
    jrc_known = wc_in_123.Or(wc_mask.Not().And(obs_pos))
    permanent_water = wc_mask.And(wc_raw.eq(3))

    if pre_split["status"] == "OK" and post_split["status"] == "OK":
        flood_valid_mask = (
            county_mask.mask().gt(0)
            .And(pre_vv.mask().gt(0))
            .And(post_vv.mask().gt(0))
            .And(jrc_known)
        )
        flood_val = (
            post_water_img.unmask(0)
            .And(pre_water_img.unmask(0).Not())
            .And(permanent_water.Not())
        )
        flood_img = flood_val.updateMask(flood_valid_mask).rename("flood")
    else:
        flood_img = masked_empty.rename("flood")

    pre_receipt = runner_io_s24.save_raster(pre_water_img, "pre_water")
    post_receipt = runner_io_s24.save_raster(post_water_img, "post_water")
    flood_receipt = runner_io_s24.save_raster(flood_img, "flood")

    all_exports_ok = (
        pre_receipt.get("status") == "completed"
        and post_receipt.get("status") == "completed"
        and flood_receipt.get("status") == "completed"
    )
    both_dates_ok = pre_split["status"] == "OK" and post_split["status"] == "OK"
    top_status = "OK" if (both_dates_ok and all_exports_ok) else "NO_VALID_SPLIT"

    result = {
        "task_id": str(task["task_id"]),
        "status": top_status,
        "pre": {
            "status": str(pre_split["status"]),
            "split_index": None if pre_split["split_index"] is None else int(pre_split["split_index"]),
            "threshold": None if pre_split["threshold"] is None else float(pre_split["threshold"]),
            "criterion": None if pre_split["criterion"] is None else float(pre_split["criterion"]),
            "histogram_counts": pre_counts,
        },
        "post": {
            "status": str(post_split["status"]),
            "split_index": None if post_split["split_index"] is None else int(post_split["split_index"]),
            "threshold": None if post_split["threshold"] is None else float(post_split["threshold"]),
            "criterion": None if post_split["criterion"] is None else float(post_split["criterion"]),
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
