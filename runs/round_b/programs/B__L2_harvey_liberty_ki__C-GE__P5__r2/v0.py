from __future__ import annotations

import json
import math
from pathlib import Path
import ee
import runner_io_s24 as rio


def kittler_split(counts, bin_edges, threshold_range):
    no_split = {
        "status": "NO_VALID_SPLIT",
        "split_index": None,
        "threshold": None,
        "criterion": None,
    }
    if counts is None or bin_edges is None or threshold_range is None:
        return no_split

    counts_list = [float(c) for c in counts]
    edges_list = [float(e) for e in bin_edges]
    b_len = len(counts_list)
    if b_len < 1 or len(edges_list) != b_len + 1:
        raise ValueError("Invalid counts or bin_edges length")
    if len(threshold_range) != 2:
        raise ValueError("Invalid threshold_range")

    lo, hi = float(threshold_range[0]), float(threshold_range[1])
    if not (math.isfinite(lo) and math.isfinite(hi)) or lo > hi:
        raise ValueError("Invalid threshold_range bounds")

    for c in counts_list:
        if not math.isfinite(c) or c < 0.0:
            raise ValueError("Counts must be finite and nonnegative")
    for i, e in enumerate(edges_list):
        if not math.isfinite(e):
            raise ValueError("Bin edges must be finite")
        if i > 0 and e <= edges_list[i - 1]:
            raise ValueError("Bin edges must be strictly increasing")

    if b_len < 2:
        return no_split

    total = sum(counts_list)
    if total <= 0.0:
        return no_split

    centers = [(edges_list[i] + edges_list[i + 1]) * 0.5 for i in range(b_len)]

    candidates = []
    for s in range(b_len - 1):
        edge_val = edges_list[s + 1]
        if edge_val < lo or edge_val > hi:
            continue

        pos0 = sum(1 for i in range(0, s + 1) if counts_list[i] > 0.0)
        if pos0 < 2:
            continue
        pos1 = sum(1 for i in range(s + 1, b_len) if counts_list[i] > 0.0)
        if pos1 < 2:
            continue

        c0 = sum(counts_list[0 : s + 1])
        c1 = sum(counts_list[s + 1 : b_len])
        if c0 <= 0.0 or c1 <= 0.0:
            continue

        p0 = c0 / total
        p1 = c1 / total

        mu0 = sum(counts_list[i] * centers[i] for i in range(0, s + 1)) / c0
        mu1 = sum(counts_list[i] * centers[i] for i in range(s + 1, b_len)) / c1

        var0 = sum(counts_list[i] * (centers[i] - mu0) ** 2 for i in range(0, s + 1)) / c0
        var1 = sum(counts_list[i] * (centers[i] - mu1) ** 2 for i in range(s + 1, b_len)) / c1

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
            candidates.append((s, edge_val, j_val))

    if not candidates:
        return no_split

    j_min = min(c[2] for c in candidates)
    for s, edge_val, j_val in candidates:
        if j_val <= j_min + 1e-12:
            return {
                "status": "OK",
                "split_index": int(s),
                "threshold": float(edge_val),
                "criterion": float(j_val),
            }

    return no_split


def _region(cfg):
    width = int(cfg["width"])
    height = int(cfg["height"])
    tr = cfg["window_transform"]
    left = float(tr[2])
    top = float(tr[5])
    right = left + width * float(tr[0])
    bottom = top + height * float(tr[4])
    return ee.Geometry.Rectangle(
        [left, bottom, right, top],
        proj=ee.Projection(cfg["crs"]),
        geodesic=False,
    )


def _reduction_args(cfg, geometry):
    return {
        "geometry": geometry,
        "crs": cfg["crs"],
        "crsTransform": cfg["window_transform"],
        "maxPixels": int(cfg.get("max_pixels", 100000000)),
        "tileScale": int(cfg.get("tile_scale", 4)),
        "bestEffort": False,
    }


def _extract_histogram(raw, h_min, h_max, h_bins):
    counts = [0] * h_bins
    if raw is None:
        return counts
    if not isinstance(raw, list):
        raise ValueError("Malformed histogram: expected list")
    if len(raw) == 0:
        return counts
    if len(raw) > h_bins:
        raise ValueError("Malformed histogram: too many bins")
    step = (h_max - h_min) / h_bins
    seen = set()
    for item in raw:
        if not isinstance(item, (list, tuple)) or len(item) != 2:
            raise ValueError("Malformed histogram entry")
        left, count = item[0], item[1]
        if left is None or count is None:
            raise ValueError("Malformed histogram entry values")
        left_f = float(left)
        count_f = float(count)
        if not (math.isfinite(left_f) and math.isfinite(count_f)) or count_f < 0:
            raise ValueError("Invalid histogram entry values")
        idx = int(round((left_f - h_min) / step))
        expected_left = h_min + idx * step
        if idx < 0 or idx >= h_bins or abs(left_f - expected_left) > 1e-5:
            raise ValueError(f"Unexpected histogram bin edge: {left_f}")
        if idx in seen:
            raise ValueError(f"Duplicate histogram bin index: {idx}")
        seen.add(idx)
        counts[idx] = int(round(count_f))
    return counts


def _analyse_date(image, cfg, geom):
    hist_cfg = cfg.get("histogram", {"min": -40, "max": 10, "bins": 256})
    h_min = float(hist_cfg.get("min", -40))
    h_max = float(hist_cfg.get("max", 10))
    h_bins = int(hist_cfg.get("bins", 256))

    reducer = ee.Reducer.fixedHistogram(h_min, h_max, h_bins, False).unweighted()
    info = image.reduceRegion(reducer=reducer, **_reduction_args(cfg, geom)).getInfo()
    raw = info.get("VV") if isinstance(info, dict) else None

    counts = _extract_histogram(raw, h_min, h_max, h_bins)
    edges = [h_min + i * (h_max - h_min) / h_bins for i in range(h_bins + 1)]
    t_range = cfg.get("threshold_range", [-30, -5])

    split_res = kittler_split(counts, edges, t_range)
    status = split_res["status"]
    threshold = split_res["threshold"]

    if status == "OK" and threshold is not None:
        water = image.lt(float(threshold))
    else:
        water = ee.Image(0).updateMask(ee.Image(0)).rename("water")

    date_dict = {
        "status": status,
        "split_index": int(split_res["split_index"]) if split_res["split_index"] is not None else None,
        "threshold": float(threshold) if threshold is not None else None,
        "criterion": float(split_res["criterion"]) if split_res["criterion"] is not None else None,
        "histogram_counts": [int(c) for c in counts],
    }
    return date_dict, water


def main():
    cfg = json.loads(Path("task.json").read_text(encoding="utf-8"))
    inputs = rio.get_inputs()
    county = inputs["county_mask"]

    geom = _region(cfg)
    images = {
        date: ee.Image(cfg[date + "_id"]).select("VV").updateMask(county)
        for date in ("pre", "post")
    }

    dates = {}
    water = {}
    for date in ("pre", "post"):
        dates[date], water[date] = _analyse_date(images[date], cfg, geom)

    wc = inputs["jrc_waterclass"]
    obs = inputs["jrc_valid_obs"]

    known = (
        wc.eq(1)
        .Or(wc.eq(2))
        .Or(wc.eq(3))
        .unmask(0)
        .Or(wc.mask().Not().And(obs.gt(0)).unmask(0))
    )
    permanent = wc.eq(3).unmask(0)

    both_ok = dates["pre"]["status"] == "OK" and dates["post"]["status"] == "OK"
    if both_ok:
        flood = (
            water["post"]
            .And(water["pre"].Not())
            .And(permanent.Not())
            .updateMask(known)
        )
    else:
        flood = ee.Image(0).updateMask(ee.Image(0)).rename("flood")

    outputs = {
        "pre_water": rio.save_raster(water["pre"], "pre_water"),
        "post_water": rio.save_raster(water["post"], "post_water"),
        "flood": rio.save_raster(flood, "flood"),
    }

    all_completed = all(
        isinstance(outputs.get(k), dict) and outputs[k].get("status") == "completed"
        for k in ("pre_water", "post_water", "flood")
    )
    top_status = "OK" if (both_ok and all_completed) else "NO_VALID_SPLIT"

    result = {
        "task_id": cfg["task_id"],
        "status": top_status,
        "pre": dates["pre"],
        "post": dates["post"],
        "outputs": outputs,
    }
    Path("result.json").write_text(
        json.dumps(result, allow_nan=False, indent=2),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
