from __future__ import annotations

import json
import math
from pathlib import Path
import ee
import runner_io_s24 as rio


def kittler_split(counts, bin_edges, threshold_range):
    counts_list = [float(c) for c in counts]
    edges_list = [float(e) for e in bin_edges]
    b_count = len(counts_list)
    if b_count < 1 or len(edges_list) != b_count + 1:
        raise ValueError("Invalid counts or bin_edges lengths")
    for c in counts_list:
        if not math.isfinite(c) or c < 0:
            raise ValueError("Counts must be finite and nonnegative")
    for i, e in enumerate(edges_list):
        if not math.isfinite(e):
            raise ValueError("Bin edges must be finite")
        if i > 0 and e <= edges_list[i - 1]:
            raise ValueError("Bin edges must be strictly increasing")
    lo, hi = float(threshold_range[0]), float(threshold_range[1])

    total = sum(counts_list)
    if b_count < 2 or total <= 0:
        return {
            "status": "NO_VALID_SPLIT",
            "split_index": None,
            "threshold": None,
            "criterion": None,
        }

    centres = [(edges_list[i] + edges_list[i + 1]) * 0.5 for i in range(b_count)]
    candidates = []

    for s in range(b_count - 1):
        boundary = edges_list[s + 1]
        if boundary < lo or boundary > hi:
            continue

        pos0 = sum(1 for i in range(0, s + 1) if counts_list[i] > 0)
        pos1 = sum(1 for i in range(s + 1, b_count) if counts_list[i] > 0)
        if pos0 < 2 or pos1 < 2:
            continue

        c0 = sum(counts_list[0 : s + 1])
        c1 = sum(counts_list[s + 1 : b_count])
        if c0 <= 0 or c1 <= 0:
            continue

        p0 = c0 / total
        p1 = c1 / total

        mu0 = sum(counts_list[i] * centres[i] for i in range(0, s + 1)) / c0
        mu1 = sum(counts_list[i] * centres[i] for i in range(s + 1, b_count)) / c1

        var0 = sum(counts_list[i] * (centres[i] - mu0) ** 2 for i in range(0, s + 1)) / c0
        var1 = sum(counts_list[i] * (centres[i] - mu1) ** 2 for i in range(s + 1, b_count)) / c1
        if var0 <= 0 or var1 <= 0:
            continue

        sigma0 = math.sqrt(var0)
        sigma1 = math.sqrt(var1)

        j_val = (
            1.0
            + 2.0 * (p0 * math.log(sigma0) + p1 * math.log(sigma1))
            - 2.0 * (p0 * math.log(p0) + p1 * math.log(p1))
        )
        if math.isfinite(j_val):
            candidates.append((s, boundary, j_val))

    if not candidates:
        return {
            "status": "NO_VALID_SPLIT",
            "split_index": None,
            "threshold": None,
            "criterion": None,
        }

    j_min = min(c[2] for c in candidates)
    for s, boundary, j_val in candidates:
        if j_val <= j_min + 1e-12:
            return {
                "status": "OK",
                "split_index": int(s),
                "threshold": float(boundary),
                "criterion": float(j_val),
            }

    return {
        "status": "NO_VALID_SPLIT",
        "split_index": None,
        "threshold": None,
        "criterion": None,
    }


def _window_region(cfg: dict):
    tr = cfg["window_transform"]
    width = cfg["width"]
    height = cfg["height"]
    left = tr[2]
    top = tr[5]
    right = left + width * tr[0]
    bottom = top + height * tr[4]
    x_min, x_max = (left, right) if left <= right else (right, left)
    y_min, y_max = (bottom, top) if bottom <= top else (top, bottom)
    return ee.Geometry.Rectangle(
        [x_min, y_min, x_max, y_max],
        proj=ee.Projection(cfg["crs"]),
        geodesic=False,
    )


def _reduction_args(cfg: dict, geometry):
    return {
        "geometry": geometry,
        "crs": cfg["crs"],
        "crsTransform": cfg["window_transform"],
        "maxPixels": int(cfg.get("max_pixels", 100000000)),
        "tileScale": int(cfg.get("tile_scale", 4)),
        "bestEffort": False,
    }


def _extract_histogram(raw, h_min: float, h_max: float, bins: int) -> list[int]:
    if raw is None or raw == []:
        return [0] * bins
    if not isinstance(raw, list) or len(raw) != bins:
        raise ValueError("Malformed non-empty histogram returned from Earth Engine")
    counts = [0] * bins
    step = (h_max - h_min) / bins
    for i, entry in enumerate(raw):
        if not isinstance(entry, (list, tuple)) or len(entry) != 2:
            raise ValueError("Malformed histogram entry")
        left, count = entry
        expected_left = h_min + i * step
        if abs(float(left) - expected_left) > 1e-6:
            raise ValueError("Histogram bin edge mismatch")
        c_val = int(round(float(count)))
        if c_val < 0:
            raise ValueError("Negative histogram count")
        counts[i] = c_val
    return counts


def _analyse_date(image, cfg: dict):
    hist_cfg = cfg.get("histogram", {"min": -40, "max": 10, "bins": 256})
    h_min = float(hist_cfg.get("min", -40))
    h_max = float(hist_cfg.get("max", 10))
    bins = int(hist_cfg.get("bins", 256))
    t_range = cfg.get("threshold_range", [-30, -5])

    reducer = ee.Reducer.fixedHistogram(h_min, h_max, bins, False).unweighted()
    info = image.reduceRegion(
        reducer=reducer, **_reduction_args(cfg, _window_region(cfg))
    ).getInfo()
    raw = None if info is None else info.get("VV")
    counts = _extract_histogram(raw, h_min, h_max, bins)
    edges = [h_min + i * (h_max - h_min) / bins for i in range(bins + 1)]

    split_res = kittler_split(counts, edges, t_range)
    if split_res["status"] == "OK" and split_res["threshold"] is not None:
        water = image.lt(float(split_res["threshold"]))
    else:
        water = ee.Image(0).updateMask(ee.Image(0))

    date_dict = {
        "status": str(split_res["status"]),
        "split_index": None if split_res["split_index"] is None else int(split_res["split_index"]),
        "threshold": None if split_res["threshold"] is None else float(split_res["threshold"]),
        "criterion": None if split_res["criterion"] is None else float(split_res["criterion"]),
        "histogram_counts": [int(c) for c in counts],
    }
    return date_dict, water


def main():
    cfg = json.loads(Path("task.json").read_text(encoding="utf-8"))
    inputs = rio.get_inputs()
    county = inputs["county_mask"]

    images = {
        date: ee.Image(cfg[f"{date}_id"]).select("VV").updateMask(county)
        for date in ("pre", "post")
    }

    dates = {}
    water = {}
    for date in ("pre", "post"):
        dates[date], water[date] = _analyse_date(images[date], cfg)

    both_ok = dates["pre"]["status"] == "OK" and dates["post"]["status"] == "OK"
    if both_ok:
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
        flood = (
            water["post"]
            .And(water["pre"].Not())
            .And(permanent.Not())
            .updateMask(known)
        )
    else:
        flood = ee.Image(0).updateMask(ee.Image(0))

    outputs = {
        "pre_water": rio.save_raster(water["pre"], "pre_water"),
        "post_water": rio.save_raster(water["post"], "post_water"),
        "flood": rio.save_raster(flood, "flood"),
    }

    exports_ok = all(
        isinstance(r, dict) and r.get("status") == "completed"
        for r in outputs.values()
    )
    top_status = "OK" if (both_ok and exports_ok) else "NO_VALID_SPLIT"

    result = {
        "task_id": str(cfg["task_id"]),
        "status": top_status,
        "pre": dates["pre"],
        "post": dates["post"],
        "outputs": outputs,
    }
    Path("result.json").write_text(
        json.dumps(result, allow_nan=False, indent=2), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
