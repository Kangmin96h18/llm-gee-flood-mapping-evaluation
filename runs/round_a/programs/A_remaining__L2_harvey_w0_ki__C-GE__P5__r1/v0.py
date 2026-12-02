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
        raise ValueError("Invalid counts or bin_edges length")
    for c in counts_list:
        if not math.isfinite(c) or c < 0.0:
            raise ValueError("Counts must be finite and nonnegative")
    for i, e in enumerate(edges_list):
        if not math.isfinite(e):
            raise ValueError("Bin edges must be finite")
        if i > 0 and not (edges_list[i] > edges_list[i - 1]):
            raise ValueError("Bin edges must be strictly increasing")
    if threshold_range is None or len(threshold_range) != 2:
        raise ValueError("threshold_range must have length 2")
    lo, hi = float(threshold_range[0]), float(threshold_range[1])
    if not (math.isfinite(lo) and math.isfinite(hi)) or lo > hi:
        raise ValueError("Invalid threshold_range")

    total = sum(counts_list)
    if b_count < 2 or total <= 0.0:
        return {
            "status": "NO_VALID_SPLIT",
            "split_index": None,
            "threshold": None,
            "criterion": None,
        }

    centers = [0.5 * (edges_list[i] + edges_list[i + 1]) for i in range(b_count)]
    candidates = []

    for s in range(b_count - 1):
        boundary = edges_list[s + 1]
        if not (lo <= boundary <= hi):
            continue

        pos0 = sum(1 for i in range(0, s + 1) if counts_list[i] > 0.0)
        pos1 = sum(1 for i in range(s + 1, b_count) if counts_list[i] > 0.0)
        if pos0 < 2 or pos1 < 2:
            continue

        n0 = sum(counts_list[i] for i in range(0, s + 1))
        n1 = sum(counts_list[i] for i in range(s + 1, b_count))
        if n0 <= 0.0 or n1 <= 0.0:
            continue

        total_n = n0 + n1
        p0 = n0 / total_n
        p1 = n1 / total_n

        mu0 = sum(counts_list[i] * centers[i] for i in range(0, s + 1)) / n0
        mu1 = sum(counts_list[i] * centers[i] for i in range(s + 1, b_count)) / n1

        var0 = sum(counts_list[i] * (centers[i] - mu0) ** 2 for i in range(0, s + 1)) / n0
        var1 = sum(counts_list[i] * (centers[i] - mu1) ** 2 for i in range(s + 1, b_count)) / n1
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
            candidates.append((s, boundary, j_val))

    if not candidates:
        return {
            "status": "NO_VALID_SPLIT",
            "split_index": None,
            "threshold": None,
            "criterion": None,
        }

    j_min = min(c[2] for c in candidates)
    chosen = None
    for s, boundary, j_val in candidates:
        if j_val <= j_min + 1e-12:
            chosen = (s, boundary, j_val)
            break

    return {
        "status": "OK",
        "split_index": int(chosen[0]),
        "threshold": float(chosen[1]),
        "criterion": float(chosen[2]),
    }


def region(cfg):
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


def reduction_args(cfg, geometry):
    return {
        "geometry": geometry,
        "crs": cfg["crs"],
        "crsTransform": cfg["window_transform"],
        "maxPixels": int(cfg.get("max_pixels", 100000000)),
        "tileScale": int(cfg.get("tile_scale", 4)),
        "bestEffort": False,
    }


def extract_histogram_counts(raw, hist_min=-40.0, hist_max=10.0, bins=256):
    if raw is None or raw == []:
        return [0] * bins
    if not isinstance(raw, list) or len(raw) != bins:
        raise ValueError("Malformed non-empty histogram returned from Earth Engine")
    counts = [0] * bins
    seen = [False] * bins
    step = (hist_max - hist_min) / bins
    for entry in raw:
        if not isinstance(entry, (list, tuple)) or len(entry) != 2:
            raise ValueError("Malformed histogram entry")
        left, count = entry[0], entry[1]
        if left is None or count is None or not math.isfinite(float(left)) or not math.isfinite(float(count)):
            raise ValueError("Non-finite histogram entry")
        if float(count) < 0:
            raise ValueError("Negative histogram count")
        idx = int(round((float(left) - hist_min) / step))
        if idx < 0 or idx >= bins or seen[idx]:
            raise ValueError("Malformed histogram bin index")
        expected_left = hist_min + idx * step
        if abs(float(left) - expected_left) > 1e-6:
            raise ValueError("Histogram bin edge mismatch")
        seen[idx] = True
        counts[idx] = int(round(float(count)))
    return counts


def analyse(image, cfg):
    hist_cfg = cfg.get("histogram", {})
    hist_min = float(hist_cfg.get("min", -40))
    hist_max = float(hist_cfg.get("max", 10))
    bins = int(hist_cfg.get("bins", 256))
    reducer = ee.Reducer.fixedHistogram(hist_min, hist_max, bins, False).unweighted()
    info = image.reduceRegion(reducer=reducer, **reduction_args(cfg, region(cfg))).getInfo()
    raw = None if info is None else info.get("VV")
    counts = extract_histogram_counts(raw, hist_min=hist_min, hist_max=hist_max, bins=bins)
    edges = [hist_min + i * (hist_max - hist_min) / bins for i in range(bins + 1)]
    split_res = kittler_split(counts, edges, cfg["threshold_range"])
    if split_res["status"] == "OK" and split_res["threshold"] is not None:
        water = image.lt(float(split_res["threshold"]))
    else:
        water = image.multiply(0).updateMask(ee.Image(0))
    date_result = {
        "status": str(split_res["status"]),
        "split_index": None if split_res["split_index"] is None else int(split_res["split_index"]),
        "threshold": None if split_res["threshold"] is None else float(split_res["threshold"]),
        "criterion": None if split_res["criterion"] is None else float(split_res["criterion"]),
        "histogram_counts": [int(c) for c in counts],
    }
    return date_result, water


def main():
    cfg = json.loads(Path("task.json").read_text(encoding="utf-8"))
    inputs = rio.get_inputs()
    county = inputs["county_mask"]
    images = {
        date: ee.Image(cfg[date + "_id"]).select("VV").updateMask(county)
        for date in ("pre", "post")
    }
    dates, water = {}, {}
    for date in ("pre", "post"):
        dates[date], water[date] = analyse(images[date], cfg)

    wc, obs = inputs["jrc_waterclass"], inputs["jrc_valid_obs"]
    known = (
        wc.eq(1)
        .Or(wc.eq(2))
        .Or(wc.eq(3))
        .unmask(0)
        .Or(wc.mask().Not().And(obs.gt(0)).unmask(0))
    )
    permanent = wc.eq(3).unmask(0)
    if dates["pre"]["status"] == "OK" and dates["post"]["status"] == "OK":
        flood = (
            water["post"]
            .And(water["pre"].Not())
            .And(permanent.Not())
            .updateMask(known)
            .updateMask(county)
        )
    else:
        flood = images["post"].multiply(0).updateMask(ee.Image(0))

    outputs = {
        "pre_water": rio.save_raster(water["pre"], "pre_water"),
        "post_water": rio.save_raster(water["post"], "post_water"),
        "flood": rio.save_raster(flood, "flood"),
    }
    all_exports_ok = all(
        isinstance(outputs.get(k), dict) and outputs[k].get("status") == "completed"
        for k in ("pre_water", "post_water", "flood")
    )
    top_status = (
        "OK"
        if dates["pre"]["status"] == "OK" and dates["post"]["status"] == "OK" and all_exports_ok
        else "NO_VALID_SPLIT"
    )
    result = {
        "task_id": cfg["task_id"],
        "status": top_status,
        "pre": dates["pre"],
        "post": dates["post"],
        "outputs": outputs,
    }
    Path("result.json").write_text(json.dumps(result, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    main()
