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
        if i > 0 and e <= edges_list[i - 1]:
            raise ValueError("Bin edges must be strictly increasing")

    lo, hi = float(threshold_range[0]), float(threshold_range[1])
    total = sum(counts_list)
    if total <= 0.0 or b_count < 2:
        return {
            "status": "NO_VALID_SPLIT",
            "split_index": None,
            "threshold": None,
            "criterion": None,
        }

    centers = [0.5 * (edges_list[i] + edges_list[i + 1]) for i in range(b_count)]
    candidates = []

    for s in range(b_count - 1):
        edge = edges_list[s + 1]
        if not (lo <= edge <= hi):
            continue

        c0 = counts_list[: s + 1]
        c1 = counts_list[s + 1 :]
        pos0 = sum(1 for c in c0 if c > 0.0)
        pos1 = sum(1 for c in c1 if c > 0.0)
        if pos0 < 2 or pos1 < 2:
            continue

        w0 = sum(c0)
        w1 = sum(c1)
        if w0 <= 0.0 or w1 <= 0.0:
            continue

        p0 = w0 / total
        p1 = w1 / total

        mu0 = sum(c0[i] * centers[i] for i in range(s + 1)) / w0
        mu1 = sum(c1[i] * centers[s + 1 + i] for i in range(b_count - 1 - s)) / w1

        var0 = sum(c0[i] * (centers[i] - mu0) ** 2 for i in range(s + 1)) / w0
        var1 = sum(c1[i] * (centers[s + 1 + i] - mu1) ** 2 for i in range(b_count - 1 - s)) / w1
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
            candidates.append((s, edge, j_val))

    if not candidates:
        return {
            "status": "NO_VALID_SPLIT",
            "split_index": None,
            "threshold": None,
            "criterion": None,
        }

    j_min = min(c[2] for c in candidates)
    for s, edge, j_val in candidates:
        if j_val <= j_min + 1e-12:
            return {
                "status": "OK",
                "split_index": int(s),
                "threshold": float(edge),
                "criterion": float(j_val),
            }

    s, edge, j_val = candidates[0]
    return {
        "status": "OK",
        "split_index": int(s),
        "threshold": float(edge),
        "criterion": float(j_val),
    }


def _region(cfg):
    tr = cfg["window_transform"]
    width = int(cfg["width"])
    height = int(cfg["height"])
    left = tr[2]
    top = tr[5]
    right = left + width * tr[0]
    bottom = top + height * tr[4]
    return ee.Geometry.Rectangle(
        [min(left, right), min(bottom, top), max(left, right), max(bottom, top)],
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


def _extract_histogram_counts(raw, hist_min=-40.0, hist_max=10.0, n_bins=256):
    counts = [0] * n_bins
    if raw is None or raw == []:
        return counts
    if not isinstance(raw, list):
        raise ValueError("Malformed histogram: expected list")
    step = (hist_max - hist_min) / n_bins
    seen = set()
    for item in raw:
        if not isinstance(item, (list, tuple)) or len(item) != 2:
            raise ValueError("Malformed histogram row")
        left, count = item
        if left is None or count is None:
            raise ValueError("Malformed histogram values")
        left_f = float(left)
        count_f = float(count)
        if not math.isfinite(left_f) or not math.isfinite(count_f) or count_f < 0:
            raise ValueError("Invalid histogram values")
        idx = int(round((left_f - hist_min) / step))
        if idx < 0 or idx >= n_bins:
            raise ValueError("Histogram bin index out of range")
        expected_left = hist_min + idx * step
        if abs(left_f - expected_left) > 1e-6:
            raise ValueError("Histogram bin edge mismatch")
        if idx in seen:
            raise ValueError("Duplicate histogram bin")
        seen.add(idx)
        counts[idx] = int(round(count_f))
    return counts


def _analyse(image, cfg):
    hist_cfg = cfg.get("histogram", {})
    hist_min = float(hist_cfg.get("min", -40))
    hist_max = float(hist_cfg.get("max", 10))
    n_bins = int(hist_cfg.get("bins", 256))
    reducer = ee.Reducer.fixedHistogram(hist_min, hist_max, n_bins, False).unweighted()
    info = image.reduceRegion(
        reducer=reducer, **_reduction_args(cfg, _region(cfg))
    ).getInfo()
    raw = info.get("VV") if isinstance(info, dict) else None
    counts = _extract_histogram_counts(raw, hist_min, hist_max, n_bins)
    edges = [hist_min + i * (hist_max - hist_min) / n_bins for i in range(n_bins + 1)]
    split_res = kittler_split(counts, edges, cfg.get("threshold_range", [-30, -5]))
    if split_res["status"] == "OK":
        water = image.lt(split_res["threshold"])
    else:
        water = ee.Image(0).updateMask(ee.Image(0))
    date_res = {
        "status": split_res["status"],
        "split_index": split_res["split_index"],
        "threshold": split_res["threshold"],
        "criterion": split_res["criterion"],
        "histogram_counts": counts,
    }
    return date_res, water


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
        dates[date], water[date] = _analyse(images[date], cfg)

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
        )
    else:
        flood = ee.Image(0).updateMask(ee.Image(0))

    outputs = {
        "pre_water": rio.save_raster(water["pre"], "pre_water"),
        "post_water": rio.save_raster(water["post"], "post_water"),
        "flood": rio.save_raster(flood, "flood"),
    }

    all_exports_ok = all(
        isinstance(r, dict) and r.get("status") == "completed"
        for r in outputs.values()
    )
    both_dates_ok = (
        dates["pre"]["status"] == "OK" and dates["post"]["status"] == "OK"
    )
    top_status = "OK" if (both_dates_ok and all_exports_ok) else "NO_VALID_SPLIT"

    result = {
        "task_id": cfg["task_id"],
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
