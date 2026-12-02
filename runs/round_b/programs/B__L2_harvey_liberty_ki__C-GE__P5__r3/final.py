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
        if not math.isfinite(c) or c < 0:
            raise ValueError("Counts must be finite and nonnegative")
    for i in range(b_count):
        if not math.isfinite(edges_list[i]) or not math.isfinite(edges_list[i + 1]):
            raise ValueError("Bin edges must be finite")
        if edges_list[i + 1] <= edges_list[i]:
            raise ValueError("Bin edges must be strictly increasing")

    lo, hi = float(threshold_range[0]), float(threshold_range[1])
    total = sum(counts_list)
    if total <= 0 or b_count < 2:
        return {
            "status": "NO_VALID_SPLIT",
            "split_index": None,
            "threshold": None,
            "criterion": None,
        }

    centers = [(edges_list[i] + edges_list[i + 1]) * 0.5 for i in range(b_count)]
    candidates = []

    for s in range(b_count - 1):
        edge = edges_list[s + 1]
        if not (lo <= edge <= hi):
            continue

        pos0 = sum(1 for i in range(0, s + 1) if counts_list[i] > 0)
        pos1 = sum(1 for i in range(s + 1, b_count) if counts_list[i] > 0)
        if pos0 < 2 or pos1 < 2:
            continue

        n0 = sum(counts_list[0 : s + 1])
        n1 = sum(counts_list[s + 1 : b_count])
        if n0 <= 0 or n1 <= 0:
            continue

        p0 = n0 / total
        p1 = n1 / total

        mu0 = sum(counts_list[i] * centers[i] for i in range(0, s + 1)) / n0
        mu1 = sum(counts_list[i] * centers[i] for i in range(s + 1, b_count)) / n1

        var0 = sum(counts_list[i] * ((centers[i] - mu0) ** 2) for i in range(0, s + 1)) / n0
        var1 = sum(counts_list[i] * ((centers[i] - mu1) ** 2) for i in range(s + 1, b_count)) / n1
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


def _window_region(cfg: dict):
    tr = cfg["window_transform"]
    width = cfg["width"]
    height = cfg["height"]
    left = tr[2]
    top = tr[5]
    right = left + width * tr[0]
    bottom = top + height * tr[4]
    return ee.Geometry.Rectangle(
        [left, bottom, right, top],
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


def _extract_histogram_counts(raw, h_min: float, h_max: float, bins: int) -> list[int]:
    counts = [0] * bins
    if raw is None:
        return counts
    if not isinstance(raw, list):
        raise ValueError("Malformed histogram result")
    step = (h_max - h_min) / bins
    for item in raw:
        if not isinstance(item, (list, tuple)) or len(item) != 2:
            raise ValueError("Malformed histogram bin entry")
        left, count = item
        idx = int(round((float(left) - h_min) / step))
        if idx < 0 or idx >= bins:
            raise ValueError("Histogram bin index out of range")
        if abs((h_min + idx * step) - float(left)) > 1e-6:
            raise ValueError("Histogram bin edge mismatch")
        counts[idx] = int(round(float(count)))
    return counts


def _analyse_date(image, cfg: dict):
    hist_cfg = cfg["histogram"]
    h_min = float(hist_cfg["min"])
    h_max = float(hist_cfg["max"])
    bins = int(hist_cfg["bins"])

    reducer = ee.Reducer.fixedHistogram(h_min, h_max, bins, False).unweighted()
    info = image.reduceRegion(
        reducer=reducer,
        **_reduction_args(cfg, _window_region(cfg)),
    ).getInfo()
    raw = None if info is None else info.get("VV")
    counts = _extract_histogram_counts(raw, h_min, h_max, bins)
    edges = [h_min + i * (h_max - h_min) / bins for i in range(bins + 1)]
    split_res = kittler_split(counts, edges, cfg["threshold_range"])

    if split_res["status"] == "OK":
        water = image.lt(split_res["threshold"])
    else:
        water = image.multiply(0).updateMask(ee.Image(0))

    date_out = {
        "status": split_res["status"],
        "split_index": split_res["split_index"],
        "threshold": split_res["threshold"],
        "criterion": split_res["criterion"],
        "histogram_counts": counts,
    }
    return date_out, water


def main():
    cfg = json.loads(Path("task.json").read_text(encoding="utf-8"))
    inputs = rio.get_inputs()
    county = inputs["county_mask"]

    images = {
        date: ee.Image(cfg[date + "_id"]).select("VV").updateMask(county)
        for date in ("pre", "post")
    }

    dates = {}
    water = {}
    for date in ("pre", "post"):
        dates[date], water[date] = _analyse_date(images[date], cfg)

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

    if dates["pre"]["status"] == "OK" and dates["post"]["status"] == "OK":
        flood = (
            water["post"]
            .And(water["pre"].Not())
            .And(permanent.Not())
            .updateMask(known)
        )
    else:
        flood = (
            water["post"]
            .And(water["pre"].Not())
            .And(permanent.Not())
            .updateMask(ee.Image(0))
        )

    outputs = {
        "pre_water": rio.save_raster(water["pre"], "pre_water"),
        "post_water": rio.save_raster(water["post"], "post_water"),
        "flood": rio.save_raster(flood, "flood"),
    }

    all_ok = (
        dates["pre"]["status"] == "OK"
        and dates["post"]["status"] == "OK"
        and all(r.get("status") == "completed" for r in outputs.values())
    )

    result = {
        "task_id": cfg["task_id"],
        "status": "OK" if all_ok else "NO_VALID_SPLIT",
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
