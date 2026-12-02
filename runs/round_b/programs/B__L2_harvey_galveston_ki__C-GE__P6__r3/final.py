from __future__ import annotations

import json
import math
from pathlib import Path


def kittler_split(counts, bin_edges, threshold_range) -> dict:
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
    if len(threshold_range) != 2:
        raise ValueError("threshold_range must have 2 elements")
    lo, hi = float(threshold_range[0]), float(threshold_range[1])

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

        pos0 = sum(1 for i in range(s + 1) if counts_list[i] > 0.0)
        pos1 = sum(1 for i in range(s + 1, b_count) if counts_list[i] > 0.0)
        if pos0 < 2 or pos1 < 2:
            continue

        c0 = sum(counts_list[: s + 1])
        c1 = sum(counts_list[s + 1 :])
        if c0 <= 0.0 or c1 <= 0.0:
            continue

        p0 = c0 / total
        p1 = c1 / total

        mu0 = sum(counts_list[i] * centers[i] for i in range(s + 1)) / c0
        mu1 = sum(counts_list[i] * centers[i] for i in range(s + 1, b_count)) / c1

        var0 = sum(counts_list[i] * (centers[i] - mu0) ** 2 for i in range(s + 1)) / c0
        var1 = sum(counts_list[i] * (centers[i] - mu1) ** 2 for i in range(s + 1, b_count)) / c1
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
            candidates.append((int(s), float(boundary), float(j_val)))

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

    s, boundary, j_val = candidates[0]
    return {
        "status": "OK",
        "split_index": int(s),
        "threshold": float(boundary),
        "criterion": float(j_val),
    }


def _region(cfg: dict):
    import ee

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


def _reduction_args(cfg: dict, geometry) -> dict:
    return {
        "geometry": geometry,
        "crs": cfg["crs"],
        "crsTransform": cfg["window_transform"],
        "maxPixels": int(cfg.get("max_pixels", 100000000)),
        "tileScale": int(cfg.get("tile_scale", 4)),
        "bestEffort": False,
    }


def _extract_histogram_counts(raw, hist_min: float, hist_max: float, bins: int) -> list[int]:
    if raw is None or raw == []:
        return [0] * bins
    if not isinstance(raw, list) or len(raw) != bins:
        raise ValueError("Malformed non-empty histogram returned by Earth Engine")
    counts = [0] * bins
    step = (hist_max - hist_min) / bins
    for i, entry in enumerate(raw):
        if not isinstance(entry, (list, tuple)) or len(entry) != 2:
            raise ValueError("Malformed histogram bin entry")
        left, count = entry
        idx = int(round((float(left) - hist_min) / step))
        if idx != i or not (0 <= idx < bins):
            raise ValueError("Unexpected histogram bin alignment")
        counts[idx] = int(round(float(count)))
    return counts


def _analyse_date(image, cfg: dict):
    import ee

    hist_cfg = cfg.get("histogram", {"min": -40, "max": 10, "bins": 256})
    hist_min = float(hist_cfg["min"])
    hist_max = float(hist_cfg["max"])
    bins = int(hist_cfg["bins"])
    threshold_range = cfg.get("threshold_range", [-30, -5])

    reducer = ee.Reducer.fixedHistogram(hist_min, hist_max, bins, False).unweighted()
    info = image.reduceRegion(reducer=reducer, **_reduction_args(cfg, _region(cfg))).getInfo()
    raw = None if info is None else info.get("VV")
    counts = _extract_histogram_counts(raw, hist_min, hist_max, bins)
    edges = [hist_min + i * (hist_max - hist_min) / bins for i in range(bins + 1)]

    split_res = kittler_split(counts, edges, threshold_range)
    if split_res["status"] == "OK" and split_res["threshold"] is not None:
        water = image.lt(split_res["threshold"])
    else:
        water = ee.Image(0).updateMask(ee.Image(0))

    date_record = {
        "status": split_res["status"],
        "split_index": int(split_res["split_index"]) if split_res["split_index"] is not None else None,
        "threshold": float(split_res["threshold"]) if split_res["threshold"] is not None else None,
        "criterion": float(split_res["criterion"]) if split_res["criterion"] is not None else None,
        "histogram_counts": [int(c) for c in counts],
    }
    return date_record, water


def main() -> None:
    import ee
    import runner_io_s24 as rio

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
        flood = ee.Image(0).updateMask(ee.Image(0))

    outputs = {
        "pre_water": rio.save_raster(water["pre"], "pre_water"),
        "post_water": rio.save_raster(water["post"], "post_water"),
        "flood": rio.save_raster(flood, "flood"),
    }

    all_exports_ok = all(r.get("status") == "completed" for r in outputs.values())
    both_dates_ok = dates["pre"]["status"] == "OK" and dates["post"]["status"] == "OK"
    top_status = "OK" if (both_dates_ok and all_exports_ok) else "NO_VALID_SPLIT"

    result = {
        "task_id": cfg["task_id"],
        "status": top_status,
        "pre": dates["pre"],
        "post": dates["post"],
        "outputs": outputs,
    }
    Path("result.json").write_text(json.dumps(result, allow_nan=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
