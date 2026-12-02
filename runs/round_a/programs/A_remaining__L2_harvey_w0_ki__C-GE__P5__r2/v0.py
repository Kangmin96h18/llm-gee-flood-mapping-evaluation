from __future__ import annotations

import json
import math
from pathlib import Path
import ee
import runner_io_s24 as rio


def kittler_split(counts, bin_edges, threshold_range):
    counts_list = [float(c) for c in counts]
    edges_list = [float(e) for e in bin_edges]
    b = len(counts_list)
    if b < 2 or len(edges_list) != b + 1:
        return {
            "status": "NO_VALID_SPLIT",
            "split_index": None,
            "threshold": None,
            "criterion": None,
        }
    for c in counts_list:
        if not math.isfinite(c) or c < 0.0:
            raise ValueError("counts must be finite and nonnegative")
    for i in range(b + 1):
        if not math.isfinite(edges_list[i]):
            raise ValueError("bin_edges must be finite")
        if i > 0 and edges_list[i] <= edges_list[i - 1]:
            raise ValueError("bin_edges must be strictly increasing")

    lo, hi = float(threshold_range[0]), float(threshold_range[1])
    total = math.fsum(counts_list)
    if total <= 0.0:
        return {
            "status": "NO_VALID_SPLIT",
            "split_index": None,
            "threshold": None,
            "criterion": None,
        }

    centres = [0.5 * (edges_list[i] + edges_list[i + 1]) for i in range(b)]

    candidates = []
    for s in range(b - 1):
        edge = edges_list[s + 1]
        if edge < lo or edge > hi:
            continue

        pos0 = sum(1 for i in range(0, s + 1) if counts_list[i] > 0.0)
        if pos0 < 2:
            continue
        pos1 = sum(1 for i in range(s + 1, b) if counts_list[i] > 0.0)
        if pos1 < 2:
            continue

        w0 = math.fsum(counts_list[0 : s + 1])
        w1 = math.fsum(counts_list[s + 1 : b])
        if w0 <= 0.0 or w1 <= 0.0:
            continue

        p0 = w0 / total
        p1 = w1 / total

        mu0 = math.fsum(counts_list[i] * centres[i] for i in range(0, s + 1)) / w0
        mu1 = math.fsum(counts_list[i] * centres[i] for i in range(s + 1, b)) / w1

        var0 = math.fsum(counts_list[i] * ((centres[i] - mu0) ** 2) for i in range(0, s + 1)) / w0
        var1 = math.fsum(counts_list[i] * ((centres[i] - mu1) ** 2) for i in range(s + 1, b)) / w1
        if var0 <= 0.0 or var1 <= 0.0:
            continue

        sigma0 = math.sqrt(var0)
        sigma1 = math.sqrt(var1)
        j_val = (
            1.0
            + 2.0 * (p0 * math.log(sigma0) + p1 * math.log(sigma1))
            - 2.0 * (p0 * math.log(p0) + p1 * math.log(p1))
        )
        if not math.isfinite(j_val):
            continue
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


def _parse_histogram(raw, hist_min=-40.0, hist_max=10.0, n_bins=256) -> list[int]:
    counts = [0] * n_bins
    if raw is None or raw == []:
        return counts
    if not isinstance(raw, list):
        raise ValueError("malformed histogram: expected list")
    step = (hist_max - hist_min) / n_bins
    seen = set()
    for item in raw:
        if not isinstance(item, (list, tuple)) or len(item) != 2:
            raise ValueError("malformed histogram entry")
        left, count = item
        if left is None or count is None:
            raise ValueError("malformed histogram value")
        left_f = float(left)
        count_f = float(count)
        if not math.isfinite(left_f) or not math.isfinite(count_f) or count_f < 0:
            raise ValueError("invalid histogram numbers")
        idx = int(round((left_f - hist_min) / step))
        if idx < 0 or idx >= n_bins:
            raise ValueError("histogram bin index out of range")
        if abs((hist_min + idx * step) - left_f) > 1e-6:
            raise ValueError("histogram bin edge mismatch")
        if idx in seen:
            raise ValueError("duplicate histogram bin")
        seen.add(idx)
        counts[idx] = int(round(count_f))
    return counts


def _analyse_date(image, cfg: dict):
    hist_cfg = cfg.get("histogram", {})
    hist_min = float(hist_cfg.get("min", -40))
    hist_max = float(hist_cfg.get("max", 10))
    n_bins = int(hist_cfg.get("bins", 256))
    reducer = ee.Reducer.fixedHistogram(hist_min, hist_max, n_bins, False).unweighted()
    raw = image.reduceRegion(
        reducer=reducer,
        **_reduction_args(cfg, _window_region(cfg)),
    ).getInfo().get("VV")

    counts = _parse_histogram(raw, hist_min, hist_max, n_bins)
    edges = [hist_min + i * (hist_max - hist_min) / n_bins for i in range(n_bins + 1)]
    split_res = kittler_split(counts, edges, cfg["threshold_range"])

    status = str(split_res["status"])
    threshold = split_res["threshold"]
    if status == "OK" and threshold is not None:
        water = image.lt(float(threshold)).updateMask(image.mask())
        date_info = {
            "status": "OK",
            "split_index": int(split_res["split_index"]),
            "threshold": float(threshold),
            "criterion": float(split_res["criterion"]),
            "histogram_counts": [int(c) for c in counts],
        }
    else:
        water = ee.Image(0).updateMask(ee.Image(0))
        date_info = {
            "status": "NO_VALID_SPLIT",
            "split_index": None,
            "threshold": None,
            "criterion": None,
            "histogram_counts": [int(c) for c in counts],
        }
    return date_info, water


def main():
    cfg = json.loads(Path("task.json").read_text(encoding="utf-8"))
    inputs = rio.get_inputs()
    county = inputs["county_mask"]

    images = {
        date: ee.Image(cfg[f"{date}_id"]).select("VV").toDouble().updateMask(county)
        for date in ("pre", "post")
    }

    dates = {}
    water = {}
    for date in ("pre", "post"):
        dates[date], water[date] = _analyse_date(images[date], cfg)

    if dates["pre"]["status"] == "OK" and dates["post"]["status"] == "OK":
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
        both_valid = images["pre"].mask().And(images["post"].mask()).And(county.mask()).And(known)
        flood = (
            water["post"]
            .And(water["pre"].Not())
            .And(permanent.Not())
            .updateMask(both_valid)
        )
    else:
        flood = ee.Image(0).updateMask(ee.Image(0))

    outputs = {
        "pre_water": rio.save_raster(water["pre"], "pre_water"),
        "post_water": rio.save_raster(water["post"], "post_water"),
        "flood": rio.save_raster(flood, "flood"),
    }

    all_exports_ok = all(
        isinstance(r, dict) and r.get("status") == "completed" for r in outputs.values()
    )
    top_status = (
        "OK"
        if (dates["pre"]["status"] == "OK" and dates["post"]["status"] == "OK" and all_exports_ok)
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
