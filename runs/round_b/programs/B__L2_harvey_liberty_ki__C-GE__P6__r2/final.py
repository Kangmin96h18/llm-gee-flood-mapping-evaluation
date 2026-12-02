from __future__ import annotations

import json
import math
from pathlib import Path
import ee
import runner_io_s24 as rio


def kittler_split(counts, bin_edges, threshold_range):
    if counts is None or bin_edges is None or threshold_range is None:
        raise ValueError("counts, bin_edges, and threshold_range must not be None")
    counts_list = [float(c) for c in counts]
    edges_list = [float(e) for e in bin_edges]
    if len( threshold_range ) != 2:
        raise ValueError("threshold_range must have 2 elements")
    lo, hi = float(threshold_range[0]), float(threshold_range[1])
    if not (math.isfinite(lo) and math.isfinite(hi)) or lo > hi:
        raise ValueError("invalid threshold_range")

    b = len(counts_list)
    if b < 1 or len(edges_list) != b + 1:
        raise ValueError("invalid counts or bin_edges length")
    for c in counts_list:
        if not math.isfinite(c) or c < 0.0:
            raise ValueError("counts must be finite and nonnegative")
    for i, e in enumerate(edges_list):
        if not math.isfinite(e):
            raise ValueError("bin_edges must be finite")
        if i > 0 and e <= edges_list[i - 1]:
            raise ValueError("bin_edges must be strictly increasing")

    total = sum(counts_list)
    if b < 2 or total <= 0.0:
        return {
            "status": "NO_VALID_SPLIT",
            "split_index": None,
            "threshold": None,
            "criterion": None,
        }

    centres = [0.5 * (edges_list[i] + edges_list[i + 1]) for i in range(b)]
    candidates = []

    for s in range(b - 1):
        boundary = edges_list[s + 1]
        if not (lo <= boundary <= hi):
            continue

        pos0 = sum(1 for i in range(0, s + 1) if counts_list[i] > 0.0)
        pos1 = sum(1 for i in range(s + 1, b) if counts_list[i] > 0.0)
        if pos0 < 2 or pos1 < 2:
            continue

        w0 = sum(counts_list[0 : s + 1])
        w1 = sum(counts_list[s + 1 : b])
        if w0 <= 0.0 or w1 <= 0.0:
            continue

        p0 = w0 / total
        p1 = w1 / total

        mu0 = sum(counts_list[i] * centres[i] for i in range(0, s + 1)) / w0
        mu1 = sum(counts_list[i] * centres[i] for i in range(s + 1, b)) / w1

        var0 = sum(counts_list[i] * (centres[i] - mu0) ** 2 for i in range(0, s + 1)) / w0
        var1 = sum(counts_list[i] * (centres[i] - mu1) ** 2 for i in range(s + 1, b)) / w1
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


def region(cfg):
    width = int(cfg["width"])
    height = int(cfg["height"])
    tr = cfg["window_transform"]
    left, top = float(tr[2]), float(tr[5])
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
        "maxPixels": 100000000,
        "tileScale": 4,
        "bestEffort": False,
    }


def extract_counts(raw, h_min=-40.0, h_max=10.0, n_bins=256):
    counts = [0] * n_bins
    if raw is None or raw == []:
        return counts
    if not isinstance(raw, (list, tuple)):
        raise ValueError("malformed histogram reduction result")
    step = (h_max - h_min) / n_bins
    seen = set()
    for item in raw:
        if not isinstance(item, (list, tuple)) or len(item) != 2:
            raise ValueError("malformed histogram bin entry")
        left, count = item
        if left is None or count is None:
            raise ValueError("null in histogram bin entry")
        left_f = float(left)
        count_f = float(count)
        if not (math.isfinite(left_f) and math.isfinite(count_f)) or count_f < 0:
            raise ValueError("invalid histogram bin values")
        idx = int(round((left_f - h_min) / step))
        if idx < 0 or idx >= n_bins:
            raise ValueError("histogram bin index out of range")
        if abs((h_min + idx * step) - left_f) > 1e-5:
            raise ValueError("histogram bin edge alignment mismatch")
        if idx in seen:
            raise ValueError("duplicate histogram bin index")
        seen.add(idx)
        counts[idx] = int(round(count_f))
    return counts


def analyse_date(image, cfg):
    reducer = ee.Reducer.fixedHistogram(-40, 10, 256, False).unweighted()
    info = image.reduceRegion(
        reducer=reducer,
        **reduction_args(cfg, region(cfg)),
    ).getInfo()
    raw = info.get("VV") if isinstance(info, dict) else None
    counts = extract_counts(raw, -40.0, 10.0, 256)
    edges = [-40.0 + i * (50.0 / 256.0) for i in range(257)]
    t_range = cfg.get("threshold_range", [-30, -5])
    split = kittler_split(counts, edges, t_range)

    if split["status"] == "OK" and split["threshold"] is not None:
        water = image.lt(float(split["threshold"]))
        date_res = {
            "status": "OK",
            "split_index": int(split["split_index"]),
            "threshold": float(split["threshold"]),
            "criterion": float(split["criterion"]),
            "histogram_counts": [int(c) for c in counts],
        }
    else:
        water = ee.Image(0).updateMask(ee.Image(0))
        date_res = {
            "status": "NO_VALID_SPLIT",
            "split_index": None,
            "threshold": None,
            "criterion": None,
            "histogram_counts": [int(c) for c in counts],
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

    dates = {}
    water = {}
    for date in ("pre", "post"):
        dates[date], water[date] = analyse_date(images[date], cfg)

    wc, obs = inputs["jrc_waterclass"], inputs["jrc_valid_obs"]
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
            .updateMask(images["pre"].mask())
            .updateMask(images["post"].mask())
            .updateMask(known)
            .updateMask(county)
        )
    else:
        flood = ee.Image(0).updateMask(ee.Image(0))

    outputs = {
        "pre_water": rio.save_raster(water["pre"], "pre_water"),
        "post_water": rio.save_raster(water["post"], "post_water"),
        "flood": rio.save_raster(flood, "flood"),
    }

    exports_ok = all(
        isinstance(outputs.get(k), dict) and outputs[k].get("status") == "completed"
        for k in ("pre_water", "post_water", "flood")
    )
    top_status = "OK" if (both_ok and exports_ok) else "NO_VALID_SPLIT"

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
