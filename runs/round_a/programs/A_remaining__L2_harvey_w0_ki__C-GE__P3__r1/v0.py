import json
import math
from pathlib import Path
import numpy as np
import ee
import runner_io_s24 as rio


def kittler_split(counts, bin_edges, threshold_range):
    counts_arr = [float(c) for c in counts]
    edges_arr = [float(e) for e in bin_edges]
    B = len(counts_arr)
    if B < 1 or len(edges_arr) != B + 1:
        raise ValueError("Invalid counts or bin_edges length")
    for c in counts_arr:
        if not math.isfinite(c) or c < 0:
            raise ValueError("Counts must be finite and nonnegative")
    for i in range(B + 1):
        if not math.isfinite(edges_arr[i]):
            raise ValueError("Bin edges must be finite")
        if i > 0 and edges_arr[i] <= edges_arr[i - 1]:
            raise ValueError("Bin edges must be strictly increasing")

    lo, hi = float(threshold_range[0]), float(threshold_range[1])
    total_count = sum(counts_arr)
    if total_count <= 0 or B < 2:
        return {
            "status": "NO_VALID_SPLIT",
            "split_index": None,
            "threshold": None,
            "criterion": None,
        }

    centers = [0.5 * (edges_arr[i] + edges_arr[i + 1]) for i in range(B)]

    candidates = []
    for s in range(B - 1):
        thresh = edges_arr[s + 1]
        if not (lo <= thresh <= hi):
            continue

        c0 = counts_arr[: s + 1]
        c1 = counts_arr[s + 1 :]

        pos0 = sum(1 for c in c0 if c > 0)
        pos1 = sum(1 for c in c1 if c > 0)
        if pos0 < 2 or pos1 < 2:
            continue

        w0 = sum(c0)
        w1 = sum(c1)
        if w0 <= 0 or w1 <= 0:
            continue

        P0 = w0 / total_count
        P1 = w1 / total_count

        mu0 = sum(c0[i] * centers[i] for i in range(s + 1)) / w0
        mu1 = sum(c1[i] * centers[s + 1 + i] for i in range(B - 1 - s)) / w1

        var0 = sum(c0[i] * (centers[i] - mu0) ** 2 for i in range(s + 1)) / w0
        var1 = sum(c1[i] * (centers[s + 1 + i] - mu1) ** 2 for i in range(B - 1 - s)) / w1

        if var0 <= 0 or var1 <= 0:
            continue

        sigma0 = math.sqrt(var0)
        sigma1 = math.sqrt(var1)

        J = (
            1.0
            + 2.0 * (P0 * math.log(sigma0) + P1 * math.log(sigma1))
            - 2.0 * (P0 * math.log(P0) + P1 * math.log(P1))
        )
        if math.isfinite(J):
            candidates.append((s, thresh, J))

    if not candidates:
        return {
            "status": "NO_VALID_SPLIT",
            "split_index": None,
            "threshold": None,
            "criterion": None,
        }

    j_min = min(c[2] for c in candidates)
    for s, thresh, J in candidates:
        if J <= j_min + 1e-12:
            return {
                "status": "OK",
                "split_index": int(s),
                "threshold": float(thresh),
                "criterion": float(J),
            }

    s, thresh, J = candidates[0]
    return {
        "status": "OK",
        "split_index": int(s),
        "threshold": float(thresh),
        "criterion": float(J),
    }


def region(cfg):
    tr = cfg["window_transform"]
    w = cfg["width"]
    h = cfg["height"]
    left = tr[2]
    top = tr[5]
    right = left + w * tr[0]
    bottom = top + h * tr[4]
    return ee.Geometry.Rectangle(
        [min(left, right), min(bottom, top), max(left, right), max(bottom, top)],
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


def extract_histogram_counts(raw, h_min=-40.0, h_max=10.0, n_bins=256):
    counts = [0] * n_bins
    if raw is None:
        return counts
    if not isinstance(raw, list):
        raise ValueError("Malformed histogram output: not a list")
    step = (h_max - h_min) / n_bins
    for entry in raw:
        if not isinstance(entry, (list, tuple)) or len(entry) != 2:
            raise ValueError("Malformed histogram entry")
        left, count = entry
        idx_float = ( float(left) - h_min ) / step
        idx = int(round(idx_float))
        if idx < 0 or idx >= n_bins or abs(idx_float - idx) > 1e-4:
            raise ValueError(f"Malformed histogram bin edge: {left}")
        if count < 0 or not math.isfinite(count):
            raise ValueError(f"Malformed histogram count: {count}")
        counts[idx] = int(round(count))
    return counts


def analyse_date(image, cfg):
    h_cfg = cfg.get("histogram", {"min": -40, "max": 10, "bins": 256})
    h_min = float(h_cfg["min"])
    h_max = float(h_cfg["max"])
    n_bins = int(h_cfg["bins"])
    t_range = cfg.get("threshold_range", [-30, -5])

    reducer = ee.Reducer.fixedHistogram(-40, 10, 256, False).unweighted()
    info = image.reduceRegion(
        reducer=reducer, **reduction_args(cfg, region(cfg))
    ).getInfo()
    raw = info.get("VV") if isinstance(info, dict) else None

    counts = extract_histogram_counts(raw, h_min, h_max, n_bins)
    edges = [h_min + i * (h_max - h_min) / n_bins for i in range(n_bins + 1)]

    split_res = kittler_split(counts, edges, t_range)

    if split_res["status"] == "OK" and split_res["threshold"] is not None:
        water = image.lt(split_res["threshold"])
    else:
        water = ee.Image(0).updateMask(ee.Image(0))

    date_result = {
        "status": split_res["status"],
        "split_index": int(split_res["split_index"]) if split_res["split_index"] is not None else None,
        "threshold": float(split_res["threshold"]) if split_res["threshold"] is not None else None,
        "criterion": float(split_res["criterion"]) if split_res["criterion"] is not None else None,
        "histogram_counts": [int(c) for c in counts],
    }
    return date_result, water


def main():
    cfg = json.loads(Path("task.json").read_text(encoding="utf-8"))
    inputs = rio.get_inputs()
    county = inputs["county_mask"]

    images = {
        date: ee.Image(cfg[date + "_id"]).select("VV").toDouble().updateMask(county)
        for date in ("pre", "post")
    }

    dates = {}
    water = {}
    for date in ("pre", "post"):
        dates[date], water[date] = analyse_date(images[date], cfg)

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
            .updateMask(county)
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

    Path("result.json").write_text(
        json.dumps(result, allow_nan=False, indent=2), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
