import json
import math
from pathlib import Path
import numpy as np


def kittler_split(counts, bin_edges, threshold_range):
    counts_arr = [float(c) for c in counts]
    edges_arr = [float(e) for e in bin_edges]
    B = len(counts_arr)
    if B < 1 or len(edges_arr) != B + 1:
        raise ValueError("Invalid counts or bin_edges length")
    for c in counts_arr:
        if not math.isfinite(c) or c < 0:
            raise ValueError("Counts must be finite and nonnegative")
    for i, e in enumerate(edges_arr):
        if not math.isfinite(e):
            raise ValueError("Bin edges must be finite")
        if i > 0 and e <= edges_arr[i - 1]:
            raise ValueError("Bin edges must be strictly increasing")
    if len(threshold_range) != 2:
        raise ValueError("threshold_range must have 2 elements")
    lo, hi = float(threshold_range[0]), float(threshold_range[1])

    total = math.fsum(counts_arr)
    if B < 2 or total <= 0:
        return {
            "status": "NO_VALID_SPLIT",
            "split_index": None,
            "threshold": None,
            "criterion": None,
        }

    centers = [(edges_arr[i] + edges_arr[i + 1]) * 0.5 for i in range(B)]
    candidates = []

    for s in range(B - 1):
        edge = edges_arr[s + 1]
        if not (lo <= edge <= hi):
            continue

        pos0 = sum(1 for i in range(0, s + 1) if counts_arr[i] > 0)
        pos1 = sum(1 for i in range(s + 1, B) if counts_arr[i] > 0)
        if pos0 < 2 or pos1 < 2:
            continue

        w0 = math.fsum(counts_arr[0 : s + 1])
        w1 = math.fsum(counts_arr[s + 1 : B])
        if w0 <= 0 or w1 <= 0:
            continue

        P0 = w0 / total
        P1 = w1 / total

        mu0 = math.fsum(counts_arr[i] * centers[i] for i in range(0, s + 1)) / w0
        mu1 = math.fsum(counts_arr[i] * centers[i] for i in range(s + 1, B)) / w1

        var0 = math.fsum(counts_arr[i] * ((centers[i] - mu0) ** 2) for i in range(0, s + 1)) / w0
        var1 = math.fsum(counts_arr[i] * ((centers[i] - mu1) ** 2) for i in range(s + 1, B)) / w1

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
            candidates.append((s, edge, J))

    if not candidates:
        return {
            "status": "NO_VALID_SPLIT",
            "split_index": None,
            "threshold": None,
            "criterion": None,
        }

    j_min = min(c[2] for c in candidates)
    for s, edge, J in candidates:
        if J <= j_min + 1e-12:
            return {
                "status": "OK",
                "split_index": int(s),
                "threshold": float(edge),
                "criterion": float(J),
            }

    s, edge, J = candidates[0]
    return {
        "status": "OK",
        "split_index": int(s),
        "threshold": float(edge),
        "criterion": float(J),
    }


def region(cfg, row=0, col=0, width=None, height=None):
    import ee

    w = cfg["width"] if width is None else width
    h = cfg["height"] if height is None else height
    tr = cfg["window_transform"]
    left = tr[2] + col * tr[0]
    top = tr[5] + row * tr[4]
    right = left + w * tr[0]
    bottom = top + h * tr[4]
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
        "maxPixels": cfg["max_pixels"],
        "tileScale": cfg["tile_scale"],
        "bestEffort": False,
    }


def extract_histogram(image, cfg):
    import ee

    hist_cfg = cfg["histogram"]
    h_min = hist_cfg["min"]
    h_max = hist_cfg["max"]
    bins = hist_cfg["bins"]

    reducer = ee.Reducer.fixedHistogram(h_min, h_max, bins, False).unweighted()
    info = image.reduceRegion(reducer=reducer, **reduction_args(cfg, region(cfg))).getInfo()
    raw = None if info is None else info.get("VV")

    counts = [0] * bins
    if raw is not None:
        if not isinstance(raw, list):
            raise ValueError("Malformed histogram reduction output")
        span = h_max - h_min
        for entry in raw:
            if not isinstance(entry, (list, tuple)) or len(entry) != 2:
                raise ValueError("Malformed histogram bin entry")
            left, count = entry
            idx = int(round(( float(left) - h_min ) * bins / span))
            if idx < 0 or idx >= bins:
                raise ValueError(f"Histogram bin index out of range: {idx}")
            counts[idx] = int(round(float(count)))

    edges = [h_min + i * (h_max - h_min) / bins for i in range(bins + 1)]
    return counts, edges


def analyse(image, cfg):
    import ee

    counts, edges = extract_histogram(image, cfg)
    split_res = kittler_split(counts, edges, cfg["threshold_range"])

    if split_res["status"] == "OK":
        water = image.lt(split_res["threshold"])
    else:
        water = image.multiply(0).updateMask(ee.Image(0))

    date_result = {
        "status": split_res["status"],
        "split_index": int(split_res["split_index"]) if split_res["split_index"] is not None else None,
        "threshold": float(split_res["threshold"]) if split_res["threshold"] is not None else None,
        "criterion": float(split_res["criterion"]) if split_res["criterion"] is not None else None,
        "histogram_counts": [int(c) for c in counts],
    }
    return date_result, water


def main():
    import ee
    import runner_io_s24 as rio

    cfg = json.loads(Path("task.json").read_text(encoding="utf-8"))
    inputs = rio.get_inputs()
    county = inputs["county_mask"]

    images = {
        date: ee.Image(cfg[date + "_id"]).select("VV").toDouble().updateMask(county)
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

    overall_ok = (
        dates["pre"]["status"] == "OK"
        and dates["post"]["status"] == "OK"
        and all(r.get("status") == "completed" for r in outputs.values())
    )

    result = {
        "task_id": cfg["task_id"],
        "status": "OK" if overall_ok else "NO_VALID_SPLIT",
        "pre": dates["pre"],
        "post": dates["post"],
        "outputs": outputs,
    }

    Path("result.json").write_text(json.dumps(result, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    main()
