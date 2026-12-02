import json
import math
from pathlib import Path
import ee
import runner_io_s24 as rio


def kittler_split(counts, bin_edges, threshold_range):
    counts_list = [float(c) for c in counts]
    edges_list = [float(e) for e in bin_edges]
    b = len(counts_list)
    if b < 1 or len(edges_list) != b + 1:
        raise ValueError("Invalid counts or bin_edges length")
    for c in counts_list:
        if not math.isfinite(c) or c < 0:
            raise ValueError("Counts must be finite and nonnegative")
    for i, e in enumerate(edges_list):
        if not math.isfinite(e):
            raise ValueError("Bin edges must be finite")
        if i > 0 and e <= edges_list[i - 1]:
            raise ValueError("Bin edges must be strictly increasing")
    lo, hi = float(threshold_range[0]), float(threshold_range[1])

    total_count = sum(counts_list)
    if total_count <= 0 or b < 2:
        return {
            "status": "NO_VALID_SPLIT",
            "split_index": None,
            "threshold": None,
            "criterion": None,
        }

    centers = [(edges_list[i] + edges_list[i + 1]) * 0.5 for i in range(b)]

    candidates = []
    for s in range(b - 1):
        boundary = edges_list[s + 1]
        if not (lo <= boundary <= hi):
            continue

        pos0 = sum(1 for i in range(0, s + 1) if counts_list[i] > 0)
        pos1 = sum(1 for i in range(s + 1, b) if counts_list[i] > 0)
        if pos0 < 2 or pos1 < 2:
            continue

        c0 = sum(counts_list[0 : s + 1])
        c1 = sum(counts_list[s + 1 : b])
        if c0 <= 0 or c1 <= 0:
            continue

        p0 = c0 / total_count
        p1 = c1 / total_count

        mu0 = sum(counts_list[i] * centers[i] for i in range(0, s + 1)) / c0
        mu1 = sum(counts_list[i] * centers[i] for i in range(s + 1, b)) / c1

        var0 = sum(counts_list[i] * ((centers[i] - mu0) ** 2) for i in range(0, s + 1)) / c0
        var1 = sum(counts_list[i] * ((centers[i] - mu1) ** 2) for i in range(s + 1, b)) / c1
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


def region(cfg):
    tr = cfg["window_transform"]
    w, h = cfg["width"], cfg["height"]
    left, top = tr[2], tr[5]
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
        "maxPixels": 100000000,
        "tileScale": 4,
        "bestEffort": False,
    }


def extract_counts(raw, hist_min=-40.0, hist_max=10.0, n_bins=256):
    counts = [0] * n_bins
    if raw is None:
        return counts
    if not isinstance(raw, list):
        raise ValueError("Malformed histogram output")
    step = (hist_max - hist_min) / n_bins
    for item in raw:
        if not isinstance(item, (list, tuple)) or len(item) != 2:
            raise ValueError("Malformed histogram entry")
        left, count = item
        idx = int(round((float(left) - hist_min) / step))
        if idx < 0 or idx >= n_bins:
            raise ValueError("Histogram bin index out of range")
        counts[idx] = int(round(float(count)))
    return counts


def analyse_date(image, cfg):
    hist_cfg = cfg.get("histogram", {"min": -40, "max": 10, "bins": 256})
    h_min = float(hist_cfg.get("min", -40))
    h_max = float(hist_cfg.get("max", 10))
    n_bins = int(hist_cfg.get("bins", 256))
    t_range = cfg.get("threshold_range", [-30, -5])

    reducer = ee.Reducer.fixedHistogram(h_min, h_max, n_bins, False).unweighted()
    info = image.reduceRegion(reducer=reducer, **reduction_args(cfg, region(cfg))).getInfo()
    raw = None if info is None else info.get("VV")
    counts = extract_counts(raw, h_min, h_max, n_bins)
    edges = [h_min + i * (h_max - h_min) / n_bins for i in range(n_bins + 1)]

    split_res = kittler_split(counts, edges, t_range)
    date_info = {
        "status": split_res["status"],
        "split_index": split_res["split_index"],
        "threshold": split_res["threshold"],
        "criterion": split_res["criterion"],
        "histogram_counts": counts,
    }
    if split_res["status"] == "OK" and split_res["threshold"] is not None:
        water = image.lt(split_res["threshold"])
    else:
        water = image.multiply(0).updateMask(ee.Image(0))
    return date_info, water


def main():
    cfg = json.loads(Path("task.json").read_text(encoding="utf-8"))
    inputs = rio.get_inputs()
    county = inputs["county_mask"]

    images = {
        date: ee.Image(cfg[date + "_id"]).select("VV").toDouble().updateMask(county)
        for date in ("pre", "post")
    }
    dates, water = {}, {}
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

    if dates["pre"]["status"] == "OK" and dates["post"]["status"] == "OK":
        flood = (
            water["post"]
            .And(water["pre"].Not())
            .And(permanent.Not())
            .updateMask(known)
        )
    else:
        flood = images["post"].multiply(0).updateMask(ee.Image(0))

    outputs = {
        "pre_water": rio.save_raster(water["pre"], "pre_water"),
        "post_water": rio.save_raster(water["post"], "post_water"),
        "flood": rio.save_raster(flood, "flood"),
    }

    both_ok = dates["pre"]["status"] == "OK" and dates["post"]["status"] == "OK"
    exports_ok = all(r.get("status") == "completed" for r in outputs.values())
    top_status = "OK" if (both_ok and exports_ok) else "NO_VALID_SPLIT"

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
