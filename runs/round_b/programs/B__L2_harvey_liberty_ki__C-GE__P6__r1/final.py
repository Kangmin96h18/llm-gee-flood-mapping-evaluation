import json
import math
from pathlib import Path
import ee
import runner_io_s24 as rio


def kittler_split(counts, bin_edges, threshold_range):
    counts_list = [float(c) for c in counts]
    edges_list = [float(e) for e in bin_edges]
    b_len = len(counts_list)
    if b_len < 1 or len(edges_list) != b_len + 1:
        raise ValueError("Invalid counts or bin_edges length")
    for c in counts_list:
        if not math.isfinite(c) or c < 0.0:
            raise ValueError("Counts must be finite and nonnegative")
    for i, e in enumerate(edges_list):
        if not math.isfinite(e):
            raise ValueError("Bin edges must be finite")
        if i > 0 and not (edges_list[i - 1] < e):
            raise ValueError("Bin edges must be strictly increasing")
    if len(threshold_range) != 2:
        raise ValueError("threshold_range must have length 2")
    lo, hi = float(threshold_range[0]), float(threshold_range[1])
    if not (math.isfinite(lo) and math.isfinite(hi)) or lo > hi:
        raise ValueError("Invalid threshold_range")

    total = sum(counts_list)
    if total <= 0.0 or b_len < 2:
        return {
            "status": "NO_VALID_SPLIT",
            "split_index": None,
            "threshold": None,
            "criterion": None,
        }

    centres = [(edges_list[i] + edges_list[i + 1]) / 2.0 for i in range(b_len)]
    candidates = []

    for s in range(b_len - 1):
        thresh = edges_list[s + 1]
        if not (lo <= thresh <= hi):
            continue

        pos0 = sum(1 for i in range(0, s + 1) if counts_list[i] > 0.0)
        pos1 = sum(1 for i in range(s + 1, b_len) if counts_list[i] > 0.0)
        if pos0 < 2 or pos1 < 2:
            continue

        w0 = sum(counts_list[i] for i in range(0, s + 1))
        w1 = sum(counts_list[i] for i in range(s + 1, b_len))
        if w0 <= 0.0 or w1 <= 0.0:
            continue

        p0 = w0 / total
        p1 = w1 / total

        mu0 = sum(counts_list[i] * centres[i] for i in range(0, s + 1)) / w0
        mu1 = sum(counts_list[i] * centres[i] for i in range(s + 1, b_len)) / w1

        var0 = sum(counts_list[i] * (centres[i] - mu0) ** 2 for i in range(0, s + 1)) / w0
        var1 = sum(counts_list[i] * (centres[i] - mu1) ** 2 for i in range(s + 1, b_len)) / w1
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
            candidates.append((s, thresh, j_val))

    if not candidates:
        return {
            "status": "NO_VALID_SPLIT",
            "split_index": None,
            "threshold": None,
            "criterion": None,
        }

    j_min = min(item[2] for item in candidates)
    for s, thresh, j_val in candidates:
        if j_val <= j_min + 1e-12:
            return {
                "status": "OK",
                "split_index": int(s),
                "threshold": float(thresh),
                "criterion": float(j_val),
            }

    s, thresh, j_val = candidates[0]
    return {
        "status": "OK",
        "split_index": int(s),
        "threshold": float(thresh),
        "criterion": float(j_val),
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


def extract_histogram_counts(raw, hist_min=-40.0, hist_max=10.0, bins=256):
    if raw is None or raw == []:
        return [0] * bins
    if not isinstance(raw, list) or len(raw) != bins:
        raise ValueError("Malformed non-empty histogram")
    counts = [0] * bins
    step = (hist_max - hist_min) / bins
    for i, item in enumerate(raw):
        if not isinstance(item, (list, tuple)) or len(item) != 2:
            raise ValueError("Malformed histogram entry")
        left, count = item[0], item[1]
        if left is None or count is None:
            raise ValueError("Null entry in histogram")
        left_f = float(left)
        count_f = float(count)
        if not (math.isfinite(left_f) and math.isfinite(count_f)) or count_f < 0.0:
            raise ValueError("Invalid histogram values")
        idx = int(round((left_f - hist_min) / step))
        if idx != i or abs(left_f - (hist_min + i * step)) > 1e-6:
            raise ValueError("Histogram bin edge mismatch")
        counts[i] = int(round(count_f))
    return counts


def analyse_date(image, cfg):
    hist_cfg = cfg.get("histogram", {"min": -40, "max": 10, "bins": 256})
    hist_min = float(hist_cfg["min"])
    hist_max = float(hist_cfg["max"])
    bins = int(hist_cfg["bins"])
    reducer = ee.Reducer.fixedHistogram(-40, 10, 256, False).unweighted()
    info = image.reduceRegion(reducer=reducer, **reduction_args(cfg, region(cfg))).getInfo()
    raw = info.get("VV") if isinstance(info, dict) else None
    counts = extract_histogram_counts(raw, hist_min=hist_min, hist_max=hist_max, bins=bins)
    edges = [hist_min + i * (hist_max - hist_min) / bins for i in range(bins + 1)]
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
            .updateMask(water["post"].mask())
            .updateMask(water["pre"].mask())
            .updateMask(known)
        )
    else:
        flood = ee.Image(0).updateMask(ee.Image(0))

    outputs = {
        "pre_water": rio.save_raster(water["pre"], "pre_water"),
        "post_water": rio.save_raster(water["post"], "post_water"),
        "flood": rio.save_raster(flood, "flood"),
    }

    both_ok = dates["pre"]["status"] == "OK" and dates["post"]["status"] == "OK"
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
    Path("result.json").write_text(json.dumps(result, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    main()
