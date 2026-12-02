import json
import math
from pathlib import Path
import runner_io_s24 as rio


def kittler_split(counts, bin_edges, threshold_range):
    counts_list = [float(c) for c in counts]
    edges_list = [float(e) for e in bin_edges]
    b_len = len(counts_list)
    if b_len < 1 or len(edges_list) != b_len + 1:
        raise ValueError("Invalid counts or bin_edges length")
    for c in counts_list:
        if not math.isfinite(c) or c < 0:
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
    if total <= 0 or b_len < 2:
        return {
            "status": "NO_VALID_SPLIT",
            "split_index": None,
            "threshold": None,
            "criterion": None,
        }

    centres = [(edges_list[i] + edges_list[i + 1]) / 2.0 for i in range(b_len)]

    candidates = []
    for s in range(b_len - 1):
        edge = edges_list[s + 1]
        if not (lo <= edge <= hi):
            continue

        pos0 = sum(1 for i in range(0, s + 1) if counts_list[i] > 0)
        pos1 = sum(1 for i in range(s + 1, b_len) if counts_list[i] > 0)
        if pos0 < 2 or pos1 < 2:
            continue

        c0 = sum(counts_list[0 : s + 1])
        c1 = sum(counts_list[s + 1 : b_len])
        if c0 <= 0 or c1 <= 0:
            continue

        p0 = c0 / total
        p1 = c1 / total

        mu0 = sum(counts_list[i] * centres[i] for i in range(0, s + 1)) / c0
        mu1 = sum(counts_list[i] * centres[i] for i in range(s + 1, b_len)) / c1

        var0 = sum(counts_list[i] * ((centres[i] - mu0) ** 2) for i in range(0, s + 1)) / c0
        var1 = sum(counts_list[i] * ((centres[i] - mu1) ** 2) for i in range(s + 1, b_len)) / c1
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

    return {
        "status": "NO_VALID_SPLIT",
        "split_index": None,
        "threshold": None,
        "criterion": None,
    }


def _region(ee, cfg):
    tr = cfg["window_transform"]
    w, h = cfg["width"], cfg["height"]
    left = tr[2]
    top = tr[5]
    right = left + w * tr[0]
    bottom = top + h * tr[4]
    return ee.Geometry.Rectangle(
        [left, bottom, right, top],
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


def _extract_histogram(raw, h_min=-40.0, h_max=10.0, n_bins=256):
    if raw is None or raw == []:
        return [0] * n_bins
    if not isinstance(raw, list):
        raise ValueError("Malformed histogram: not a list")
    counts = [0] * n_bins
    seen = set()
    step = (h_max - h_min) / n_bins
    for entry in raw:
        if not isinstance(entry, (list, tuple)) or len(entry) != 2:
            raise ValueError("Malformed histogram entry")
        left, count = entry
        if left is None or count is None:
            raise ValueError("Malformed histogram entry values")
        left_f = float(left)
        count_f = float(count)
        if not math.isfinite(left_f) or not math.isfinite(count_f) or count_f < 0:
            raise ValueError("Invalid histogram entry numbers")
        idx = int(round((left_f - h_min) / step))
        expected_left = h_min + idx * step
        if idx < 0 or idx >= n_bins or abs(left_f - expected_left) > 1e-6:
            raise ValueError("Histogram bin edge mismatch")
        if idx in seen:
            raise ValueError("Duplicate histogram bin")
        seen.add(idx)
        counts[idx] = int(round(count_f))
    return counts


def _analyse_date(ee, image, cfg):
    h_cfg = cfg.get("histogram", {})
    h_min = float(h_cfg.get("min", -40))
    h_max = float(h_cfg.get("max", 10))
    n_bins = int(h_cfg.get("bins", 256))
    t_range = cfg.get("threshold_range", [-30, -5])

    reducer = ee.Reducer.fixedHistogram(h_min, h_max, n_bins, False).unweighted()
    info = image.reduceRegion(
        reducer=reducer, **_reduction_args(cfg, _region(ee, cfg))
    ).getInfo()
    raw = info.get("VV") if isinstance(info, dict) else None
    counts = _extract_histogram(raw, h_min, h_max, n_bins)
    edges = [h_min + i * (h_max - h_min) / n_bins for i in range(n_bins + 1)]

    split_res = kittler_split(counts, edges, t_range)
    if split_res["status"] == "OK" and split_res["threshold"] is not None:
        water = image.lt(float(split_res["threshold"]))
    else:
        water = image.multiply(0).updateMask(ee.Image(0))

    date_result = {
        "status": str(split_res["status"]),
        "split_index": int(split_res["split_index"]) if split_res["split_index"] is not None else None,
        "threshold": float(split_res["threshold"]) if split_res["threshold"] is not None else None,
        "criterion": float(split_res["criterion"]) if split_res["criterion"] is not None else None,
        "histogram_counts": [int(c) for c in counts],
    }
    return date_result, water


def main():
    cfg = json.loads(Path("task.json").read_text(encoding="utf-8"))
    inputs = rio.get_inputs()
    import ee

    county = inputs["county_mask"]
    images = {
        date: ee.Image(cfg[date + "_id"]).select("VV").toDouble().updateMask(county)
        for date in ("pre", "post")
    }
    dates, water = {}, {}
    for date in ("pre", "post"):
        dates[date], water[date] = _analyse_date(ee, images[date], cfg)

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
        flood = images["post"].multiply(0).updateMask(ee.Image(0))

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
    Path("result.json").write_text(json.dumps(result, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    main()
