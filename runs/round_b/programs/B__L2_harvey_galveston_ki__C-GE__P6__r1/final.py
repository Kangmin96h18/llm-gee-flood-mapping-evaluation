import json
import math
from pathlib import Path
import runner_io_s24 as rio


def _no_valid_split() -> dict:
    return {
        "status": "NO_VALID_SPLIT",
        "split_index": None,
        "threshold": None,
        "criterion": None,
    }


def kittler_split(counts, bin_edges, threshold_range) -> dict:
    if counts is None or bin_edges is None or threshold_range is None:
        raise ValueError("counts, bin_edges, and threshold_range must not be None")
    counts_list = [float(c) for c in counts]
    edges_list = [float(e) for e in bin_edges]
    if len(threshold_range) != 2:
        raise ValueError("threshold_range must have length 2")
    lo = float(threshold_range[0])
    hi = float(threshold_range[1])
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

    total = math.fsum(counts_list)
    if total <= 0.0 or b < 2:
        return _no_valid_split()

    centres = [(edges_list[i] + edges_list[i + 1]) * 0.5 for i in range(b)]

    best_s = None
    best_j = None
    candidates = []

    for s in range(b - 1):
        edge = edges_list[s + 1]
        if edge < lo or edge > hi:
            continue

        pos0 = sum(1 for i in range(0, s + 1) if counts_list[i] > 0.0)
        pos1 = sum(1 for i in range(s + 1, b) if counts_list[i] > 0.0)
        if pos0 < 2 or pos1 < 2:
            continue

        w0 = math.fsum(counts_list[0 : s + 1])
        w1 = math.fsum(counts_list[s + 1 : b])
        if w0 <= 0.0 or w1 <= 0.0:
            continue

        p0 = w0 / total
        p1 = w1 / total

        mu0 = math.fsum(counts_list[i] * centres[i] for i in range(0, s + 1)) / w0
        mu1 = math.fsum(counts_list[i] * centres[i] for i in range(s + 1, b)) / w1

        var0 = math.fsum(counts_list[i] * (centres[i] - mu0) ** 2 for i in range(0, s + 1)) / w0
        var1 = math.fsum(counts_list[i] * (centres[i] - mu1) ** 2 for i in range(s + 1, b)) / w1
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

        candidates.append((s, j_val))
        if best_j is None or j_val < best_j:
            best_j = j_val
            best_s = s

    if best_j is None or best_s is None:
        return _no_valid_split()

    chosen_s = None
    chosen_j = None
    for s, j_val in candidates:
        if j_val <= best_j + 1e-12:
            chosen_s = int(s)
            chosen_j = float(j_val)
            break

    if chosen_s is None or chosen_j is None:
        return _no_valid_split()

    return {
        "status": "OK",
        "split_index": int(chosen_s),
        "threshold": float(edges_list[chosen_s + 1]),
        "criterion": float(chosen_j),
    }


def _window_region(ee, cfg: dict):
    tr = cfg["window_transform"]
    w = int(cfg["width"])
    h = int(cfg["height"])
    left = float(tr[2])
    top = float(tr[5])
    right = left + w * float(tr[0])
    bottom = top + h * float(tr[4])
    x_min, x_max = (left, right) if left <= right else (right, left)
    y_min, y_max = (bottom, top) if bottom <= top else (top, bottom)
    return ee.Geometry.Rectangle(
        [x_min, y_min, x_max, y_max],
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


def _extract_histogram_counts(raw, hist_min: float, hist_max: float, n_bins: int) -> list[int]:
    counts = [0] * n_bins
    if raw is None:
        return counts
    if not isinstance(raw, list):
        raise ValueError("malformed histogram reduction output: expected list")
    if len(raw) > n_bins:
        raise ValueError("malformed histogram reduction output: too many bins")
    step = (hist_max - hist_min) / n_bins
    seen = set()
    for item in raw:
        if not isinstance(item, (list, tuple)) or len(item) != 2:
            raise ValueError("malformed histogram entry")
        left, count = item
        left_f = float(left)
        count_f = float(count)
        if not (math.isfinite(left_f) and math.isfinite(count_f)) or count_f < 0:
            raise ValueError("invalid histogram bin values")
        idx = int(round((left_f - hist_min) / step))
        if idx < 0 or idx >= n_bins:
            raise ValueError("histogram bin index out of range")
        expected_left = hist_min + idx * step
        if abs(left_f - expected_left) > 1e-6:
            raise ValueError("histogram bin edge mismatch")
        if idx in seen:
            raise ValueError("duplicate histogram bin")
        seen.add(idx)
        count_i = int(round(count_f))
        if abs(count_f - count_i) > 1e-6:
            raise ValueError("non-integer count in unweighted histogram")
        counts[idx] = count_i
    return counts


def _analyse_date(ee, image, cfg: dict) -> tuple[dict, object]:
    hist_cfg = cfg.get("histogram", {})
    hist_min = float(hist_cfg.get("min", -40))
    hist_max = float(hist_cfg.get("max", 10))
    n_bins = int(hist_cfg.get("bins", 256))
    threshold_range = cfg.get("threshold_range", [-30, -5])

    reducer = ee.Reducer.fixedHistogram(hist_min, hist_max, n_bins, False).unweighted()
    info = image.reduceRegion(
        reducer=reducer,
        **_reduction_args(cfg, _window_region(ee, cfg)),
    ).getInfo()
    raw = info.get("VV") if isinstance(info, dict) else None
    counts = _extract_histogram_counts(raw, hist_min, hist_max, n_bins)
    edges = [hist_min + i * (hist_max - hist_min) / n_bins for i in range(n_bins + 1)]

    split_res = kittler_split(counts, edges, threshold_range)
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


def main() -> None:
    cfg = json.loads(Path("task.json").read_text(encoding="utf-8"))
    inputs = rio.get_inputs()
    import ee

    county = inputs["county_mask"]
    images = {
        date: ee.Image(cfg[f"{date}_id"]).select("VV").toDouble().updateMask(county)
        for date in ("pre", "post")
    }

    dates = {}
    water = {}
    for date in ("pre", "post"):
        dates[date], water[date] = _analyse_date(ee, images[date], cfg)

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
        flood = ee.Image(0).updateMask(ee.Image(0)).updateMask(county)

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
