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
        if not math.isfinite(c) or c < 0.0:
            raise ValueError("Counts must be finite and nonnegative")
    for i, e in enumerate(edges_list):
        if not math.isfinite(e):
            raise ValueError("Bin edges must be finite")
        if i > 0 and e <= edges_list[i - 1]:
            raise ValueError("Bin edges must be strictly increasing")
    lo, hi = float(threshold_range[0]), float(threshold_range[1])

    total = sum(counts_list)
    if b < 2 or total <= 0.0:
        return {
            "status": "NO_VALID_SPLIT",
            "split_index": None,
            "threshold": None,
            "criterion": None,
        }

    centers = [0.5 * (edges_list[i] + edges_list[i + 1]) for i in range(b)]
    candidates = []

    for s in range(b - 1):
        edge = edges_list[s + 1]
        if edge < lo or edge > hi:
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

        mu0 = sum(counts_list[i] * centers[i] for i in range(0, s + 1)) / w0
        mu1 = sum(counts_list[i] * centers[i] for i in range(s + 1, b)) / w1

        var0 = sum(counts_list[i] * ((centers[i] - mu0) ** 2) for i in range(0, s + 1)) / w0
        var1 = sum(counts_list[i] * ((centers[i] - mu1) ** 2) for i in range(s + 1, b)) / w1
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
            candidates.append((int(s), float(edge), float(j_val)))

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


def _window_geometry(cfg):
    tr = cfg["window_transform"]
    w = int(cfg["width"])
    h = int(cfg["height"])
    left = float(tr[2])
    top = float(tr[5])
    right = left + w * float(tr[0])
    bottom = top + h * float(tr[4])
    x_min, x_max = min(left, right), max(left, right)
    y_min, y_max = min(bottom, top), max(bottom, top)
    return ee.Geometry.Rectangle(
        [x_min, y_min, x_max, y_max],
        proj=ee.Projection(cfg["crs"]),
        geodesic=False,
    )


def _extract_histogram_counts(raw, h_min=-40.0, h_max=10.0, n_bins=256):
    counts = [0] * n_bins
    if raw is None:
        return counts
    if not isinstance(raw, list):
        raise ValueError("Malformed histogram result: not a list")
    if len(raw) == 0:
        return counts
    if len(raw) > n_bins:
        raise ValueError("Malformed histogram result: too many bins")
    step = (h_max - h_min) / n_bins
    seen = set()
    for entry in raw:
        if not isinstance(entry, (list, tuple)) or len(entry) != 2:
            raise ValueError("Malformed histogram entry")
        left, cnt = entry[0], entry[1]
        if left is None or cnt is None:
            raise ValueError("Malformed histogram entry values")
        left_f = float(left)
        cnt_f = float(cnt)
        if not math.isfinite(left_f) or not math.isfinite(cnt_f) or cnt_f < 0:
            raise ValueError("Invalid histogram values")
        idx = int(round((left_f - h_min) / step))
        if idx < 0 or idx >= n_bins or abs((h_min + idx * step) - left_f) > 1e-6:
            raise ValueError(f"Unexpected histogram bin edge: {left_f}")
        if idx in seen:
            raise ValueError(f"Duplicate histogram bin index: {idx}")
        seen.add(idx)
        counts[idx] = int(round(cnt_f))
    return counts


def _analyse_date(image, cfg, geom):
    reducer = ee.Reducer.fixedHistogram(-40, 10, 256, False).unweighted()
    info = image.reduceRegion(
        reducer=reducer,
        geometry=geom,
        crs=cfg["crs"],
        crsTransform=cfg["window_transform"],
        maxPixels=100000000,
        tileScale=4,
        bestEffort=False,
    ).getInfo()
    raw = info.get("VV") if isinstance(info, dict) else None
    counts = _extract_histogram_counts(raw, -40.0, 10.0, 256)
    edges = [-40.0 + i * (50.0 / 256.0) for i in range(257)]
    t_range = cfg.get("threshold_range", [-30, -5])
    split = kittler_split(counts, edges, t_range)

    if split["status"] == "OK":
        water = image.lt(split["threshold"])
    else:
        water = ee.Image(0).updateMask(ee.Image(0))

    date_result = {
        "status": str(split["status"]),
        "split_index": int(split["split_index"]) if split["split_index"] is not None else None,
        "threshold": float(split["threshold"]) if split["threshold"] is not None else None,
        "criterion": float(split["criterion"]) if split["criterion"] is not None else None,
        "histogram_counts": [int(c) for c in counts],
    }
    return date_result, water


def main():
    cfg = json.loads(Path("task.json").read_text(encoding="utf-8"))
    inputs = rio.get_inputs()
    county = inputs["county_mask"]
    geom = _window_geometry(cfg)

    images = {
        date: ee.Image(cfg[date + "_id"]).select("VV").updateMask(county)
        for date in ("pre", "post")
    }

    dates = {}
    water = {}
    for date in ("pre", "post"):
        dates[date], water[date] = _analyse_date(images[date], cfg, geom)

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

    all_ok = (
        dates["pre"]["status"] == "OK"
        and dates["post"]["status"] == "OK"
        and all(outputs[k].get("status") == "completed" for k in ("pre_water", "post_water", "flood"))
    )

    result = {
        "task_id": str(cfg["task_id"]),
        "status": "OK" if all_ok else "NO_VALID_SPLIT",
        "pre": dates["pre"],
        "post": dates["post"],
        "outputs": outputs,
    }

    Path("result.json").write_text(json.dumps(result, allow_nan=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
