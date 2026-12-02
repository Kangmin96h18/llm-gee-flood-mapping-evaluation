import concurrent.futures
import json
import math
from pathlib import Path

import numpy as np


def _to_float(val):
    if isinstance(val, (bool, np.bool_)):
        raise ValueError("Boolean is not a valid float")
    f = float(val)
    if not math.isfinite(f):
        raise ValueError("Non-finite float")
    return f


def _to_int(val):
    if isinstance(val, (bool, np.bool_)):
        raise ValueError("Boolean is not a valid integer")
    if isinstance(val, (int, np.integer)):
        return int(val)
    raise ValueError("Expected integer")


def _compute_eta_candidates(counts, centers, candidate_splits):
    n_bins = len(counts)
    pos_bins = sum(1 for c in counts if c > 0)
    total = float(sum(counts))
    if total <= 0.0 or pos_bins < 2:
        return {}

    mu_total = sum(counts[i] * centers[i] for i in range(n_bins)) / total
    sigma_t_sq = sum(counts[i] * ((centers[i] - mu_total) ** 2) for i in range(n_bins)) / total
    if sigma_t_sq <= 0.0:
        return {}

    etas = {}
    for s in candidate_splits:
        n0 = float(sum(counts[: s + 1]))
        n1 = float(sum(counts[s + 1 :]))
        if n0 <= 0.0 or n1 <= 0.0:
            continue
        p0 = n0 / total
        p1 = n1 / total
        m0 = sum(counts[i] * centers[i] for i in range(s + 1)) / n0
        m1 = sum(counts[i] * centers[i] for i in range(s + 1, n_bins)) / n1
        eta = (p0 * p1 * ((m0 - m1) ** 2)) / sigma_t_sq
        etas[s] = float(eta)
    return etas


def bmax_otsu(payload):
    if not isinstance(payload, dict):
        raise ValueError("payload must be a dict")

    raw_edges = payload.get("bin_edges")
    if raw_edges is None or len(raw_edges) < 2:
        raise ValueError("bin_edges must have at least 2 elements")
    edges = [_to_float(e) for e in raw_edges]
    for i in range(len(edges) - 1):
        if not (edges[i] < edges[i + 1]):
            raise ValueError("bin_edges must be strictly increasing")
    n_bins = len(edges) - 1

    raw_tiles = payload.get("tiles")
    if not raw_tiles or not isinstance(raw_tiles, (list, tuple)):
        raise ValueError("tiles must be a non-empty list")

    bmax_cutoff = _to_float(payload.get("bmax_cutoff"))
    if not (0.0 < bmax_cutoff < 1.0):
        raise ValueError("bmax_cutoff must be in (0, 1)")

    raw_range = payload.get("threshold_range")
    if raw_range is None or len(raw_range) != 2:
        raise ValueError("threshold_range must have 2 elements")
    lo, hi = _to_float(raw_range[0]), _to_float(raw_range[1])
    if lo > hi:
        raise ValueError("threshold_range must have lo <= hi")

    centers = [(edges[i] + edges[i + 1]) / 2.0 for i in range(n_bins)]
    candidate_splits = [
        s for s in range(n_bins - 1) if lo <= edges[s + 1] <= hi
    ]

    tile_bmax = []
    parsed_tiles = []
    for t in raw_tiles:
        if not isinstance(t, dict):
            raise ValueError("Each tile must be a dict")
        raw_counts = t.get("counts")
        if raw_counts is None or len(raw_counts) != n_bins:
            raise ValueError("Tile counts length mismatch")
        counts = [_to_float(c) for c in raw_counts]
        if any(c < 0.0 for c in counts):
            raise ValueError("Tile counts must be nonnegative")

        valid_pixels = _to_int(t.get("valid_pixels"))
        tile_pixels = _to_int(t.get("tile_pixels"))
        if tile_pixels <= 0 or valid_pixels < 0 or valid_pixels > tile_pixels:
            raise ValueError("Invalid valid_pixels or tile_pixels")

        parsed_tiles.append(counts)

        if 2 * valid_pixels < tile_pixels:
            tile_bmax.append(None)
            continue

        etas = _compute_eta_candidates(counts, centers, candidate_splits)
        if not etas:
            tile_bmax.append(None)
        else:
            tile_bmax.append(float(max(etas.values())))

    selected_tiles = [
        int(idx)
        for idx, bmax in enumerate(tile_bmax)
        if bmax is not None and bmax > bmax_cutoff
    ]

    if not selected_tiles:
        return {
            "status": "NO_BIMODAL_TILE",
            "tile_bmax": tile_bmax,
            "selected_tiles": [],
            "split_index": None,
            "threshold": None,
            "criterion": None,
        }

    pooled_counts = [
        float(sum(parsed_tiles[idx][b] for idx in selected_tiles))
        for b in range(n_bins)
    ]
    pooled_etas = _compute_eta_candidates(pooled_counts, centers, candidate_splits)
    if not pooled_etas:
        return {
            "status": "NO_BIMODAL_TILE",
            "tile_bmax": tile_bmax,
            "selected_tiles": [],
            "split_index": None,
            "threshold": None,
            "criterion": None,
        }

    eta_max = max(pooled_etas.values())
    best_s = min(s for s, val in pooled_etas.items() if val >= eta_max - 1e-12)
    return {
        "status": "OK",
        "tile_bmax": tile_bmax,
        "selected_tiles": selected_tiles,
        "split_index": int(best_s),
        "threshold": float(edges[best_s + 1]),
        "criterion": float(pooled_etas[best_s]),
    }


def _tile_region(cfg, row, col, size, ee_mod):
    tr = cfg["window_transform"]
    left = tr[2] + col * tr[0]
    top = tr[5] + row * tr[4]
    right = left + size * tr[0]
    bottom = top + size * tr[4]
    return ee_mod.Geometry.Rectangle(
        [min(left, right), min(bottom, top), max(left, right), max(bottom, top)],
        proj=ee_mod.Projection(cfg["crs"]),
        geodesic=False,
    )


def _reduction_args(cfg, geometry):
    return {
        "geometry": geometry,
        "crs": cfg["crs"],
        "crsTransform": cfg["window_transform"],
        "maxPixels": int(cfg["max_pixels"]),
        "tileScale": int(cfg["tile_scale"]),
        "bestEffort": False,
    }


def _parse_histogram(raw, hist_min, hist_max, bins):
    counts = [0] * bins
    if raw is None:
        return counts
    if not isinstance(raw, list):
        raise ValueError("Malformed histogram result")
    step = (hist_max - hist_min) / float(bins)
    for entry in raw:
        if not isinstance(entry, (list, tuple)) or len(entry) != 2:
            raise ValueError("Malformed histogram entry")
        left, cnt = entry
        left_f = _to_float(left)
        cnt_f = _to_float(cnt)
        if cnt_f < 0:
            raise ValueError("Negative histogram count")
        idx = int(round((left_f - hist_min) / step))
        if idx < 0 or idx >= bins:
            raise ValueError("Histogram bin index out of range")
        expected_left = hist_min + idx * step
        if abs(left_f - expected_left) > 1e-5:
            raise ValueError("Histogram bin edge mismatch")
        counts[idx] = int(round(cnt_f))
    return counts


def _analyse_date(image, cfg, ee_mod):
    hist_cfg = cfg["histogram"]
    hist_min = float(hist_cfg["min"])
    hist_max = float(hist_cfg["max"])
    bins = int(hist_cfg["bins"])
    tile_size = int(cfg.get("tile_size", 512))
    tile_pixels = tile_size * tile_size
    width = int(cfg["width"])
    height = int(cfg["height"])

    edges = [hist_min + i * (hist_max - hist_min) / float(bins) for i in range(bins + 1)]
    valid_img = image.multiply(0).add(1).rename("valid")

    coords = [
        (row, col)
        for row in range(0, height, tile_size)
        for col in range(0, width, tile_size)
    ]

    def fetch_tile(rc):
        row, col = rc
        geom = _tile_region(cfg, row, col, tile_size, ee_mod)
        args = _reduction_args(cfg, geom)
        hist_info = (
            image.reduceRegion(
                reducer=ee_mod.Reducer.fixedHistogram(hist_min, hist_max, bins, False).unweighted(),
                **args,
            )
            .getInfo()
        )
        valid_info = (
            valid_img.reduceRegion(
                reducer=ee_mod.Reducer.sum().unweighted(),
                **args,
            )
            .getInfo()
        )
        raw_hist = hist_info.get("VV") if isinstance(hist_info, dict) else None
        counts = _parse_histogram(raw_hist, hist_min, hist_max, bins)
        raw_valid = valid_info.get("valid") if isinstance(valid_info, dict) else 0
        valid_px = int(round(_to_float(raw_valid or 0)))
        return {
            "counts": counts,
            "valid_pixels": valid_px,
            "tile_pixels": tile_pixels,
        }

    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as executor:
        tiles = list(executor.map(fetch_tile, coords))

    payload = {
        "bin_edges": edges,
        "tiles": tiles,
        "bmax_cutoff": float(cfg["bmax_cutoff"]),
        "threshold_range": [float(cfg["threshold_range"][0]), float(cfg["threshold_range"][1])],
    }
    bo_res = bmax_otsu(payload)

    selected_set = set(bo_res["selected_tiles"])
    pooled_counts = [
        int(sum(tiles[idx]["counts"][b] for idx in selected_set))
        for b in range(bins)
    ]
    tile_valid_pixels = [int(t["valid_pixels"]) for t in tiles]

    if bo_res["status"] == "OK" and bo_res["threshold"] is not None:
        water = image.lt(float(bo_res["threshold"]))
    else:
        water = image.multiply(0).updateMask(ee_mod.Image(0))

    date_result = {
        "status": str(bo_res["status"]),
        "tile_valid_pixels": tile_valid_pixels,
        "tile_bmax": [None if v is None else float(v) for v in bo_res["tile_bmax"]],
        "selected_tiles": [int(i) for i in bo_res["selected_tiles"]],
        "split_index": None if bo_res["split_index"] is None else int(bo_res["split_index"]),
        "threshold": None if bo_res["threshold"] is None else float(bo_res["threshold"]),
        "criterion": None if bo_res["criterion"] is None else float(bo_res["criterion"]),
        "pooled_histogram_counts": pooled_counts,
    }
    return date_result, water


def main():
    import ee
    import runner_io_main as rio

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
        dates[date], water[date] = _analyse_date(images[date], cfg, ee)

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
        flood = images["post"].multiply(0).updateMask(ee.Image(0))

    outputs = {
        "pre_water": rio.save_raster(water["pre"], "pre_water"),
        "post_water": rio.save_raster(water["post"], "post_water"),
        "flood": rio.save_raster(flood, "flood"),
    }

    exports_ok = all(
        isinstance(r, dict) and r.get("status") == "completed"
        for r in outputs.values()
    )
    both_ok = dates["pre"]["status"] == "OK" and dates["post"]["status"] == "OK"
    if both_ok and not exports_ok:
        raise RuntimeError("One or more raster exports failed")

    top_status = "OK" if (both_ok and exports_ok) else "NO_BIMODAL_TILE"

    result = {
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
