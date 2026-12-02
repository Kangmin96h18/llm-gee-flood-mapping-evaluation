from __future__ import annotations

import json
import math
from pathlib import Path
import ee
import runner_io_s24 as rio


def _compute_eta_splits(counts: list[float], centres: list[float], candidate_splits: list[int]) -> list[tuple[int, float]]:
    b_len = len(counts)
    positive_bins = sum(1 for c in counts if c > 0.0)
    total_count = float(sum(counts))
    if total_count <= 0.0 or positive_bins < 2:
        return []

    mean_total = sum(counts[i] * centres[i] for i in range(b_len)) / total_count
    var_total = sum(counts[i] * ((centres[i] - mean_total) ** 2) for i in range(b_len)) / total_count
    if var_total <= 0.0:
        return []

    prefix_count = [0.0] * b_len
    prefix_sum = [0.0] * b_len
    acc_c = 0.0
    acc_s = 0.0
    for i in range(b_len):
        acc_c += counts[i]
        acc_s += counts[i] * centres[i]
        prefix_count[i] = acc_c
        prefix_sum[i] = acc_s

    total_sum = prefix_sum[-1]
    defined: list[tuple[int, float]] = []
    for s in candidate_splits:
        c0 = prefix_count[s]
        c1 = total_count - c0
        if c0 <= 0.0 or c1 <= 0.0:
            continue
        p0 = c0 / total_count
        p1 = c1 / total_count
        m0 = prefix_sum[s] / c0
        m1 = (total_sum - prefix_sum[s]) / c1
        eta = (p0 * p1 * ((m0 - m1) ** 2)) / var_total
        if math.isfinite(eta):
            defined.append((int(s), float(eta)))
    return defined


def bmax_otsu(payload: dict) -> dict:
    if not isinstance(payload, dict):
        raise ValueError("payload must be a dict")

    raw_edges = payload.get("bin_edges")
    if not isinstance(raw_edges, (list, tuple)) or len(raw_edges) < 2:
        raise ValueError("bin_edges must have length >= 2")
    bin_edges = [float(x) for x in raw_edges]
    if any(not math.isfinite(x) for x in bin_edges):
        raise ValueError("bin_edges must be finite")
    for i in range(len(bin_edges) - 1):
        if not (bin_edges[i] < bin_edges[i + 1]):
            raise ValueError("bin_edges must be strictly increasing")

    b_len = len(bin_edges) - 1
    centres = [0.5 * (bin_edges[i] + bin_edges[i + 1]) for i in range(b_len)]

    bmax_cutoff = float(payload.get("bmax_cutoff"))
    if not (math.isfinite(bmax_cutoff) and 0.0 < bmax_cutoff < 1.0):
        raise ValueError("bmax_cutoff must satisfy 0 < bmax_cutoff < 1")

    raw_range = payload.get("threshold_range")
    if not isinstance(raw_range, (list, tuple)) or len(raw_range) != 2:
        raise ValueError("threshold_range must be a pair [lo, hi]")
    lo, hi = float(raw_range[0]), float(raw_range[1])
    if not (math.isfinite(lo) and math.isfinite(hi) and lo <= hi):
        raise ValueError("threshold_range must be finite with lo <= hi")

    tiles = payload.get("tiles")
    if not isinstance(tiles, (list, tuple)) or len(tiles) == 0:
        raise ValueError("tiles must be a non-empty list")

    candidate_splits = [
        s for s in range(b_len - 1)
        if lo <= bin_edges[s + 1] <= hi
    ]

    tile_bmax: list[float | None] = []
    selected_tiles: list[int] = []
    parsed_tile_counts: list[list[float]] = []

    for idx, tile in enumerate(tiles):
        if not isinstance(tile, dict):
            raise ValueError("each tile must be a dict")
        raw_counts = tile.get("counts")
        if not isinstance(raw_counts, (list, tuple)) or len(raw_counts) != b_len:
            raise ValueError("tile counts length must equal B")
        counts = [float(c) for c in raw_counts]
        if any((not math.isfinite(c)) or c < 0.0 for c in counts):
            raise ValueError("tile counts must be nonnegative finite numbers")

        vp_raw = tile.get("valid_pixels")
        tp_raw = tile.get("tile_pixels")
        if isinstance(vp_raw, bool) or isinstance(tp_raw, bool) or vp_raw is None or tp_raw is None:
            raise ValueError("valid_pixels and tile_pixels must be integers")
        valid_pixels = int(vp_raw)
        tile_pixels = int(tp_raw)
        if valid_pixels != vp_raw or tile_pixels != tp_raw:
            raise ValueError("valid_pixels and tile_pixels must be integers")
        if tile_pixels <= 0 or not (0 <= valid_pixels <= tile_pixels):
            raise ValueError("invalid valid_pixels or tile_pixels")

        parsed_tile_counts.append(counts)

        if 2 * valid_pixels < tile_pixels:
            tile_bmax.append(None)
            continue

        defined = _compute_eta_splits(counts, centres, candidate_splits)
        if not defined:
            tile_bmax.append(None)
            continue

        bmax_val = float(max(eta for _, eta in defined))
        tile_bmax.append(bmax_val)
        if bmax_val > bmax_cutoff:
            selected_tiles.append(int(idx))

    if not selected_tiles:
        return {
            "status": "NO_BIMODAL_TILE",
            "tile_bmax": tile_bmax,
            "selected_tiles": [],
            "split_index": None,
            "threshold": None,
            "criterion": None,
        }

    pooled_counts = [0.0] * b_len
    for idx in selected_tiles:
        t_counts = parsed_tile_counts[idx]
        for i in range(b_len):
            pooled_counts[i] += t_counts[i]

    pooled_defined = _compute_eta_splits(pooled_counts, centres, candidate_splits)
    if not pooled_defined:
        return {
            "status": "NO_BIMODAL_TILE",
            "tile_bmax": tile_bmax,
            "selected_tiles": [],
            "split_index": None,
            "threshold": None,
            "criterion": None,
        }

    eta_max = max(eta for _, eta in pooled_defined)
    chosen_s, chosen_eta = pooled_defined[0]
    for s, eta in pooled_defined:
        if eta >= eta_max - 1e-12:
            chosen_s = int(s)
            chosen_eta = float(eta)
            break

    return {
        "status": "OK",
        "tile_bmax": tile_bmax,
        "selected_tiles": [int(i) for i in selected_tiles],
        "split_index": int(chosen_s),
        "threshold": float(bin_edges[chosen_s + 1]),
        "criterion": float(chosen_eta),
    }


def _tile_geometry(cfg: dict, tile_row: int, tile_col: int, tile_size: int) -> ee.Geometry:
    tr = cfg["window_transform"]
    row = tile_row * tile_size
    col = tile_col * tile_size
    left = tr[2] + col * tr[0]
    right = left + tile_size * tr[0]
    top = tr[5] + row * tr[4]
    bottom = top + tile_size * tr[4]
    x_min, x_max = (left, right) if left <= right else (right, left)
    y_min, y_max = (bottom, top) if bottom <= top else (top, bottom)
    return ee.Geometry.Rectangle(
        [x_min, y_min, x_max, y_max],
        proj=ee.Projection(cfg["crs"]),
        geodesic=False,
    )


def _parse_histogram(raw_hist, h_min: float, h_max: float, bins: int) -> list[int]:
    counts = [0] * bins
    if raw_hist is None:
        return counts
    if not isinstance(raw_hist, list):
        raise ValueError("Malformed histogram result: not a list")
    step = (h_max - h_min) / bins
    seen = set()
    for entry in raw_hist:
        if not isinstance(entry, (list, tuple)) or len(entry) != 2:
            raise ValueError("Malformed histogram entry")
        left_val, cnt_val = entry[0], entry[1]
        if left_val is None or cnt_val is None:
            raise ValueError("Malformed histogram entry values")
        left_f = float(left_val)
        cnt_f = float(cnt_val)
        if not (math.isfinite(left_f) and math.isfinite(cnt_f)) or cnt_f < 0:
            raise ValueError("Malformed histogram numerical values")
        idx_f = (left_f - h_min) / step
        idx = int(round(idx_f))
        if abs(idx_f - idx) > 1e-4 or not (0 <= idx < bins):
            raise ValueError(f"Histogram bin edge out of alignment: {left_f}")
        if idx in seen:
            raise ValueError(f"Duplicate histogram bin index: {idx}")
        seen.add(idx)
        cnt_i = int(round(cnt_f))
        if abs(cnt_f - cnt_i) > 1e-6:
            raise ValueError(f"Non-integer histogram count from unweighted reducer: {cnt_f}")
        counts[idx] = cnt_i
    return counts


def _reduce_date_tiles(image: ee.Image, cfg: dict) -> tuple[list[int], list[list[int]]]:
    h_cfg = cfg["histogram"]
    h_min = float(h_cfg["min"])
    h_max = float(h_cfg["max"])
    bins = int(h_cfg["bins"])
    tile_size = int(cfg.get("tile_size", 512))
    n_rows = int(cfg["height"]) // tile_size
    n_cols = int(cfg["width"]) // tile_size

    hist_reducer = ee.Reducer.fixedHistogram(h_min, h_max, bins, False).unweighted()
    count_reducer = ee.Reducer.count().unweighted()
    combined_reducer = hist_reducer.combine(reducer2=count_reducer, sharedInputs=True)

    reduce_kwargs = {
        "crs": cfg["crs"],
        "crsTransform": cfg["window_transform"],
        "maxPixels": int(cfg.get("max_pixels", 100000000)),
        "tileScale": int(cfg.get("tile_scale", 4)),
        "bestEffort": False,
    }

    tile_valid_pixels = [0] * (n_rows * n_cols)
    tile_counts: list[list[int]] = [[0] * bins for _ in range(n_rows * n_cols)]

    # Batch 8 tiles per getInfo call to avoid concurrent aggregation limit while staying fast
    for i in range(n_rows):
        batch = {}
        for j in range(n_cols):
            tile_id = i * n_cols + j
            geom = _tile_geometry(cfg, i, j, tile_size)
            batch[str(tile_id)] = image.reduceRegion(
                reducer=combined_reducer,
                geometry=geom,
                **reduce_kwargs,
            )
        batch_info = ee.Dictionary(batch).getInfo()
        for j in range(n_cols):
            tile_id = i * n_cols + j
            res = batch_info.get(str(tile_id)) or {}
            raw_cnt = res.get("VV_count", res.get("count"))
            vp = 0 if raw_cnt is None else int(round(float(raw_cnt)))
            raw_hist = res.get("VV_histogram", res.get("histogram", res.get("VV")))
            counts = _parse_histogram(raw_hist, h_min, h_max, bins)
            tile_valid_pixels[tile_id] = int(vp)
            tile_counts[tile_id] = counts

    return tile_valid_pixels, tile_counts


def _analyse_date(image: ee.Image, cfg: dict) -> tuple[dict, ee.Image]:
    h_cfg = cfg["histogram"]
    h_min = float(h_cfg["min"])
    h_max = float(h_cfg["max"])
    bins = int(h_cfg["bins"])
    tile_size = int(cfg.get("tile_size", 512))
    tile_pixels = tile_size * tile_size
    bin_edges = [h_min + i * ((h_max - h_min) / bins) for i in range(bins + 1)]

    tile_valid_pixels, tile_counts = _reduce_date_tiles(image, cfg)

    tiles_payload = [
        {
            "counts": tile_counts[idx],
            "valid_pixels": int(tile_valid_pixels[idx]),
            "tile_pixels": int(tile_pixels),
        }
        for idx in range(len(tile_valid_pixels))
    ]
    payload = {
        "bin_edges": bin_edges,
        "tiles": tiles_payload,
        "bmax_cutoff": float(cfg["bmax_cutoff"]),
        "threshold_range": [float(cfg["threshold_range"][0]), float(cfg["threshold_range"][1])],
    }

    bo_res = bmax_otsu(payload)
    selected_tiles = [int(i) for i in bo_res["selected_tiles"]]

    pooled_counts = [0] * bins
    for idx in selected_tiles:
        t_c = tile_counts[idx]
        for b_i in range(bins):
            pooled_counts[b_i] += int(t_c[b_i])

    status = str(bo_res["status"])
    threshold = None if bo_res["threshold"] is None else float(bo_res["threshold"])
    split_index = None if bo_res["split_index"] is None else int(bo_res["split_index"])
    criterion = None if bo_res["criterion"] is None else float(bo_res["criterion"])
    tile_bmax = [None if v is None else float(v) for v in bo_res["tile_bmax"]]

    if status == "OK" and threshold is not None:
        water = image.lt(threshold)
    else:
        water = ee.Image.constant(0).updateMask(ee.Image.constant(0))

    date_dict = {
        "status": status,
        "tile_valid_pixels": [int(v) for v in tile_valid_pixels],
        "tile_bmax": tile_bmax,
        "selected_tiles": selected_tiles,
        "split_index": split_index,
        "threshold": threshold,
        "criterion": criterion,
        "pooled_histogram_counts": [int(c) for c in pooled_counts],
    }
    return date_dict, water


def main() -> None:
    cfg = json.loads(Path("task.json").read_text(encoding="utf-8"))
    inputs = rio.get_inputs()
    county = inputs["county_mask"]

    images = {
        date: ee.Image(cfg[f"{date}_id"]).select("VV").updateMask(county)
        for date in ("pre", "post")
    }

    dates = {}
    water = {}
    for date in ("pre", "post"):
        dates[date], water[date] = _analyse_date(images[date], cfg)

    wc = inputs["jrc_waterclass"]
    obs = inputs["jrc_valid_obs"]

    wc_123 = wc.eq(1).Or(wc.eq(2)).Or(wc.eq(3)).unmask(0)
    wc_masked_obs_pos = wc.mask().Not().And(obs.unmask(0).gt(0))
    jrc_known = wc_123.Or(wc_masked_obs_pos)
    permanent = wc.eq(3).unmask(0)

    if dates["pre"]["status"] == "OK" and dates["post"]["status"] == "OK":
        flood = (
            water["post"]
            .And(water["pre"].Not())
            .And(permanent.Not())
            .updateMask(jrc_known)
            .updateMask(county)
        )
    else:
        flood = ee.Image.constant(0).updateMask(ee.Image.constant(0))

    outputs = {
        "pre_water": rio.save_raster(water["pre"], "pre_water"),
        "post_water": rio.save_raster(water["post"], "post_water"),
        "flood": rio.save_raster(flood, "flood"),
    }

    all_exports_ok = all(
        isinstance(outputs.get(k), dict) and outputs[k].get("status") == "completed"
        for k in ("pre_water", "post_water", "flood")
    )
    top_status = (
        "OK"
        if (dates["pre"]["status"] == "OK" and dates["post"]["status"] == "OK" and all_exports_ok)
        else "NO_BIMODAL_TILE"
    )

    result = {
        "status": top_status,
        "pre": dates["pre"],
        "post": dates["post"],
        "outputs": outputs,
    }
    Path("result.json").write_text(json.dumps(result, allow_nan=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
