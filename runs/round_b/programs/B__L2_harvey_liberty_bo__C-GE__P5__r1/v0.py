from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import ee
import numpy as np
import runner_io_s24 as rio


def _is_int_not_bool(val: Any) -> bool:
    return isinstance(val, (int, np.integer)) and not isinstance(val, bool)


def _is_real_not_bool(val: Any) -> bool:
    return isinstance(val, (int, float, np.number)) and not isinstance(val, bool)


def bmax_otsu(payload: dict) -> dict:
    """Pure tile-based Bmax-Otsu calculation."""
    if not isinstance(payload, dict):
        raise ValueError("payload must be a dict")
    for req_key in ("bin_edges", "tiles", "bmax_cutoff", "threshold_range"):
        if req_key not in payload:
            raise ValueError(f"missing required key: {req_key}")

    raw_edges = payload["bin_edges"]
    if not isinstance(raw_edges, (list, tuple, np.ndarray)) or len(raw_edges) < 2:
        raise ValueError("bin_edges must have length B+1 with B>=1")
    edges: list[float] = []
    for x in raw_edges:
        if not _is_real_not_bool(x) or not math.isfinite(float(x)):
            raise ValueError("bin_edges must be finite real numbers")
        edges.append(float(x))
    for i in range(len(edges) - 1):
        if not (edges[i] < edges[i + 1]):
            raise ValueError("bin_edges must be strictly increasing")
    num_bins = len(edges) - 1

    raw_cutoff = payload["bmax_cutoff"]
    if not _is_real_not_bool(raw_cutoff) or not math.isfinite(float(raw_cutoff)):
        raise ValueError("bmax_cutoff must be a finite number")
    bmax_cutoff = float(raw_cutoff)
    if not (0.0 < bmax_cutoff < 1.0):
        raise ValueError("bmax_cutoff must satisfy 0 < bmax_cutoff < 1")

    raw_range = payload["threshold_range"]
    if not isinstance(raw_range, (list, tuple, np.ndarray)) or len(raw_range) != 2:
        raise ValueError("threshold_range must be a 2-element sequence [lo, hi]")
    if not _is_real_not_bool(raw_range[0]) or not _is_real_not_bool(raw_range[1]):
        raise ValueError("threshold_range elements must be finite numbers")
    lo, hi = float(raw_range[0]), float(raw_range[1])
    if not (math.isfinite(lo) and math.isfinite(hi) and lo <= hi):
        raise ValueError("threshold_range must be finite with lo <= hi")

    raw_tiles = payload["tiles"]
    if not isinstance(raw_tiles, (list, tuple)) or len(raw_tiles) == 0:
        raise ValueError("tiles must be a non-empty list")

    validated_tiles: list[tuple[list[float], int, int]] = []
    for t in raw_tiles:
        if not isinstance(t, dict):
            raise ValueError("each tile must be a dict")
        for tk in ("counts", "valid_pixels", "tile_pixels"):
            if tk not in t:
                raise ValueError(f"tile missing key: {tk}")
        vp = t["valid_pixels"]
        tp = t["tile_pixels"]
        if not _is_int_not_bool(vp) or not _is_int_not_bool(tp):
            raise ValueError("valid_pixels and tile_pixels must be integers")
        vp_int = int(vp)
        tp_int = int(tp)
        if tp_int <= 0 or vp_int < 0 or vp_int > tp_int:
            raise ValueError("must satisfy 0 <= valid_pixels <= tile_pixels and tile_pixels > 0")
        raw_counts = t["counts"]
        if not isinstance(raw_counts, (list, tuple, np.ndarray)) or len(raw_counts) != num_bins:
            raise ValueError("tile counts must have length B")
        counts_f: list[float] = []
        for c in raw_counts:
            if not _is_real_not_bool(c) or not math.isfinite(float(c)) or float(c) < 0.0:
                raise ValueError("counts must be nonnegative finite numbers")
            counts_f.append(float(c))
        validated_tiles.append((counts_f, vp_int, tp_int))

    centers = [(edges[i] + edges[i + 1]) / 2.0 for i in range(num_bins)]
    cand_splits = [s for s in range(num_bins - 1) if lo <= edges[s + 1] <= hi]

    def compute_candidate_etas(counts: list[float]) -> dict[int, float]:
        pos_bins = sum(1 for c in counts if c > 0.0)
        total = float(sum(counts))
        if total <= 0.0 or pos_bins < 2:
            return {}
        m_t = sum(counts[i] * centers[i] for i in range(num_bins)) / total
        sig_t2 = sum(counts[i] * ((centers[i] - m_t) ** 2) for i in range(num_bins)) / total
        if sig_t2 <= 0.0:
            return {}
        etas: dict[int, float] = {}
        for s in cand_splits:
            w0 = float(sum(counts[: s + 1]))
            w1 = float(sum(counts[s + 1 :]))
            if w0 <= 0.0 or w1 <= 0.0:
                continue
            p0 = w0 / total
            p1 = w1 / total
            m0 = sum(counts[i] * centers[i] for i in range(s + 1)) / w0
            m1 = sum(counts[i] * centers[i] for i in range(s + 1, num_bins)) / w1
            eta = (p0 * p1 * ((m0 - m1) ** 2)) / sig_t2
            etas[int(s)] = float(eta)
        return etas

    tile_bmax: list[float | None] = []
    selected_tiles: list[int] = []
    for idx, (counts_f, vp_int, tp_int) in enumerate(validated_tiles):
        if 2 * vp_int < tp_int:
            tile_bmax.append(None)
            continue
        etas = compute_candidate_etas(counts_f)
        if not etas:
            tile_bmax.append(None)
            continue
        bm = float(max(etas.values()))
        tile_bmax.append(bm)
        if bm > bmax_cutoff:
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

    pooled = [0.0] * num_bins
    for idx in selected_tiles:
        c_list = validated_tiles[idx][0]
        for b_i in range(num_bins):
            pooled[b_i] += c_list[b_i]

    pooled_etas = compute_candidate_etas(pooled)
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


def _tile_geometry(cfg: dict, row_idx: int, col_idx: int, tile_size: int) -> ee.Geometry:
    tr = cfg["window_transform"]
    row = row_idx * tile_size
    col = col_idx * tile_size
    left = tr[2] + col * tr[0]
    top = tr[5] + row * tr[4]
    right = left + tile_size * tr[0]
    bottom = top + tile_size * tr[4]
    return ee.Geometry.Rectangle(
        [left, bottom, right, top],
        proj=ee.Projection(cfg["crs"]),
        geodesic=False,
    )


def _reduction_args(cfg: dict, geometry: ee.Geometry) -> dict:
    return {
        "geometry": geometry,
        "crs": cfg["crs"],
        "crsTransform": cfg["window_transform"],
        "maxPixels": int(cfg["max_pixels"]),
        "tileScale": int(cfg["tile_scale"]),
        "bestEffort": False,
    }


def _parse_fixed_histogram(raw: Any, h_min: float, h_max: float, h_bins: int) -> list[int]:
    counts = [0] * h_bins
    if raw is None or raw == []:
        return counts
    if not isinstance(raw, list):
        raise ValueError("Malformed histogram reduction output: not a list")
    step = (h_max - h_min) / h_bins
    seen: set[int] = set()
    for entry in raw:
        if not isinstance(entry, (list, tuple)) or len(entry) != 2:
            raise ValueError("Malformed histogram entry")
        left_val, cnt_val = entry[0], entry[1]
        if not _is_real_not_bool(left_val) or not _is_real_not_bool(cnt_val):
            raise ValueError("Malformed histogram numeric values")
        left_f = float(left_val)
        cnt_f = float(cnt_val)
        if not (math.isfinite(left_f) and math.isfinite(cnt_f)) or cnt_f < 0:
            raise ValueError("Invalid histogram values")
        idx = int(round((left_f - h_min) * h_bins / (h_max - h_min)))
        if idx < 0 or idx >= h_bins:
            raise ValueError("Histogram bin index out of range")
        expected_left = h_min + idx * step
        if abs(left_f - expected_left) > 1e-5:
            raise ValueError("Histogram bin edge mismatch")
        if idx in seen:
            raise ValueError("Duplicate histogram bin")
        seen.add(idx)
        counts[idx] = int(round(cnt_f))
    return counts


def _analyse_date(image: ee.Image, cfg: dict) -> tuple[dict, ee.Image]:
    h_cfg = cfg["histogram"]
    h_min = float(h_cfg["min"])
    h_max = float(h_cfg["max"])
    h_bins = int(h_cfg["bins"])
    tile_size = int(cfg["tile_size"])
    tile_pixels = tile_size * tile_size
    n_rows = int(cfg["height"]) // tile_size
    n_cols = int(cfg["width"]) // tile_size

    hist_reducer = ee.Reducer.fixedHistogram(-40, 10, 256, False).unweighted()
    cnt_reducer = ee.Reducer.count().unweighted()

    tiles_payload: list[dict] = []
    tile_valid_pixels: list[int] = []

    for i in range(n_rows):
        # Batch 4 tiles at a time (8 reduceRegion expressions) to stay well below concurrency limits
        for j_start in range(0, n_cols, 4):
            batch_exprs = []
            for j in range(j_start, min(j_start + 4, n_cols)):
                geom = _tile_geometry(cfg, i, j, tile_size)
                r_args = _reduction_args(cfg, geom)
                h_dict = image.reduceRegion(reducer=hist_reducer, **r_args)
                c_dict = image.reduceRegion(reducer=cnt_reducer, **r_args)
                batch_exprs.append(ee.List([h_dict, c_dict]))
            try:
                batch_res = ee.List(batch_exprs).getInfo()
            except Exception:
                batch_res = [expr.getInfo() for expr in batch_exprs]

            for pair in batch_res:
                h_info, c_info = pair[0], pair[1]
                raw_hist = h_info.get("VV") if isinstance(h_info, dict) else None
                raw_cnt = c_info.get("VV") if isinstance(c_info, dict) else 0
                vp = int(raw_cnt) if raw_cnt is not None else 0
                counts = _parse_fixed_histogram(raw_hist, h_min, h_max, h_bins)
                tile_valid_pixels.append(int(vp))
                tiles_payload.append({
                    "counts": counts,
                    "valid_pixels": int(vp),
                    "tile_pixels": int(tile_pixels),
                })

    edges = [-40.0 + i * (50.0 / 256.0) for i in range(257)]
    payload = {
        "bin_edges": edges,
        "tiles": tiles_payload,
        "bmax_cutoff": float(cfg["bmax_cutoff"]),
        "threshold_range": [float(cfg["threshold_range"][0]), float(cfg["threshold_range"][1])],
    }
    bo_res = bmax_otsu(payload)

    selected_tiles = [int(idx) for idx in bo_res["selected_tiles"]]
    pooled_counts = [0] * h_bins
    for idx in selected_tiles:
        t_counts = tiles_payload[idx]["counts"]
        for b_i in range(h_bins):
            pooled_counts[b_i] += int(t_counts[b_i])

    status = str(bo_res["status"])
    threshold = float(bo_res["threshold"]) if bo_res["threshold"] is not None else None
    split_index = int(bo_res["split_index"]) if bo_res["split_index"] is not None else None
    criterion = float(bo_res["criterion"]) if bo_res["criterion"] is not None else None
    tile_bmax = [float(x) if x is not None else None for x in bo_res["tile_bmax"]]

    if status == "OK" and threshold is not None:
        water = image.lt(threshold)
    else:
        water = image.multiply(0).updateMask(ee.Image(0))

    date_result = {
        "status": status,
        "tile_valid_pixels": tile_valid_pixels,
        "tile_bmax": tile_bmax,
        "selected_tiles": selected_tiles,
        "split_index": split_index,
        "threshold": threshold,
        "criterion": criterion,
        "pooled_histogram_counts": pooled_counts,
    }
    return date_result, water


def main() -> None:
    cfg = json.loads(Path("task.json").read_text(encoding="utf-8"))
    inputs = rio.get_inputs()
    county = inputs["county_mask"]

    images = {
        date: ee.Image(cfg[f"{date}_id"]).select("VV").toDouble().updateMask(county)
        for date in ("pre", "post")
    }

    dates: dict[str, dict] = {}
    water: dict[str, ee.Image] = {}
    for date in ("pre", "post"):
        dates[date], water[date] = _analyse_date(images[date], cfg)

    wc = inputs["jrc_waterclass"]
    obs = inputs["jrc_valid_obs"]
    known = (
        wc.eq(1)
        .Or(wc.eq(2))
        .Or(wc.eq(3))
        .unmask(0)
        .Or(wc.mask().Not().And(obs.gt(0).unmask(0)).unmask(0))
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
        flood = ee.Image(0).updateMask(ee.Image(0))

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
