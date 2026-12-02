from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np


def _is_int_like(val: Any) -> bool:
    if isinstance(val, bool):
        return False
    return isinstance(val, (int, np.integer))


def _is_num_like(val: Any) -> bool:
    if isinstance(val, bool):
        return False
    return isinstance(val, (int, float, np.integer, np.floating))


def _compute_eta_for_splits(
    counts: list[float],
    centers: list[float],
    candidate_splits: list[int],
) -> dict[int, float] | None:
    b_count = len(counts)
    pos_bins = sum(1 for c in counts if c > 0.0)
    total = float(sum(counts))
    if total <= 0.0 or pos_bins < 2:
        return None

    mean_all = sum(counts[i] * centers[i] for i in range(b_count)) / total
    var_all = sum(counts[i] * ((centers[i] - mean_all) ** 2) for i in range(b_count)) / total
    if var_all <= 0.0 or not math.isfinite(var_all):
        return None

    etas: dict[int, float] = {}
    for s in candidate_splits:
        n0 = float(sum(counts[: s + 1]))
        n1 = float(sum(counts[s + 1 :]))
        if n0 <= 0.0 or n1 <= 0.0:
            continue
        p0 = n0 / total
        p1 = n1 / total
        m0 = sum(counts[i] * centers[i] for i in range(s + 1)) / n0
        m1 = sum(counts[i] * centers[i] for i in range(s + 1, b_count)) / n1
        eta = (p0 * p1 * ((m0 - m1) ** 2)) / var_all
        if math.isfinite(eta):
            etas[int(s)] = float(eta)
    return etas


def bmax_otsu(payload: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(payload, dict):
        raise ValueError("payload must be a dict")
    for req_key in ("bin_edges", "tiles", "bmax_cutoff", "threshold_range"):
        if req_key not in payload:
            raise ValueError(f"missing required key: {req_key}")

    raw_edges = payload["bin_edges"]
    if not isinstance(raw_edges, (list, tuple, np.ndarray)) or len(raw_edges) < 2:
        raise ValueError("bin_edges must contain at least 2 edges")
    edges: list[float] = []
    for e in raw_edges:
        if not _is_num_like(e) or not math.isfinite(float(e)):
            raise ValueError("bin_edges must be finite numbers")
        edges.append(float(e))
    for i in range(len(edges) - 1):
        if not (edges[i] < edges[i + 1]):
            raise ValueError("bin_edges must be strictly increasing")

    b_count = len(edges) - 1
    centers = [(edges[i] + edges[i + 1]) / 2.0 for i in range(b_count)]

    raw_cutoff = payload["bmax_cutoff"]
    if not _is_num_like(raw_cutoff) or not math.isfinite(float(raw_cutoff)):
        raise ValueError("bmax_cutoff must be a finite number")
    bmax_cutoff = float(raw_cutoff)
    if not (0.0 < bmax_cutoff < 1.0):
        raise ValueError("bmax_cutoff must be in (0, 1)")

    raw_range = payload["threshold_range"]
    if not isinstance(raw_range, (list, tuple, np.ndarray)) or len(raw_range) != 2:
        raise ValueError("threshold_range must be [lo, hi]")
    if not _is_num_like(raw_range[0]) or not _is_num_like(raw_range[1]):
        raise ValueError("threshold_range bounds must be numbers")
    lo = float(raw_range[0])
    hi = float(raw_range[1])
    if not (math.isfinite(lo) and math.isfinite(hi) and lo <= hi):
        raise ValueError("threshold_range must be finite with lo <= hi")

    raw_tiles = payload["tiles"]
    if not isinstance(raw_tiles, (list, tuple)) or len(raw_tiles) == 0:
        raise ValueError("tiles must be a non-empty sequence")

    candidate_splits = [
        s for s in range(b_count - 1) if lo <= edges[s + 1] <= hi
    ]

    parsed_tiles: list[tuple[list[float], int, int]] = []
    for t in raw_tiles:
        if not isinstance(t, dict):
            raise ValueError("each tile must be a dict")
        for tk in ("counts", "valid_pixels", "tile_pixels"):
            if tk not in t:
                raise ValueError(f"tile missing key: {tk}")
        vp = t["valid_pixels"]
        tp = t["tile_pixels"]
        if not _is_int_like(vp) or not _is_int_like(tp):
            raise ValueError("valid_pixels and tile_pixels must be integers")
        vp_int = int(vp)
        tp_int = int(tp)
        if tp_int <= 0 or vp_int < 0 or vp_int > tp_int:
            raise ValueError("invalid valid_pixels or tile_pixels bounds")

        raw_counts = t["counts"]
        if not isinstance(raw_counts, (list, tuple, np.ndarray)) or len(raw_counts) != b_count:
            raise ValueError("tile counts length must match B")
        c_list: list[float] = []
        for c in raw_counts:
            if not _is_num_like(c) or not math.isfinite(float(c)) or float(c) < 0.0:
                raise ValueError("counts must be nonnegative finite numbers")
            c_list.append(float(c))
        parsed_tiles.append((c_list, vp_int, tp_int))

    tile_bmax: list[float | None] = []
    selected_tiles: list[int] = []

    for idx, (c_list, vp_int, tp_int) in enumerate(parsed_tiles):
        if 2 * vp_int < tp_int:
            tile_bmax.append(None)
            continue
        etas = _compute_eta_for_splits(c_list, centers, candidate_splits)
        if not etas:
            tile_bmax.append(None)
            continue
        bmax_val = float(max(etas.values()))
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

    pooled = [0.0] * b_count
    for idx in selected_tiles:
        c_list = parsed_tiles[idx][0]
        for i in range(b_count):
            pooled[i] += c_list[i]

    pooled_etas = _compute_eta_for_splits(pooled, centers, candidate_splits)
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
    best_s: int | None = None
    for s in candidate_splits:
        if s in pooled_etas and pooled_etas[s] >= eta_max - 1e-12:
            best_s = int(s)
            break

    if best_s is None:
        return {
            "status": "NO_BIMODAL_TILE",
            "tile_bmax": tile_bmax,
            "selected_tiles": [],
            "split_index": None,
            "threshold": None,
            "criterion": None,
        }

    return {
        "status": "OK",
        "tile_bmax": tile_bmax,
        "selected_tiles": selected_tiles,
        "split_index": int(best_s),
        "threshold": float(edges[best_s + 1]),
        "criterion": float(pooled_etas[best_s]),
    }


def _tile_geometry(ee_mod: Any, cfg: dict[str, Any], row: int, col: int, size: int) -> Any:
    tr = cfg["window_transform"]
    left = tr[2] + col * tr[0]
    top = tr[5] + row * tr[4]
    right = left + size * tr[0]
    bottom = top + size * tr[4]
    return ee_mod.Geometry.Rectangle(
        [left, bottom, right, top],
        proj=ee_mod.Projection(cfg["crs"]),
        geodesic=False,
    )


def _reduction_args(cfg: dict[str, Any], geometry: Any) -> dict[str, Any]:
    return {
        "geometry": geometry,
        "crs": cfg["crs"],
        "crsTransform": cfg["window_transform"],
        "maxPixels": int(cfg["max_pixels"]),
        "tileScale": int(cfg["tile_scale"]),
        "bestEffort": False,
    }


def _parse_histogram(raw: Any, h_min: float, h_max: float, h_bins: int) -> list[int]:
    if raw is None or raw == []:
        return [0] * h_bins
    if not isinstance(raw, list) or len(raw) != h_bins:
        raise ValueError("Malformed non-empty histogram returned from GEE")
    step = (h_max - h_min) / h_bins
    counts = [0] * h_bins
    for item in raw:
        if not isinstance(item, (list, tuple)) or len(item) != 2:
            raise ValueError("Malformed histogram bin entry")
        left, count = item
        if not _is_num_like(left) or not _is_num_like(count):
            raise ValueError("Non-numeric histogram bin entry")
        left_f = float(left)
        count_f = float(count)
        if not (math.isfinite(left_f) and math.isfinite(count_f)) or count_f < 0.0:
            raise ValueError("Invalid histogram bin values")
        idx = int(round((left_f - h_min) / step))
        if idx < 0 or idx >= h_bins:
            raise ValueError("Histogram bin index out of range")
        expected_left = h_min + idx * step
        if abs(left_f - expected_left) > 1e-6:
            raise ValueError("Histogram bin edge mismatch")
        counts[idx] = int(round(count_f))
    return counts


def _analyse_date(ee_mod: Any, image: Any, cfg: dict[str, Any]) -> tuple[dict[str, Any], Any]:
    h_cfg = cfg["histogram"]
    h_min = float(h_cfg["min"])
    h_max = float(h_cfg["max"])
    h_bins = int(h_cfg["bins"])
    edges = [h_min + i * (h_max - h_min) / h_bins for i in range(h_bins + 1)]

    tile_size = int(cfg.get("tile_size", 512))
    width = int(cfg["width"])
    height = int(cfg["height"])
    n_rows = height // tile_size
    n_cols = width // tile_size
    tile_pixels = tile_size * tile_size

    hist_reducer = ee_mod.Reducer.fixedHistogram(h_min, h_max, h_bins, False).unweighted()
    count_reducer = ee_mod.Reducer.count().unweighted()

    tiles_payload: list[dict[str, Any]] = []
    tile_valid_pixels: list[int] = []

    for i in range(n_rows):
        for j in range(n_cols):
            geom = _tile_geometry(ee_mod, cfg, i * tile_size, j * tile_size, tile_size)
            r_args = _reduction_args(cfg, geom)

            raw_hist = image.reduceRegion(reducer=hist_reducer, **r_args).getInfo().get("VV")
            raw_cnt = image.reduceRegion(reducer=count_reducer, **r_args).getInfo().get("VV")

            counts = _parse_histogram(raw_hist, h_min, h_max, h_bins)
            valid_px = 0 if raw_cnt is None else int(round(float(raw_cnt)))

            tile_valid_pixels.append(int(valid_px))
            tiles_payload.append(
                {
                    "counts": counts,
                    "valid_pixels": int(valid_px),
                    "tile_pixels": int(tile_pixels),
                }
            )

    bo_res = bmax_otsu(
        {
            "bin_edges": edges,
            "tiles": tiles_payload,
            "bmax_cutoff": float(cfg["bmax_cutoff"]),
            "threshold_range": [float(cfg["threshold_range"][0]), float(cfg["threshold_range"][1])],
        }
    )

    selected_tiles = [int(idx) for idx in bo_res["selected_tiles"]]
    pooled_counts = [0] * h_bins
    for idx in selected_tiles:
        t_counts = tiles_payload[idx]["counts"]
        for b in range(h_bins):
            pooled_counts[b] += int(t_counts[b])

    status = str(bo_res["status"])
    threshold = bo_res["threshold"]
    if status == "OK" and threshold is not None:
        water = image.lt(float(threshold))
    else:
        water = image.multiply(0).updateMask(ee_mod.Image(0))

    date_result = {
        "status": status,
        "tile_valid_pixels": tile_valid_pixels,
        "tile_bmax": [None if v is None else float(v) for v in bo_res["tile_bmax"]],
        "selected_tiles": selected_tiles,
        "split_index": None if bo_res["split_index"] is None else int(bo_res["split_index"]),
        "threshold": None if threshold is None else float(threshold),
        "criterion": None if bo_res["criterion"] is None else float(bo_res["criterion"]),
        "pooled_histogram_counts": pooled_counts,
    }
    return date_result, water


def main() -> None:
    import ee
    import runner_io_s24 as rio

    cfg = json.loads(Path("task.json").read_text(encoding="utf-8"))
    inputs = rio.get_inputs()
    county = inputs["county_mask"]

    images = {
        date: ee.Image(cfg[f"{date}_id"]).select("VV").toDouble().updateMask(county)
        for date in ("pre", "post")
    }

    dates: dict[str, dict[str, Any]] = {}
    water: dict[str, Any] = {}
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
        flood = images["post"].multiply(0).updateMask(ee.Image(0))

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
    top_status = "OK" if (both_ok and exports_ok) else "NO_BIMODAL_TILE"

    result = {
        "status": top_status,
        "pre": dates["pre"],
        "post": dates["post"],
        "outputs": outputs,
    }
    Path("result.json").write_text(json.dumps(result, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    main()
