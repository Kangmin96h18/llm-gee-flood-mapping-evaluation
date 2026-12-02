from __future__ import annotations

import json
import math
from pathlib import Path
import numpy as np
import ee
import runner_io_s24 as rio


def _is_int_not_bool(val) -> bool:
    return isinstance(val, (int, np.integer)) and not isinstance(val, (bool, np.bool_))


def _is_real_not_bool(val) -> bool:
    if isinstance(val, (bool, np.bool_)):
        return False
    if isinstance(val, (int, float, np.integer, np.floating)):
        return math.isfinite(float(val))
    return False


def _compute_etas(counts: list[float], centres: list[float], candidate_splits: list[int]) -> dict[int, float]:
    pos_bins = sum(1 for c in counts if c > 0.0)
    total = float(sum(counts))
    if total <= 0.0 or pos_bins < 2:
        return {}
    m_total = sum(c * x for c, x in zip(counts, centres)) / total
    sigma_t2 = sum(c * ((x - m_total) ** 2) for c, x in zip(counts, centres)) / total
    if sigma_t2 <= 0.0 or not candidate_splits:
        return {}
    b_len = len(counts)
    etas: dict[int, float] = {}
    for s in candidate_splits:
        n0 = float(sum(counts[: s + 1]))
        n1 = float(sum(counts[s + 1 :]))
        if n0 <= 0.0 or n1 <= 0.0:
            continue
        p0 = n0 / total
        p1 = n1 / total
        m0 = sum(counts[i] * centres[i] for i in range(s + 1)) / n0
        m1 = sum(counts[i] * centres[i] for i in range(s + 1, b_len)) / n1
        eta = (p0 * p1 * ((m0 - m1) ** 2)) / sigma_t2
        etas[int(s)] = float(eta)
    return etas


def bmax_otsu(payload: dict) -> dict:
    if not isinstance(payload, dict):
        raise ValueError("payload must be a dict")
    for key in ("bin_edges", "tiles", "bmax_cutoff", "threshold_range"):
        if key not in payload:
            raise ValueError(f"missing required key: {key}")

    raw_edges = payload["bin_edges"]
    if not isinstance(raw_edges, (list, tuple, np.ndarray)) or len(raw_edges) < 2:
        raise ValueError("bin_edges must have at least 2 elements")
    edges: list[float] = []
    for e in raw_edges:
        if not _is_real_not_bool(e):
            raise ValueError("bin_edges must contain finite real numbers")
        edges.append(float(e))
    for i in range(len(edges) - 1):
        if not (edges[i] < edges[i + 1]):
            raise ValueError("bin_edges must be strictly increasing")

    num_bins = len(edges) - 1

    raw_cutoff = payload["bmax_cutoff"]
    if not _is_real_not_bool(raw_cutoff):
        raise ValueError("bmax_cutoff must be a finite real number")
    cutoff = float(raw_cutoff)
    if not (0.0 < cutoff < 1.0):
        raise ValueError("bmax_cutoff must satisfy 0 < bmax_cutoff < 1")

    raw_range = payload["threshold_range"]
    if not isinstance(raw_range, (list, tuple, np.ndarray)) or len(raw_range) != 2:
        raise ValueError("threshold_range must have length 2")
    if not (_is_real_not_bool(raw_range[0]) and _is_real_not_bool(raw_range[1])):
        raise ValueError("threshold_range values must be finite real numbers")
    lo, hi = float(raw_range[0]), float(raw_range[1])
    if lo > hi:
        raise ValueError("threshold_range must satisfy lo <= hi")

    raw_tiles = payload["tiles"]
    if not isinstance(raw_tiles, (list, tuple)) or len(raw_tiles) == 0:
        raise ValueError("tiles must be a non-empty list")

    centres = [(edges[i] + edges[i + 1]) / 2.0 for i in range(num_bins)]
    candidate_splits = [s for s in range(num_bins - 1) if lo <= edges[s + 1] <= hi]

    parsed_tiles: list[tuple[list[float], int, int]] = []
    for t in raw_tiles:
        if not isinstance(t, dict):
            raise ValueError("each tile must be a dict")
        for k in ("counts", "valid_pixels", "tile_pixels"):
            if k not in t:
                raise ValueError(f"tile missing key: {k}")
        vp = t["valid_pixels"]
        tp = t["tile_pixels"]
        if not (_is_int_not_bool(vp) and _is_int_not_bool(tp)):
            raise ValueError("valid_pixels and tile_pixels must be integers")
        vp_int = int(vp)
        tp_int = int(tp)
        if tp_int <= 0 or vp_int < 0 or vp_int > tp_int:
            raise ValueError("invalid valid_pixels or tile_pixels bounds")
        raw_counts = t["counts"]
        if not isinstance(raw_counts, (list, tuple, np.ndarray)) or len(raw_counts) != num_bins:
            raise ValueError("tile counts length must equal B")
        counts_f: list[float] = []
        for c in raw_counts:
            if not _is_real_not_bool(c) or float(c) < 0.0:
                raise ValueError("counts must be nonnegative finite numbers")
            counts_f.append(float(c))
        parsed_tiles.append((counts_f, vp_int, tp_int))

    tile_bmax: list[float | None] = []
    selected_tiles: list[int] = []

    for idx, (counts_f, vp_int, tp_int) in enumerate(parsed_tiles):
        if 2 * vp_int < tp_int:
            tile_bmax.append(None)
            continue
        etas = _compute_etas(counts_f, centres, candidate_splits)
        if not etas:
            tile_bmax.append(None)
            continue
        bmax_val = float(max(etas.values()))
        tile_bmax.append(bmax_val)
        if bmax_val > cutoff:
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

    pooled_counts = [
        float(sum(parsed_tiles[idx][0][b] for idx in selected_tiles))
        for b in range(num_bins)
    ]
    pooled_etas = _compute_etas(pooled_counts, centres, candidate_splits)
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
    best_s = int(min(s for s, val in pooled_etas.items() if val >= eta_max - 1e-12))
    threshold = float(edges[best_s + 1])
    criterion = float(pooled_etas[best_s])

    return {
        "status": "OK",
        "tile_bmax": tile_bmax,
        "selected_tiles": selected_tiles,
        "split_index": best_s,
        "threshold": threshold,
        "criterion": criterion,
    }


def _region(cfg: dict, row: int = 0, col: int = 0, size: int | None = None):
    size = int(cfg["width"]) if size is None else int(size)
    tr = cfg["window_transform"]
    left = tr[2] + col * tr[0]
    top = tr[5] + row * tr[4]
    right = left + size * tr[0]
    bottom = top + size * tr[4]
    return ee.Geometry.Rectangle(
        [left, bottom, right, top],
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


def _parse_histogram(raw, h_min: float = -40.0, h_max: float = 10.0, h_bins: int = 256) -> list[int]:
    counts = [0] * h_bins
    if raw is None or raw == []:
        return counts
    if not isinstance(raw, (list, tuple)):
        raise ValueError("Malformed histogram result")
    step = (h_max - h_min) / h_bins
    seen: set[int] = set()
    for item in raw:
        if not isinstance(item, (list, tuple)) or len(item) != 2:
            raise ValueError("Malformed histogram bin entry")
        left, count = item
        if not (_is_real_not_bool(left) and _is_real_not_bool(count)):
            raise ValueError("Histogram entry values must be finite numbers")
        idx = int(round((float(left) - h_min) * h_bins / (h_max - h_min)))
        if idx < 0 or idx >= h_bins:
            raise ValueError("Histogram bin index out of range")
        expected_left = h_min + idx * step
        if abs(float(left) - expected_left) > 1e-5:
            raise ValueError("Histogram bin edge mismatch")
        if idx in seen:
            raise ValueError("Duplicate histogram bin")
        seen.add(idx)
        c_int = int(round(float(count)))
        if c_int < 0 or abs(float(count) - c_int) > 1e-6:
            raise ValueError("Invalid histogram bin count")
        counts[idx] = c_int
    return counts


def _analyse_date(image, cfg: dict) -> tuple[dict, object]:
    hist_cfg = cfg["histogram"]
    h_min = float(hist_cfg["min"])
    h_max = float(hist_cfg["max"])
    h_bins = int(hist_cfg["bins"])
    tile_size = int(cfg.get("tile_size", 512))
    tile_pixels = tile_size * tile_size
    height = int(cfg["height"])
    width = int(cfg["width"])

    edges = [h_min + i * (h_max - h_min) / h_bins for i in range(h_bins + 1)]
    reducer = (
        ee.Reducer.fixedHistogram(h_min, h_max, h_bins, False)
        .unweighted()
        .combine(ee.Reducer.count().unweighted(), sharedInputs=True)
    )

    tiles_payload: list[dict] = []
    tile_valid_pixels: list[int] = []

    for row in range(0, height, tile_size):
        for col in range(0, width, tile_size):
            geom = _region(cfg, row, col, tile_size)
            res = image.reduceRegion(reducer=reducer, **_reduction_args(cfg, geom)).getInfo()
            valid_px = int(res.get("VV_count") or 0)
            raw_hist = res.get("VV_histogram")
            counts = _parse_histogram(raw_hist, h_min, h_max, h_bins)
            tile_valid_pixels.append(valid_px)
            tiles_payload.append(
                {
                    "counts": counts,
                    "valid_pixels": valid_px,
                    "tile_pixels": tile_pixels,
                }
            )

    bo = bmax_otsu(
        {
            "bin_edges": edges,
            "tiles": tiles_payload,
            "bmax_cutoff": float(cfg["bmax_cutoff"]),
            "threshold_range": [float(cfg["threshold_range"][0]), float(cfg["threshold_range"][1])],
        }
    )

    selected = [int(i) for i in bo["selected_tiles"]]
    pooled_counts = [
        int(sum(tiles_payload[i]["counts"][b] for i in selected))
        for b in range(h_bins)
    ]

    if bo["status"] == "OK" and bo["threshold"] is not None:
        water = image.lt(float(bo["threshold"]))
    else:
        water = image.multiply(0).updateMask(ee.Image(0))

    date_result = {
        "status": str(bo["status"]),
        "tile_valid_pixels": tile_valid_pixels,
        "tile_bmax": [None if v is None else float(v) for v in bo["tile_bmax"]],
        "selected_tiles": selected,
        "split_index": None if bo["split_index"] is None else int(bo["split_index"]),
        "threshold": None if bo["threshold"] is None else float(bo["threshold"]),
        "criterion": None if bo["criterion"] is None else float(bo["criterion"]),
        "pooled_histogram_counts": pooled_counts,
    }
    return date_result, water


def main() -> None:
    cfg = json.loads(Path("task.json").read_text(encoding="utf-8"))
    inputs = rio.get_inputs()
    county = inputs["county_mask"]

    images = {
        date: ee.Image(cfg[date + "_id"]).select("VV").toDouble().updateMask(county)
        for date in ("pre", "post")
    }

    dates: dict[str, dict] = {}
    water: dict[str, object] = {}
    for date in ("pre", "post"):
        dates[date], water[date] = _analyse_date(images[date], cfg)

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

    all_exports_ok = all(
        isinstance(outputs.get(k), dict) and outputs[k].get("status") == "completed"
        for k in ("pre_water", "post_water", "flood")
    )
    top_status = (
        "OK"
        if dates["pre"]["status"] == "OK" and dates["post"]["status"] == "OK" and all_exports_ok
        else "NO_BIMODAL_TILE"
    )

    result = {
        "status": top_status,
        "pre": dates["pre"],
        "post": dates["post"],
        "outputs": outputs,
    }
    Path("result.json").write_text(json.dumps(result, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    main()
