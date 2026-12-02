from __future__ import annotations

import json
import math
from pathlib import Path
import ee
import runner_io_s24 as rio


def _validate_bmax_otsu_payload(payload: dict) -> tuple[list[float], list[dict], float, float, float]:
    if not isinstance(payload, dict):
        raise ValueError("payload must be a dict")
    if "bin_edges" not in payload or "tiles" not in payload or "bmax_cutoff" not in payload or "threshold_range" not in payload:
        raise ValueError("missing required keys in payload")

    raw_edges = payload["bin_edges"]
    if not isinstance(raw_edges, (list, tuple)) or len(raw_edges) < 2:
        raise ValueError("bin_edges must have length >= 2")
    edges = []
    for e in raw_edges:
        if isinstance(e, bool) or not isinstance(e, (int, float)) or not math.isfinite(float(e)):
            raise ValueError("bin_edges must be finite numbers")
        edges.append(float(e))
    for i in range(len(edges) - 1):
        if not (edges[i] < edges[i + 1]):
            raise ValueError("bin_edges must be strictly increasing")

    B = len(edges) - 1

    raw_tiles = payload["tiles"]
    if not isinstance(raw_tiles, (list, tuple)) or len(raw_tiles) == 0:
        raise ValueError("tiles must be a non-empty list")

    tiles = []
    for t in raw_tiles:
        if not isinstance(t, dict):
            raise ValueError("each tile must be a dict")
        if "counts" not in t or "valid_pixels" not in t or "tile_pixels" not in t:
            raise ValueError("tile missing required keys")
        vp = t["valid_pixels"]
        tp = t["tile_pixels"]
        if isinstance(vp, bool) or not isinstance(vp, int):
            raise ValueError("valid_pixels must be an int")
        if isinstance(tp, bool) or not isinstance(tp, int):
            raise ValueError("tile_pixels must be an int")
        if tp <= 0 or vp < 0 or vp > tp:
            raise ValueError("invalid valid_pixels or tile_pixels")

        raw_counts = t["counts"]
        if not isinstance(raw_counts, (list, tuple)) or len(raw_counts) != B:
            raise ValueError("tile counts length must equal B")
        counts = []
        for c in raw_counts:
            if isinstance(c, bool) or not isinstance(c, (int, float)) or not math.isfinite(float(c)) or float(c) < 0.0:
                raise ValueError("counts must be nonnegative finite numbers")
            counts.append(float(c))
        tiles.append({
            "counts": counts,
            "valid_pixels": int(vp),
            "tile_pixels": int(tp),
        })

    cutoff = payload["bmax_cutoff"]
    if isinstance(cutoff, bool) or not isinstance(cutoff, (int, float)) or not math.isfinite(float(cutoff)):
        raise ValueError("bmax_cutoff must be a finite number")
    cutoff = float(cutoff)
    if not (0.0 < cutoff < 1.0):
        raise ValueError("bmax_cutoff must satisfy 0 < bmax_cutoff < 1")

    tr = payload["threshold_range"]
    if not isinstance(tr, (list, tuple)) or len(tr) != 2:
        raise ValueError("threshold_range must be [lo, hi]")
    lo, hi = tr[0], tr[1]
    if isinstance(lo, bool) or isinstance(hi, bool) or not isinstance(lo, (int, float)) or not isinstance(hi, (int, float)):
        raise ValueError("threshold_range bounds must be numbers")
    lo, hi = float(lo), float(hi)
    if not (math.isfinite(lo) and math.isfinite(hi)) or lo > hi:
        raise ValueError("threshold_range must be finite with lo <= hi")

    return edges, tiles, cutoff, lo, hi


def _compute_etas(counts: list[float], edges: list[float], candidate_splits: list[int]) -> dict[int, float] | None:
    B = len(counts)
    if B < 2:
        return None
    pos_bins = sum(1 for c in counts if c > 0.0)
    total = math.fsum(counts)
    if total <= 0.0 or pos_bins < 2:
        return None

    centres = [(edges[i] + edges[i + 1]) * 0.5 for i in range(B)]
    mean_total = math.fsum(counts[i] * centres[i] for i in range(B)) / total
    var_total = math.fsum(counts[i] * ((centres[i] - mean_total) ** 2) for i in range(B)) / total
    if var_total <= 0.0:
        return None

    prefix_count = [0.0] * B
    prefix_wx = [0.0] * B
    acc_c = 0.0
    acc_wx = 0.0
    for i in range(B):
        acc_c += counts[i]
        acc_wx += counts[i] * centres[i]
        prefix_count[i] = acc_c
        prefix_wx[i] = acc_wx

    total_wx = prefix_wx[-1]
    etas: dict[int, float] = {}
    for s in candidate_splits:
        w0 = prefix_count[s]
        w1 = total - w0
        if w0 <= 0.0 or w1 <= 0.0:
            continue
        p0 = w0 / total
        p1 = w1 / total
        m0 = prefix_wx[s] / w0
        m1 = (total_wx - prefix_wx[s]) / w1
        eta = (p0 * p1 * ((m0 - m1) ** 2)) / var_total
        etas[s] = float(eta)

    if not etas:
        return None
    return etas


def bmax_otsu(payload: dict) -> dict:
    edges, tiles, cutoff, lo, hi = _validate_bmax_otsu_payload(payload)
    B = len(edges) - 1
    candidate_splits = [s for s in range(B - 1) if lo <= edges[s + 1] <= hi]

    tile_bmax: list[float | None] = []
    selected_tiles: list[int] = []

    for idx, t in enumerate(tiles):
        if 2 * t["valid_pixels"] < t["tile_pixels"]:
            tile_bmax.append(None)
            continue
        etas = _compute_etas(t["counts"], edges, candidate_splits)
        if etas is None:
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

    pooled = [0.0] * B
    for idx in selected_tiles:
        t_counts = tiles[idx]["counts"]
        for b in range(B):
            pooled[b] += t_counts[b]

    pooled_etas = _compute_etas(pooled, edges, candidate_splits)
    if pooled_etas is None:
        return {
            "status": "NO_BIMODAL_TILE",
            "tile_bmax": tile_bmax,
            "selected_tiles": [],
            "split_index": None,
            "threshold": None,
            "criterion": None,
        }

    eta_max = max(pooled_etas.values())
    chosen_s = None
    for s in sorted(pooled_etas.keys()):
        if pooled_etas[s] >= eta_max - 1e-12:
            chosen_s = int(s)
            break

    return {
        "status": "OK",
        "tile_bmax": tile_bmax,
        "selected_tiles": [int(i) for i in selected_tiles],
        "split_index": int(chosen_s),
        "threshold": float(edges[chosen_s + 1]),
        "criterion": float(pooled_etas[chosen_s]),
    }


def _region(cfg: dict, row: int = 0, col: int = 0, size: int | None = None):
    size = int(cfg["width"]) if size is None else int(size)
    tr = cfg["window_transform"]
    left = tr[2] + col * tr[0]
    top = tr[5] + row * tr[4]
    right = left + size * tr[0]
    bottom = top + size * tr[4]
    x_min, x_max = (left, right) if left < right else (right, left)
    y_min, y_max = (bottom, top) if bottom < top else (top, bottom)
    return ee.Geometry.Rectangle(
        [x_min, y_min, x_max, y_max],
        proj=ee.Projection(cfg["crs"]),
        geodesic=False,
    )


def _reduction_args(cfg: dict, geometry):
    return {
        "geometry": geometry,
        "crs": cfg["crs"],
        "crsTransform": cfg["window_transform"],
        "maxPixels": int(cfg.get("max_pixels", 100000000)),
        "tileScale": int(cfg.get("tile_scale", 4)),
        "bestEffort": False,
    }


def _parse_histogram(raw, h_min: float, h_max: float, bins: int) -> list[int]:
    counts = [0] * bins
    if raw is None:
        return counts
    if not isinstance(raw, list):
        raise ValueError("malformed histogram: not a list")
    step = (h_max - h_min) / bins
    for entry in raw:
        if not isinstance(entry, (list, tuple)) or len(entry) != 2:
            raise ValueError("malformed histogram entry")
        left, cnt = entry[0], entry[1]
        if left is None or cnt is None:
            raise ValueError("malformed histogram entry values")
        idx_float = (float(left) - h_min) / step
        idx = int(round(idx_float))
        if abs(idx_float - idx) > 1e-4 or idx < 0 or idx >= bins:
            raise ValueError(f"histogram bin edge mismatch: {left}")
        c_int = int(round(float(cnt)))
        if abs(float(cnt) - c_int) > 1e-6 or c_int < 0:
            raise ValueError(f"invalid histogram count: {cnt}")
        counts[idx] = int(c_int)
    return counts


def _analyse_date(image, cfg: dict):
    h_cfg = cfg.get("histogram", {"min": -40, "max": 10, "bins": 256})
    h_min = float(h_cfg.get("min", -40))
    h_max = float(h_cfg.get("max", 10))
    bins = int(h_cfg.get("bins", 256))
    tile_size = int(cfg.get("tile_size", 512))
    tile_pixels = tile_size * tile_size
    height = int(cfg["height"])
    width = int(cfg["width"])

    edges = [h_min + i * (h_max - h_min) / bins for i in range(bins + 1)]

    comb_reducer = ee.Reducer.fixedHistogram(-40, 10, 256, False).unweighted().combine(
        ee.Reducer.count().unweighted(), sharedInputs=True
    )

    tiles_payload = []
    tile_valid_pixels = []

    n_rows = height // tile_size
    n_cols = width // tile_size

    for i in range(n_rows):
        row = i * tile_size
        row_tasks = [
            image.reduceRegion(
                reducer=comb_reducer,
                **_reduction_args(cfg, _region(cfg, row, j * tile_size, tile_size)),
            )
            for j in range(n_cols)
        ]
        row_results = ee.List(row_tasks).getInfo()
        for info in row_results:
            info = info or {}
            raw_hist = info.get("VV_histogram")
            if raw_hist is None and "VV" in info:
                raw_hist = info.get("VV")
            raw_cnt = info.get("VV_count")
            valid_px = int(round(float(raw_cnt))) if raw_cnt is not None else 0
            counts = _parse_histogram(raw_hist, h_min, h_max, bins)
            tile_valid_pixels.append(int(valid_px))
            tiles_payload.append({
                "counts": counts,
                "valid_pixels": int(valid_px),
                "tile_pixels": int(tile_pixels),
            })

    payload = {
        "bin_edges": edges,
        "tiles": tiles_payload,
        "bmax_cutoff": float(cfg.get("bmax_cutoff", 0.65)),
        "threshold_range": [float(cfg["threshold_range"][0]), float(cfg["threshold_range"][1])],
    }
    bo_res = bmax_otsu(payload)

    selected = [int(idx) for idx in bo_res["selected_tiles"]]
    pooled_counts = [0] * bins
    for idx in selected:
        t_c = tiles_payload[idx]["counts"]
        for b in range(bins):
            pooled_counts[b] += int(t_c[b])

    status = str(bo_res["status"])
    threshold = float(bo_res["threshold"]) if bo_res["threshold"] is not None else None
    split_index = int(bo_res["split_index"]) if bo_res["split_index"] is not None else None
    criterion = float(bo_res["criterion"]) if bo_res["criterion"] is not None else None
    tile_bmax = [float(x) if x is not None else None for x in bo_res["tile_bmax"]]

    if status == "OK" and threshold is not None:
        water = image.lt(threshold)
    else:
        water = image.multiply(0).updateMask(ee.Image(0))

    date_dict = {
        "status": status,
        "tile_valid_pixels": [int(v) for v in tile_valid_pixels],
        "tile_bmax": tile_bmax,
        "selected_tiles": selected,
        "split_index": split_index,
        "threshold": threshold,
        "criterion": criterion,
        "pooled_histogram_counts": [int(c) for c in pooled_counts],
    }
    return date_dict, water


def main():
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
        dates[date], water[date] = _analyse_date(images[date], cfg)

    wc, obs = inputs["jrc_waterclass"], inputs["jrc_valid_obs"]
    known = (
        wc.eq(1).Or(wc.eq(2)).Or(wc.eq(3)).unmask(0)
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
        isinstance(r, dict) and r.get("status") == "completed"
        for r in outputs.values()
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
