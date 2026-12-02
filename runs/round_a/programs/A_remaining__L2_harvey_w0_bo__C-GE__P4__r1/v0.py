import json
import math
from typing import Any, Dict, List, Optional

import ee
import numpy as np


def _to_py_scalar(val: Any) -> Any:
    if val is None:
        return None
    if isinstance(val, bool):
        return bool(val)
    if isinstance(val, (int, np.integer)):
        return int(val)
    if isinstance(val, (float, np.floating)):
        fval = float(val)
        if not math.isfinite(fval):
            raise ValueError("Non-finite float encountered")
        return fval
    if isinstance(val, (list, tuple, np.ndarray)):
        return [_to_py_scalar(x) for x in val]
    if isinstance(val, dict):
        return {str(k): _to_py_scalar(v) for k, v in val.items()}
    return val


def _compute_candidate_etas(
    counts: List[float],
    centres: List[float],
    candidate_splits: List[int],
) -> Dict[int, float]:
    b_len = len(counts)
    pos_bins = sum(1 for c in counts if c > 0.0)
    total_count = float(sum(counts))
    if total_count <= 0.0 or pos_bins < 2:
        return {}

    m_t = sum(counts[i] * centres[i] for i in range(b_len)) / total_count
    sigma_t_sq = (
        sum(counts[i] * ((centres[i] - m_t) ** 2) for i in range(b_len))
        / total_count
    )
    if sigma_t_sq <= 0.0:
        return {}

    etas: Dict[int, float] = {}
    for s in candidate_splits:
        w0 = float(sum(counts[: s + 1]))
        w1 = float(sum(counts[s + 1 :]))
        if w0 <= 0.0 or w1 <= 0.0:
            continue
        p0 = w0 / total_count
        p1 = w1 / total_count
        m0 = sum(counts[i] * centres[i] for i in range(s + 1)) / w0
        m1 = sum(counts[i] * centres[i] for i in range(s + 1, b_len)) / w1
        eta_s = (p0 * p1 * ((m0 - m1) ** 2)) / sigma_t_sq
        etas[int(s)] = float(eta_s)
    return etas


def bmax_otsu(payload: Dict[str, Any]) -> Dict[str, Any]:
    if not isinstance(payload, dict):
        raise ValueError("payload must be a dict")

    raw_edges = payload.get("bin_edges")
    if raw_edges is None or len(raw_edges) < 2:
        raise ValueError("bin_edges must have at least 2 elements (B >= 1)")
    edges = [float(x) for x in raw_edges]
    if any(not math.isfinite(x) for x in edges):
        raise ValueError("bin_edges must be finite")
    for i in range(len(edges) - 1):
        if not (edges[i] < edges[i + 1]):
            raise ValueError("bin_edges must be strictly increasing")
    b_len = len(edges) - 1

    raw_tiles = payload.get("tiles")
    if not raw_tiles or len(raw_tiles) == 0:
        raise ValueError("tiles must be a non-empty list")

    cutoff_raw = payload.get("bmax_cutoff")
    if cutoff_raw is None or isinstance(cutoff_raw, bool):
        raise ValueError("bmax_cutoff must be a number")
    bmax_cutoff = float(cutoff_raw)
    if not math.isfinite(bmax_cutoff) or not (0.0 < bmax_cutoff < 1.0):
        raise ValueError("bmax_cutoff must satisfy 0 < bmax_cutoff < 1")

    thr_range = payload.get("threshold_range")
    if thr_range is None or len(thr_range) != 2:
        raise ValueError("threshold_range must have 2 elements [lo, hi]")
    lo = float(thr_range[0])
    hi = float(thr_range[1])
    if not (math.isfinite(lo) and math.isfinite(hi)) or lo > hi:
        raise ValueError("threshold_range must be finite with lo <= hi")

    centres = [0.5 * (edges[i] + edges[i + 1]) for i in range(b_len)]
    candidate_splits = [
        s for s in range(b_len - 1) if lo <= edges[s + 1] <= hi
    ]

    tile_bmax: List[Optional[float]] = []
    selected_tiles: List[int] = []
    validated_counts: List[List[float]] = []

    for idx, tile in enumerate(raw_tiles):
        if not isinstance(tile, dict):
            raise ValueError("Each tile must be a dict")
        vp_raw = tile.get("valid_pixels")
        tp_raw = tile.get("tile_pixels")
        if (
            isinstance(vp_raw, bool)
            or isinstance(tp_raw, bool)
            or not isinstance(vp_raw, (int, np.integer))
            or not isinstance(tp_raw, (int, np.integer))
        ):
            raise ValueError("valid_pixels and tile_pixels must be integers")
        vp = int(vp_raw)
        tp = int(tp_raw)
        if tp <= 0 or vp < 0 or vp > tp:
            raise ValueError("Require 0 <= valid_pixels <= tile_pixels and tile_pixels > 0")

        raw_counts = tile.get("counts")
        if raw_counts is None or len(raw_counts) != b_len:
            raise ValueError("Tile counts must have length B")
        counts = [float(c) for c in raw_counts]
        if any((not math.isfinite(c)) or c < 0.0 for c in counts):
            raise ValueError("Tile counts must be nonnegative finite numbers")
        validated_counts.append(counts)

        if 2 * vp < tp:
            tile_bmax.append(None)
        else:
            etas = _compute_candidate_etas(counts, centres, candidate_splits)
            if not etas:
                tile_bmax.append(None)
            else:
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

    pooled_counts = [
        float(sum(validated_counts[i][b] for i in selected_tiles))
        for b in range(b_len)
    ]
    pooled_etas = _compute_candidate_etas(
        pooled_counts, centres, candidate_splits
    )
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
    best_s = min(
        s for s, val in pooled_etas.items() if val >= eta_max - 1e-12
    )
    return {
        "status": "OK",
        "tile_bmax": tile_bmax,
        "selected_tiles": [int(i) for i in selected_tiles],
        "split_index": int(best_s),
        "threshold": float(edges[best_s + 1]),
        "criterion": float(pooled_etas[best_s]),
    }


def _evaluate_tile_reductions(
    image: ee.Image,
    geoms: List[ee.Geometry],
    reducer: ee.Reducer,
    crs: str,
    crs_transform: List[float],
    max_pixels: int,
    tile_scale: int,
) -> List[Dict[str, Any]]:
    exprs = [
        image.reduceRegion(
            reducer=reducer,
            geometry=g,
            crs=crs,
            crsTransform=crs_transform,
            maxPixels=max_pixels,
            tileScale=tile_scale,
            bestEffort=False,
        )
        for g in geoms
    ]
    results: List[Dict[str, Any]] = []
    batch_size = 4
    for k in range(0, len(exprs), batch_size):
        batch = exprs[k : k + batch_size]
        try:
            batch_info = ee.List(batch).getInfo()
            results.extend(batch_info)
        except Exception:
            for item_expr in batch:
                results.append(item_expr.getInfo())
    return results


def _parse_tile_reduction(
    red_dict: Optional[Dict[str, Any]],
    hist_bins: int,
    tile_pixels: int,
) -> Dict[str, Any]:
    if not isinstance(red_dict, dict):
        raise ValueError("Reduction result must be a dictionary")

    vp_raw = red_dict.get("VV_count")
    if vp_raw is None:
        valid_pixels = 0
    else:
        valid_pixels = int(round(float(vp_raw)))

    hist_raw = red_dict.get("VV_histogram")
    if hist_raw is None or (isinstance(hist_raw, list) and len(hist_raw) == 0):
        counts = [0] * hist_bins
    else:
        if not isinstance(hist_raw, list) or len(hist_raw) != hist_bins:
            raise ValueError(
                f"Malformed non-empty histogram: expected {hist_bins} bins"
            )
        counts = []
        for row in hist_raw:
            if not isinstance(row, (list, tuple)) or len(row) != 2:
                raise ValueError("Malformed histogram bin entry")
            c_val = float(row[1])
            if not math.isfinite(c_val) or c_val < 0.0:
                raise ValueError("Invalid histogram bin count")
            counts.append(int(round(c_val)))

    return {
        "counts": counts,
        "valid_pixels": int(valid_pixels),
        "tile_pixels": int(tile_pixels),
    }


def main() -> None:
    import runner_io_main

    with open("task.json", "r", encoding="utf-8") as f:
        task = json.load(f)

    inputs = runner_io_main.get_inputs()
    if isinstance(inputs, dict):
        county_mask = inputs["county_mask"]
        jrc_waterclass = inputs["jrc_waterclass"]
        jrc_valid_obs = inputs["jrc_valid_obs"]
    else:
        county_mask, jrc_waterclass, jrc_valid_obs = inputs

    crs: str = str(task["crs"])
    wt: List[float] = [float(x) for x in task["window_transform"]]
    width: int = int(task["width"])
    height: int = int(task["height"])
    tile_size: int = int(task["tile_size"])
    max_pixels: int = int(task["max_pixels"])
    tile_scale: int = int(task["tile_scale"])
    bmax_cutoff: float = float(task["bmax_cutoff"])
    threshold_range: List[float] = [
        float(task["threshold_range"][0]),
        float(task["threshold_range"][1]),
    ]

    hist_cfg = task["histogram"]
    hist_min: float = float(hist_cfg["min"])
    hist_max: float = float(hist_cfg["max"])
    hist_bins: int = int(hist_cfg["bins"])

    bin_edges: List[float] = [
        hist_min + i * ((hist_max - hist_min) / hist_bins)
        for i in range(hist_bins + 1)
    ]

    n_rows = height // tile_size
    n_cols = width // tile_size
    tile_pixels = tile_size * tile_size

    proj = ee.Projection(crs)
    a, b, c, d, e, f_off = wt
    geoms: List[ee.Geometry] = []
    for i in range(n_rows):
        for j in range(n_cols):
            r0 = i * tile_size
            r1 = (i + 1) * tile_size
            c0 = j * tile_size
            c1 = (j + 1) * tile_size
            x0 = c + c0 * a
            x1 = c + c1 * a
            y0 = f_off + r0 * e
            y1 = f_off + r1 * e
            xmin, xmax = min(x0, x1), max(x0, x1)
            ymin, ymax = min(y0, y1), max(y0, y1)
            geoms.append(
                ee.Geometry.Rectangle(
                    [xmin, ymin, xmax, ymax], proj=proj, geodesic=False
                )
            )

    pre_vv = ee.Image(task["pre_id"]).select("VV")
    post_vv = ee.Image(task["post_id"]).select("VV")

    pre_vv_county = pre_vv.updateMask(county_mask)
    post_vv_county = post_vv.updateMask(county_mask)

    combined_reducer = (
        ee.Reducer.fixedHistogram(hist_min, hist_max, hist_bins, False)
        .unweighted()
        .combine(ee.Reducer.count().unweighted(), sharedInputs=True)
    )

    pre_raw_list = _evaluate_tile_reductions(
        pre_vv_county, geoms, combined_reducer, crs, wt, max_pixels, tile_scale
    )
    post_raw_list = _evaluate_tile_reductions(
        post_vv_county, geoms, combined_reducer, crs, wt, max_pixels, tile_scale
    )

    pre_tiles = [
        _parse_tile_reduction(item, hist_bins, tile_pixels)
        for item in pre_raw_list
    ]
    post_tiles = [
        _parse_tile_reduction(item, hist_bins, tile_pixels)
        for item in post_raw_list
    ]

    pre_payload = {
        "bin_edges": bin_edges,
        "tiles": pre_tiles,
        "bmax_cutoff": bmax_cutoff,
        "threshold_range": threshold_range,
    }
    post_payload = {
        "bin_edges": bin_edges,
        "tiles": post_tiles,
        "bmax_cutoff": bmax_cutoff,
        "threshold_range": threshold_range,
    }

    pre_bo = bmax_otsu(pre_payload)
    post_bo = bmax_otsu(post_payload)

    def _build_date_section(
        tiles_list: List[Dict[str, Any]], bo_res: Dict[str, Any]
    ) -> Dict[str, Any]:
        sel = [int(i) for i in bo_res["selected_tiles"]]
        if sel:
            pooled = [
                int(sum(int(tiles_list[i]["counts"][b]) for i in sel))
                for b in range(hist_bins)
            ]
        else:
            pooled = [0] * hist_bins
        return {
            "status": str(bo_res["status"]),
            "tile_valid_pixels": [int(t["valid_pixels"]) for t in tiles_list],
            "tile_bmax": [
                None if v is None else float(v) for v in bo_res["tile_bmax"]
            ],
            "selected_tiles": sel,
            "split_index": (
                None
                if bo_res["split_index"] is None
                else int(bo_res["split_index"])
            ),
            "threshold": (
                None
                if bo_res["threshold"] is None
                else float(bo_res["threshold"])
            ),
            "criterion": (
                None
                if bo_res["criterion"] is None
                else float(bo_res["criterion"])
            ),
            "pooled_histogram_counts": pooled,
        }

    pre_section = _build_date_section(pre_tiles, pre_bo)
    post_section = _build_date_section(post_tiles, post_bo)

    wc_mask = jrc_waterclass.mask()
    wc_unmasked = jrc_waterclass.unmask(0)
    wc_in_123 = wc_mask.gt(0).And(
        wc_unmasked.eq(1).Or(wc_unmasked.eq(2)).Or(wc_unmasked.eq(3))
    )
    vo_pos = jrc_valid_obs.mask().gt(0).And(jrc_valid_obs.unmask(0).gt(0))
    jrc_known = wc_in_123.Or(wc_mask.eq(0).And(vo_pos))
    permanent_water = wc_mask.gt(0).And(wc_unmasked.eq(3))

    empty_masked = (
        ee.Image.constant(0).updateMask(ee.Image.constant(0)).uint8()
    )

    if pre_section["status"] == "OK" and pre_section["threshold"] is not None:
        pre_water_img = (
            pre_vv.lt(float(pre_section["threshold"]))
            .updateMask(county_mask)
            .updateMask(pre_vv.mask())
            .uint8()
        )
    else:
        pre_water_img = empty_masked

    if post_section["status"] == "OK" and post_section["threshold"] is not None:
        post_water_img = (
            post_vv.lt(float(post_section["threshold"]))
            .updateMask(county_mask)
            .updateMask(post_vv.mask())
            .uint8()
        )
    else:
        post_water_img = empty_masked

    if (
        pre_section["status"] == "OK"
        and post_section["status"] == "OK"
        and pre_section["threshold"] is not None
        and post_section["threshold"] is not None
    ):
        flood_img = (
            post_water_img.And(pre_water_img.Not())
            .And(permanent_water.Not())
            .updateMask(county_mask)
            .updateMask(pre_vv.mask())
            .updateMask(post_vv.mask())
            .updateMask(jrc_known)
            .uint8()
        )
    else:
        flood_img = empty_masked

    pre_receipt = runner_io_main.save_raster(pre_water_img, "pre_water")
    post_receipt = runner_io_main.save_raster(post_water_img, "post_water")
    flood_receipt = runner_io_main.save_raster(flood_img, "flood")

    outputs_dict = {
        "pre_water": pre_receipt,
        "post_water": post_receipt,
        "flood": flood_receipt,
    }

    for name, rec in outputs_dict.items():
        if rec is None:
            raise RuntimeError(f"Export receipt for {name} is None")
        if isinstance(rec, dict):
            if rec.get("ok") is False or rec.get("status") in (
                "FAILED",
                "ERROR",
            ):
                raise RuntimeError(f"Export failed for {name}: {rec}")

    overall_status = (
        "OK"
        if (
            pre_section["status"] == "OK" and post_section["status"] == "OK"
        )
        else "NO_BIMODAL_TILE"
    )

    result = _to_py_scalar(
        {
            "status": overall_status,
            "pre": pre_section,
            "post": post_section,
            "outputs": outputs_dict,
        }
    )

    with open("result.json", "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2, allow_nan=False)


if __name__ == "__main__":
    main()
