from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import ee
import numpy as np


def _sanitize_for_json(obj: Any) -> Any:
    if obj is None or isinstance(obj, (str, bool)):
        return obj
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        val = float(obj)
        if not math.isfinite(val):
            raise ValueError(f"Non-finite float not allowed in JSON: {val}")
        return val
    if isinstance(obj, dict):
        return {str(k): _sanitize_for_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, np.ndarray)):
        return [_sanitize_for_json(v) for v in obj]
    return obj


def _compute_candidate_etas(
    counts: np.ndarray,
    centers: np.ndarray,
    candidate_splits: list[int],
) -> dict[int, float]:
    c = np.asarray(counts, dtype=np.float64)
    if c.ndim != 1 or c.size != centers.size:
        raise ValueError("Tile counts length does not match number of bins.")
    if np.any(~np.isfinite(c)) or np.any(c < 0.0):
        raise ValueError("Histogram counts must be finite and nonnegative.")

    total_count = float(np.sum(c))
    pos_bins = int(np.count_nonzero(c > 0.0))
    if total_count <= 0.0 or pos_bins < 2 or not candidate_splits:
        return {}

    p = c / total_count
    mu_t = float(np.sum(p * centers))
    sigma_t_sq = float(np.sum(p * ((centers - mu_t) ** 2)))
    if sigma_t_sq <= 0.0:
        return {}

    cum_counts = np.cumsum(c)
    cum_weighted = np.cumsum(c * centers)
    total_weighted = float(cum_weighted[-1])

    etas: dict[int, float] = {}
    for s in candidate_splits:
        n0 = float(cum_counts[s])
        n1 = float(total_count - n0)
        if n0 <= 0.0 or n1 <= 0.0:
            continue
        p0 = n0 / total_count
        p1 = n1 / total_count
        w0 = float(cum_weighted[s])
        w1 = total_weighted - w0
        m0 = w0 / n0
        m1 = w1 / n1
        eta = float((p0 * p1 * ((m0 - m1) ** 2)) / sigma_t_sq)
        etas[int(s)] = eta
    return etas


def bmax_otsu(payload: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(payload, dict):
        raise ValueError("payload must be a dict.")

    bin_edges_raw = payload.get("bin_edges")
    if bin_edges_raw is None or len(bin_edges_raw) < 2:
        raise ValueError("bin_edges must have at least 2 elements (B >= 1).")
    bin_edges = np.asarray(bin_edges_raw, dtype=np.float64)
    if bin_edges.ndim != 1 or np.any(~np.isfinite(bin_edges)):
        raise ValueError("bin_edges must be a 1D sequence of finite numbers.")
    if np.any(np.diff(bin_edges) <= 0.0):
        raise ValueError("bin_edges must be strictly increasing.")

    num_bins = int(bin_edges.size - 1)
    tiles = payload.get("tiles")
    if not isinstance(tiles, (list, tuple)) or len(tiles) == 0:
        raise ValueError("tiles must be a non-empty list.")

    bmax_cutoff = float(payload["bmax_cutoff"])
    if not (math.isfinite(bmax_cutoff) and 0.0 < bmax_cutoff < 1.0):
        raise ValueError("bmax_cutoff must satisfy 0 < bmax_cutoff < 1.")

    threshold_range = payload.get("threshold_range")
    if threshold_range is None or len(threshold_range) != 2:
        raise ValueError("threshold_range must be a 2-element sequence [lo, hi].")
    lo = float(threshold_range[0])
    hi = float(threshold_range[1])
    if not (math.isfinite(lo) and math.isfinite(hi) and lo <= hi):
        raise ValueError("threshold_range must be finite with lo <= hi.")

    centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])
    candidate_splits = [
        int(s)
        for s in range(num_bins - 1)
        if lo <= float(bin_edges[s + 1]) <= hi
    ]

    tile_bmax: list[float | None] = []
    parsed_counts: list[np.ndarray] = []

    for tile in tiles:
        if isinstance(tile["valid_pixels"], bool) or isinstance(tile["tile_pixels"], bool):
            raise ValueError("valid_pixels and tile_pixels must be integers, not bool.")
        valid_pixels = int(tile["valid_pixels"])
        tile_pixels = int(tile["tile_pixels"])
        if tile_pixels <= 0 or valid_pixels < 0 or valid_pixels > tile_pixels:
            raise ValueError("Invalid valid_pixels or tile_pixels in tile.")

        counts_arr = np.asarray(tile["counts"], dtype=np.float64)
        if counts_arr.ndim != 1 or counts_arr.size != num_bins:
            raise ValueError("Malformed tile histogram counts.")
        if np.any(~np.isfinite(counts_arr)) or np.any(counts_arr < 0.0):
            raise ValueError("Tile histogram counts must be finite and nonnegative.")
        parsed_counts.append(counts_arr)

        if 2 * valid_pixels < tile_pixels:
            tile_bmax.append(None)
            continue

        etas = _compute_candidate_etas(counts_arr, centers, candidate_splits)
        if not etas:
            tile_bmax.append(None)
        else:
            tile_bmax.append(float(max(etas.values())))

    selected_tiles = [
        int(idx)
        for idx, bmax_val in enumerate(tile_bmax)
        if bmax_val is not None and bmax_val > bmax_cutoff
    ]

    if not selected_tiles:
        return _sanitize_for_json(
            {
                "status": "NO_BIMODAL_TILE",
                "tile_bmax": tile_bmax,
                "selected_tiles": [],
                "split_index": None,
                "threshold": None,
                "criterion": None,
            }
        )

    pooled_counts = np.zeros(num_bins, dtype=np.float64)
    for idx in selected_tiles:
        pooled_counts += parsed_counts[idx]

    pooled_etas = _compute_candidate_etas(pooled_counts, centers, candidate_splits)
    if not pooled_etas:
        return _sanitize_for_json(
            {
                "status": "NO_BIMODAL_TILE",
                "tile_bmax": tile_bmax,
                "selected_tiles": [],
                "split_index": None,
                "threshold": None,
                "criterion": None,
            }
        )

    eta_max = max(pooled_etas.values())
    best_s: int | None = None
    for s in sorted(pooled_etas.keys()):
        if pooled_etas[s] >= eta_max - 1e-12:
            best_s = int(s)
            break

    assert best_s is not None
    threshold = float(bin_edges[best_s + 1])
    criterion = float(pooled_etas[best_s])

    return _sanitize_for_json(
        {
            "status": "OK",
            "tile_bmax": tile_bmax,
            "selected_tiles": selected_tiles,
            "split_index": int(best_s),
            "threshold": threshold,
            "criterion": criterion,
        }
    )


def _parse_fixed_histogram(raw_hist: Any, num_bins: int) -> list[int]:
    if raw_hist is None or raw_hist == []:
        return [0] * num_bins
    if not isinstance(raw_hist, (list, tuple)) or len(raw_hist) != num_bins:
        raise ValueError(f"Malformed non-empty histogram: expected {num_bins} rows.")
    counts: list[int] = []
    for row in raw_hist:
        if not isinstance(row, (list, tuple)) or len(row) != 2:
            raise ValueError("Malformed histogram row.")
        cnt = float(row[1])
        if not math.isfinite(cnt) or cnt < 0.0:
            raise ValueError("Invalid count in histogram row.")
        rounded = int(round(cnt))
        if abs(cnt - rounded) > 1e-6:
            raise ValueError(f"Expected integer count from unweighted histogram, got {cnt}")
        counts.append(rounded)
    return counts


def _reduce_date_tiles(
    vv_in_county: ee.Image,
    tile_geoms: list[ee.Geometry],
    crs: str,
    window_transform: list[float],
    hist_min: float,
    hist_max: float,
    num_bins: int,
    max_pixels: int,
    tile_scale: int,
) -> tuple[list[int], list[list[int]]]:
    hist_reducer = ee.Reducer.fixedHistogram(hist_min, hist_max, num_bins, False).unweighted()
    count_reducer = ee.Reducer.count().unweighted()

    expr_list = []
    for geom in tile_geoms:
        hist_dict = vv_in_county.reduceRegion(
            reducer=hist_reducer,
            geometry=geom,
            crs=crs,
            crsTransform=window_transform,
            bestEffort=False,
            maxPixels=max_pixels,
            tileScale=tile_scale,
        )
        cnt_dict = vv_in_county.reduceRegion(
            reducer=count_reducer,
            geometry=geom,
            crs=crs,
            crsTransform=window_transform,
            bestEffort=False,
            maxPixels=max_pixels,
            tileScale=tile_scale,
        )
        expr_list.append(
            ee.Dictionary(
                {
                    "hist": hist_dict.get("VV"),
                    "valid_pixels": cnt_dict.get("VV"),
                }
            )
        )

    batch_size = 8
    raw_results: list[Any] = []
    for start in range(0, len(expr_list), batch_size):
        batch_info = ee.List(expr_list[start : start + batch_size]).getInfo()
        if not isinstance(batch_info, list):
            raise RuntimeError("Unexpected batch reduction result from Earth Engine.")
        raw_results.extend(batch_info)

    if len(raw_results) != len(tile_geoms):
        raise RuntimeError("Unexpected reduction result length from Earth Engine.")

    tile_valid_pixels: list[int] = []
    tile_counts: list[list[int]] = []
    for item in raw_results:
        if not isinstance(item, dict):
            raise RuntimeError("Malformed tile reduction dictionary.")
        raw_vp = item.get("valid_pixels")
        vp = 0 if raw_vp is None else int(round(float(raw_vp)))
        counts = _parse_fixed_histogram(item.get("hist"), num_bins)
        tile_valid_pixels.append(vp)
        tile_counts.append(counts)

    return tile_valid_pixels, tile_counts


def main() -> None:
    import runner_io_main

    with open("task.json", "r", encoding="utf-8") as f:
        task = json.load(f)

    inputs = runner_io_main.get_inputs()
    if isinstance(inputs, dict):
        county_mask = inputs["county_mask"]
        jrc_waterclass = inputs["jrc_waterclass"]
        jrc_valid_obs = inputs["jrc_valid_obs"]
    elif isinstance(inputs, (tuple, list)):
        county_mask, jrc_waterclass, jrc_valid_obs = inputs
    else:
        county_mask = getattr(inputs, "county_mask")
        jrc_waterclass = getattr(inputs, "jrc_waterclass")
        jrc_valid_obs = getattr(inputs, "jrc_valid_obs")

    crs: str = task["crs"]
    window_transform: list[float] = task["window_transform"]
    width: int = int(task["width"])
    height: int = int(task["height"])
    tile_size: int = int(task["tile_size"])
    bmax_cutoff: float = float(task["bmax_cutoff"])
    threshold_range: list[float] = [
        float(task["threshold_range"][0]),
        float(task["threshold_range"][1]),
    ]
    max_pixels: int = int(task["max_pixels"])
    tile_scale: int = int(task["tile_scale"])

    hist_cfg = task["histogram"]
    hist_min: float = float(hist_cfg["min"])
    hist_max: float = float(hist_cfg["max"])
    num_bins: int = int(hist_cfg["bins"])

    bin_edges = [
        hist_min + i * ((hist_max - hist_min) / num_bins)
        for i in range(num_bins + 1)
    ]

    a, b, c, d, e, f_off = [float(x) for x in window_transform]
    if b != 0.0 or d != 0.0:
        raise ValueError("Expected axis-aligned window_transform.")

    num_tile_rows = height // tile_size
    num_tile_cols = width // tile_size
    tile_pixels = tile_size * tile_size

    tile_geoms: list[ee.Geometry] = []
    proj = ee.Projection(crs)
    for i in range(num_tile_rows):
        r0 = i * tile_size
        r1 = (i + 1) * tile_size
        y0 = f_off + r0 * e
        y1 = f_off + r1 * e
        ymin = min(y0, y1)
        ymax = max(y0, y1)
        for j in range(num_tile_cols):
            c0 = j * tile_size
            c1 = (j + 1) * tile_size
            x0 = c + c0 * a
            x1 = c + c1 * a
            xmin = min(x0, x1)
            xmax = max(x0, x1)
            rect = ee.Geometry.Rectangle(
                [xmin, ymin, xmax, ymax],
                proj=proj,
                geodesic=False,
            )
            tile_geoms.append(rect)

    county_valid = county_mask.mask().And(county_mask.unmask(0).eq(1))

    pre_vv_raw = ee.Image(task["pre_id"]).select(["VV"])
    post_vv_raw = ee.Image(task["post_id"]).select(["VV"])

    pre_vv_county = pre_vv_raw.updateMask(county_valid)
    post_vv_county = post_vv_raw.updateMask(county_valid)

    pre_valid_pixels, pre_tile_counts = _reduce_date_tiles(
        vv_in_county=pre_vv_county,
        tile_geoms=tile_geoms,
        crs=crs,
        window_transform=window_transform,
        hist_min=hist_min,
        hist_max=hist_max,
        num_bins=num_bins,
        max_pixels=max_pixels,
        tile_scale=tile_scale,
    )
    post_valid_pixels, post_tile_counts = _reduce_date_tiles(
        vv_in_county=post_vv_county,
        tile_geoms=tile_geoms,
        crs=crs,
        window_transform=window_transform,
        hist_min=hist_min,
        hist_max=hist_max,
        num_bins=num_bins,
        max_pixels=max_pixels,
        tile_scale=tile_scale,
    )

    pre_payload = {
        "bin_edges": bin_edges,
        "tiles": [
            {
                "counts": pre_tile_counts[idx],
                "valid_pixels": pre_valid_pixels[idx],
                "tile_pixels": tile_pixels,
            }
            for idx in range(len(tile_geoms))
        ],
        "bmax_cutoff": bmax_cutoff,
        "threshold_range": threshold_range,
    }
    post_payload = {
        "bin_edges": bin_edges,
        "tiles": [
            {
                "counts": post_tile_counts[idx],
                "valid_pixels": post_valid_pixels[idx],
                "tile_pixels": tile_pixels,
            }
            for idx in range(len(tile_geoms))
        ],
        "bmax_cutoff": bmax_cutoff,
        "threshold_range": threshold_range,
    }

    pre_bo = bmax_otsu(pre_payload)
    post_bo = bmax_otsu(post_payload)

    pre_pooled = [0] * num_bins
    for idx in pre_bo["selected_tiles"]:
        for b_idx in range(num_bins):
            pre_pooled[b_idx] += int(pre_tile_counts[idx][b_idx])

    post_pooled = [0] * num_bins
    for idx in post_bo["selected_tiles"]:
        for b_idx in range(num_bins):
            post_pooled[b_idx] += int(post_tile_counts[idx][b_idx])

    wc_mask = jrc_waterclass.mask()
    wc_unmasked = jrc_waterclass.unmask(0)
    wc_in_123 = wc_mask.And(
        wc_unmasked.eq(1).Or(wc_unmasked.eq(2)).Or(wc_unmasked.eq(3))
    )
    vo_pos = jrc_valid_obs.mask().And(jrc_valid_obs.unmask(0).gt(0))
    jrc_known = wc_in_123.Or(wc_mask.Not().And(vo_pos))
    permanent_water = wc_mask.And(wc_unmasked.eq(3))

    pre_valid_mask = county_valid.And(pre_vv_raw.mask())
    post_valid_mask = county_valid.And(post_vv_raw.mask())

    fully_masked_img = ee.Image.constant(0).updateMask(ee.Image.constant(0)).toUint8()

    if pre_bo["status"] == "OK":
        pre_water_unmasked = pre_vv_raw.unmask(0).lt(float(pre_bo["threshold"]))
        pre_water_img = pre_water_unmasked.updateMask(pre_valid_mask).toUint8()
    else:
        pre_water_unmasked = None
        pre_water_img = fully_masked_img

    if post_bo["status"] == "OK":
        post_water_unmasked = post_vv_raw.unmask(0).lt(float(post_bo["threshold"]))
        post_water_img = post_water_unmasked.updateMask(post_valid_mask).toUint8()
    else:
        post_water_unmasked = None
        post_water_img = fully_masked_img

    if pre_bo["status"] == "OK" and post_bo["status"] == "OK":
        assert pre_water_unmasked is not None and post_water_unmasked is not None
        flood_valid_mask = pre_valid_mask.And(post_valid_mask).And(jrc_known)
        flood_unmasked = (
            post_water_unmasked.And(pre_water_unmasked.Not()).And(permanent_water.Not())
        )
        flood_img = flood_unmasked.updateMask(flood_valid_mask).toUint8()
    else:
        flood_img = fully_masked_img

    outputs: dict[str, Any] = {
        "pre_water": runner_io_main.save_raster(pre_water_img, "pre_water"),
        "post_water": runner_io_main.save_raster(post_water_img, "post_water"),
        "flood": runner_io_main.save_raster(flood_img, "flood"),
    }

    overall_status = (
        "OK"
        if (pre_bo["status"] == "OK" and post_bo["status"] == "OK")
        else "NO_BIMODAL_TILE"
    )

    result_obj = _sanitize_for_json(
        {
            "status": overall_status,
            "pre": {
                "status": pre_bo["status"],
                "tile_valid_pixels": [int(v) for v in pre_valid_pixels],
                "tile_bmax": pre_bo["tile_bmax"],
                "selected_tiles": pre_bo["selected_tiles"],
                "split_index": pre_bo["split_index"],
                "threshold": pre_bo["threshold"],
                "criterion": pre_bo["criterion"],
                "pooled_histogram_counts": [int(c) for c in pre_pooled],
            },
            "post": {
                "status": post_bo["status"],
                "tile_valid_pixels": [int(v) for v in post_valid_pixels],
                "tile_bmax": post_bo["tile_bmax"],
                "selected_tiles": post_bo["selected_tiles"],
                "split_index": post_bo["split_index"],
                "threshold": post_bo["threshold"],
                "criterion": post_bo["criterion"],
                "pooled_histogram_counts": [int(c) for c in post_pooled],
            },
            "outputs": outputs,
        }
    )

    Path("result.json").write_text(
        json.dumps(result_obj, indent=2, allow_nan=False),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
