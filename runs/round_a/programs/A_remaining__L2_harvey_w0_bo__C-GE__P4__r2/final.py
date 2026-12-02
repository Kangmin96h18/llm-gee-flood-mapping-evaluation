from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import ee
import numpy as np
import runner_io_main


def _is_int_like(val: Any) -> bool:
    return isinstance(val, (int, np.integer)) and not isinstance(val, bool)


def _is_num_like(val: Any) -> bool:
    return isinstance(val, (int, float, np.number)) and not isinstance(val, bool)


def bmax_otsu(payload: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(payload, dict):
        raise ValueError("payload must be a dict")

    for req_key in ("bin_edges", "tiles", "bmax_cutoff", "threshold_range"):
        if req_key not in payload:
            raise ValueError(f"Missing required key: {req_key}")

    raw_edges = payload["bin_edges"]
    if not isinstance(raw_edges, (list, tuple, np.ndarray)) or len(raw_edges) < 2:
        raise ValueError("bin_edges must have at least 2 elements (B >= 1)")

    bin_edges: list[float] = []
    for e in raw_edges:
        if not _is_num_like(e) or not math.isfinite(float(e)):
            raise ValueError("bin_edges must contain finite numbers")
        bin_edges.append(float(e))

    num_bins = len(bin_edges) - 1
    for i in range(num_bins):
        if not (bin_edges[i] < bin_edges[i + 1]):
            raise ValueError("bin_edges must be strictly increasing")

    raw_cutoff = payload["bmax_cutoff"]
    if not _is_num_like(raw_cutoff) or not math.isfinite(float(raw_cutoff)):
        raise ValueError("bmax_cutoff must be a finite number")
    bmax_cutoff = float(raw_cutoff)
    if not (0.0 < bmax_cutoff < 1.0):
        raise ValueError("bmax_cutoff must satisfy 0 < bmax_cutoff < 1")

    raw_range = payload["threshold_range"]
    if not isinstance(raw_range, (list, tuple, np.ndarray)) or len(raw_range) != 2:
        raise ValueError("threshold_range must be [lo, hi]")
    if not (_is_num_like(raw_range[0]) and _is_num_like(raw_range[1])):
        raise ValueError("threshold_range bounds must be numbers")
    lo = float(raw_range[0])
    hi = float(raw_range[1])
    if not (math.isfinite(lo) and math.isfinite(hi) and lo <= hi):
        raise ValueError("threshold_range must be finite with lo <= hi")

    raw_tiles = payload["tiles"]
    if not isinstance(raw_tiles, (list, tuple)) or len(raw_tiles) == 0:
        raise ValueError("tiles must be a non-empty sequence")

    centers = [(bin_edges[i] + bin_edges[i + 1]) / 2.0 for i in range(num_bins)]
    candidate_splits = [
        s for s in range(num_bins - 1) if lo <= bin_edges[s + 1] <= hi
    ]

    def compute_etas(counts: list[float]) -> dict[int, float]:
        pos_bins = sum(1 for c in counts if c > 0.0)
        total = float(sum(counts))
        if total <= 0.0 or pos_bins < 2 or not candidate_splits:
            return {}
        mean_t = sum(c * x for c, x in zip(counts, centers)) / total
        var_t = sum(c * ((x - mean_t) ** 2) for c, x in zip(counts, centers)) / total
        if var_t <= 0.0:
            return {}

        etas: dict[int, float] = {}
        for s in candidate_splits:
            n0 = float(sum(counts[: s + 1]))
            n1 = float(sum(counts[s + 1 :]))
            if n0 > 0.0 and n1 > 0.0:
                p0 = n0 / total
                p1 = n1 / total
                m0 = float(sum(counts[i] * centers[i] for i in range(s + 1))) / n0
                m1 = (
                    float(sum(counts[i] * centers[i] for i in range(s + 1, num_bins)))
                    / n1
                )
                eta = (p0 * p1 * ((m0 - m1) ** 2)) / var_t
                etas[s] = float(eta)
        return etas

    parsed_tile_counts: list[list[float]] = []
    tile_bmax: list[float | None] = []

    for tile in raw_tiles:
        if not isinstance(tile, dict):
            raise ValueError("Each tile must be a dict")
        for k in ("counts", "valid_pixels", "tile_pixels"):
            if k not in tile:
                raise ValueError(f"Tile missing required key: {k}")

        vp_raw = tile["valid_pixels"]
        tp_raw = tile["tile_pixels"]
        if not (_is_int_like(vp_raw) and _is_int_like(tp_raw)):
            raise ValueError("valid_pixels and tile_pixels must be integers")
        vp = int(vp_raw)
        tp = int(tp_raw)
        if tp <= 0 or vp < 0 or vp > tp:
            raise ValueError("Invalid valid_pixels or tile_pixels range")

        raw_counts = tile["counts"]
        if (
            not isinstance(raw_counts, (list, tuple, np.ndarray))
            or len(raw_counts) != num_bins
        ):
            raise ValueError("Tile counts must have length B")
        counts: list[float] = []
        for c in raw_counts:
            if not _is_num_like(c) or not math.isfinite(float(c)) or float(c) < 0.0:
                raise ValueError("Tile counts must be nonnegative finite numbers")
            counts.append(float(c))
        parsed_tile_counts.append(counts)

        if 2 * vp < tp:
            tile_bmax.append(None)
        else:
            etas = compute_etas(counts)
            if not etas:
                tile_bmax.append(None)
            else:
                tile_bmax.append(float(max(etas.values())))

    selected_tiles = [
        int(idx)
        for idx, bm in enumerate(tile_bmax)
        if bm is not None and bm > bmax_cutoff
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
        float(sum(parsed_tile_counts[idx][b] for idx in selected_tiles))
        for b in range(num_bins)
    ]
    pooled_etas = compute_etas(pooled_counts)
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
        s
        for s in candidate_splits
        if s in pooled_etas and pooled_etas[s] >= eta_max - 1e-12
    )
    return {
        "status": "OK",
        "tile_bmax": tile_bmax,
        "selected_tiles": selected_tiles,
        "split_index": int(best_s),
        "threshold": float(bin_edges[best_s + 1]),
        "criterion": float(pooled_etas[best_s]),
    }


def _parse_gee_histogram(
    raw_hist: Any, num_bins: int, hist_min: float, hist_max: float
) -> list[int]:
    if raw_hist is None or raw_hist == []:
        return [0] * num_bins
    if not isinstance(raw_hist, list) or len(raw_hist) != num_bins:
        raise ValueError(f"Malformed histogram: expected {num_bins} bins")
    step = (hist_max - hist_min) / float(num_bins)
    counts: list[int] = []
    for i, entry in enumerate(raw_hist):
        if not isinstance(entry, (list, tuple)) or len(entry) != 2:
            raise ValueError(f"Malformed histogram bin at index {i}")
        edge_val = float(entry[0])
        cnt_val = float(entry[1])
        expected_edge = hist_min + i * step
        if not (math.isfinite(edge_val) and abs(edge_val - expected_edge) <= 1e-5):
            raise ValueError(
                f"Malformed histogram edge at index {i}: {edge_val} vs {expected_edge}"
            )
        if not (
            math.isfinite(cnt_val)
            and cnt_val >= 0.0
            and abs(cnt_val - round(cnt_val)) <= 1e-6
        ):
            raise ValueError(f"Malformed histogram count at index {i}: {cnt_val}")
        counts.append(int(round(cnt_val)))
    return counts


def _receipt_ok(receipt: Any) -> bool:
    if not isinstance(receipt, dict):
        return True
    if "ok" in receipt and not bool(receipt["ok"]):
        return False
    if "status" in receipt and str(receipt["status"]).upper() not in (
        "OK",
        "COMPLETED",
        "SUCCESS",
    ):
        return False
    if "state" in receipt and str(receipt["state"]).upper() not in (
        "OK",
        "COMPLETED",
        "SUCCESS",
    ):
        return False
    return True


def main() -> None:
    task = json.loads(Path("task.json").read_text(encoding="utf-8"))

    inputs = runner_io_main.get_inputs()
    if isinstance(inputs, dict):
        county_mask = inputs["county_mask"]
        jrc_waterclass = inputs["jrc_waterclass"]
        jrc_valid_obs = inputs["jrc_valid_obs"]
    else:
        county_mask, jrc_waterclass, jrc_valid_obs = inputs

    crs = str(task["crs"])
    transform = [float(x) for x in task["window_transform"]]
    width = int(task["width"])
    height = int(task["height"])
    tile_size = int(task.get("tile_size", 512))
    tile_pixels = tile_size * tile_size

    hist_cfg = task["histogram"]
    hist_min = float(hist_cfg["min"])
    hist_max = float(hist_cfg["max"])
    num_bins = int(hist_cfg["bins"])

    max_pixels = int(task["max_pixels"])
    tile_scale = int(task["tile_scale"])
    threshold_range = [
        float(task["threshold_range"][0]),
        float(task["threshold_range"][1]),
    ]
    bmax_cutoff = float(task["bmax_cutoff"])

    pre_id = str(task["pre_id"])
    post_id = str(task["post_id"])

    pre_vv = ee.Image(pre_id).select("VV")
    post_vv = ee.Image(post_id).select("VV")

    pre_masked = pre_vv.updateMask(county_mask)
    post_masked = post_vv.updateMask(county_mask)
    comb_img = pre_masked.rename("pre").addBands(post_masked.rename("post"))

    reducer = (
        ee.Reducer.fixedHistogram(hist_min, hist_max, num_bins, False)
        .unweighted()
        .combine(ee.Reducer.count().unweighted(), sharedInputs=True)
    )

    proj = ee.Projection(crs)
    a, b, c, d, e, f = transform
    n_rows = height // tile_size
    n_cols = width // tile_size

    reductions = []
    for i in range(n_rows):
        for j in range(n_cols):
            col0 = tile_size * j
            col1 = tile_size * (j + 1)
            row0 = tile_size * i
            row1 = tile_size * (i + 1)
            x0 = c + a * col0
            x1 = c + a * col1
            y0 = f + e * row0
            y1 = f + e * row1
            xmin, xmax = min(x0, x1), max(x0, x1)
            ymin, ymax = min(y0, y1), max(y0, y1)
            rect = ee.Geometry.Rectangle(
                [xmin, ymin, xmax, ymax], proj=proj, geodesic=False
            )
            red = comb_img.reduceRegion(
                reducer=reducer,
                geometry=rect,
                crs=crs,
                crsTransform=transform,
                maxPixels=max_pixels,
                tileScale=tile_scale,
                bestEffort=False,
            )
            reductions.append(red)

    raw_tile_results: list[dict[str, Any]] = []
    batch_size = 8
    for start in range(0, len(reductions), batch_size):
        batch_info = ee.List(reductions[start : start + batch_size]).getInfo()
        raw_tile_results.extend(batch_info)

    bin_edges = [
        hist_min + i * ((hist_max - hist_min) / float(num_bins))
        for i in range(num_bins + 1)
    ]

    date_results: dict[str, dict[str, Any]] = {}
    for prefix in ("pre", "post"):
        tiles_payload: list[dict[str, Any]] = []
        tile_valid_pixels: list[int] = []
        tile_counts_list: list[list[int]] = []

        for item in raw_tile_results:
            raw_cnt = item.get(f"{prefix}_count") if isinstance(item, dict) else None
            vp = 0 if raw_cnt is None else int(round(float(raw_cnt)))
            raw_hist = (
                item.get(f"{prefix}_histogram") if isinstance(item, dict) else None
            )
            counts = _parse_gee_histogram(raw_hist, num_bins, hist_min, hist_max)

            tile_valid_pixels.append(int(vp))
            tile_counts_list.append(counts)
            tiles_payload.append(
                {
                    "counts": counts,
                    "valid_pixels": int(vp),
                    "tile_pixels": int(tile_pixels),
                }
            )

        bo_res = bmax_otsu(
            {
                "bin_edges": bin_edges,
                "tiles": tiles_payload,
                "bmax_cutoff": bmax_cutoff,
                "threshold_range": threshold_range,
            }
        )

        sel_indices = [int(idx) for idx in bo_res["selected_tiles"]]
        if sel_indices:
            pooled_counts = [
                int(sum(tile_counts_list[idx][b_idx] for idx in sel_indices))
                for b_idx in range(num_bins)
            ]
        else:
            pooled_counts = [0] * num_bins

        date_results[prefix] = {
            "status": str(bo_res["status"]),
            "tile_valid_pixels": tile_valid_pixels,
            "tile_bmax": [
                None if v is None else float(v) for v in bo_res["tile_bmax"]
            ],
            "selected_tiles": sel_indices,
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
            "pooled_histogram_counts": pooled_counts,
        }

    empty_img = ee.Image.constant(0).updateMask(ee.Image.constant(0)).toUint8()

    if date_results["pre"]["status"] == "OK":
        pre_thr = float(date_results["pre"]["threshold"])
        pre_water_img = (
            pre_vv.lt(ee.Image.constant(pre_thr))
            .updateMask(county_mask)
            .toUint8()
        )
    else:
        pre_water_img = empty_img

    if date_results["post"]["status"] == "OK":
        post_thr = float(date_results["post"]["threshold"])
        post_water_img = (
            post_vv.lt(ee.Image.constant(post_thr))
            .updateMask(county_mask)
            .toUint8()
        )
    else:
        post_water_img = empty_img

    if (
        date_results["pre"]["status"] == "OK"
        and date_results["post"]["status"] == "OK"
    ):
        wc_has_mask = jrc_waterclass.mask().gt(0)
        wc_unmasked = jrc_waterclass.unmask(0)
        wc_in_123 = wc_has_mask.And(wc_unmasked.gte(1)).And(wc_unmasked.lte(3))

        vo_gt_0 = jrc_valid_obs.mask().gt(0).And(jrc_valid_obs.unmask(0).gt(0))
        wc_masked_and_vo = wc_has_mask.Not().And(vo_gt_0)

        jrc_known = wc_in_123.Or(wc_masked_and_vo)
        permanent = wc_has_mask.And(wc_unmasked.eq(3))

        flood_valid = (
            county_mask.mask()
            .gt(0)
            .And(pre_vv.mask().gt(0))
            .And(post_vv.mask().gt(0))
            .And(jrc_known)
        )
        flood_val = (
            post_water_img.unmask(0)
            .And(pre_water_img.unmask(0).Not())
            .And(permanent.Not())
        )
        flood_img = (
            flood_val.updateMask(flood_valid).updateMask(county_mask).toUint8()
        )
    else:
        flood_img = empty_img

    receipt_pre = runner_io_main.save_raster(pre_water_img, "pre_water")
    receipt_post = runner_io_main.save_raster(post_water_img, "post_water")
    receipt_flood = runner_io_main.save_raster(flood_img, "flood")

    exports_ok = (
        _receipt_ok(receipt_pre)
        and _receipt_ok(receipt_post)
        and _receipt_ok(receipt_flood)
    )
    if not exports_ok:
        raise RuntimeError("One or more raster exports failed")

    top_status = (
        "OK"
        if (
            date_results["pre"]["status"] == "OK"
            and date_results["post"]["status"] == "OK"
        )
        else "NO_BIMODAL_TILE"
    )

    result_payload = {
        "status": top_status,
        "pre": date_results["pre"],
        "post": date_results["post"],
        "outputs": {
            "pre_water": receipt_pre,
            "post_water": receipt_post,
            "flood": receipt_flood,
        },
    }

    Path("result.json").write_text(
        json.dumps(result_payload, indent=2, allow_nan=False),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
