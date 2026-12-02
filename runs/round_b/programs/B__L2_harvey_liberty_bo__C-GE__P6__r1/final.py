from __future__ import annotations

import json
import math
from pathlib import Path


def _is_int_like(val) -> bool:
    if isinstance(val, bool):
        return False
    if isinstance(val, int):
        return True
    try:
        import numpy as np
        if isinstance(val, np.integer):
            return True
    except Exception:
        pass
    return False


def _to_float_list(seq, name: str) -> list[float]:
    if not isinstance(seq, (list, tuple)):
        try:
            seq = list(seq)
        except Exception as exc:
            raise ValueError(f"{name} must be a sequence") from exc
    out: list[float] = []
    for x in seq:
        if isinstance(x, bool) or not isinstance(x, (int, float)):
            try:
                x = float(x)
            except Exception as exc:
                raise ValueError(f"{name} contains non-numeric value") from exc
        fx = float(x)
        if not math.isfinite(fx):
            raise ValueError(f"{name} contains non-finite value")
        out.append(fx)
    return out


def _compute_candidate_etas(
    counts: list[float],
    edges: list[float],
    lo: float,
    hi: float,
) -> dict[int, float] | None:
    b_count = len(counts)
    total = float(math.fsum(counts))
    pos_bins = sum(1 for c in counts if c > 0.0)
    if total <= 0.0 or pos_bins < 2:
        return None

    centres = [(edges[i] + edges[i + 1]) * 0.5 for i in range(b_count)]
    total_weighted = float(math.fsum(counts[i] * centres[i] for i in range(b_count)))
    mean_total = total_weighted / total
    var_total = float(
        math.fsum(counts[i] * ((centres[i] - mean_total) ** 2) for i in range(b_count))
    ) / total
    if not math.isfinite(var_total) or var_total <= 0.0:
        return None

    etas: dict[int, float] = {}
    c0 = 0.0
    w0 = 0.0
    for s in range(b_count - 1):
        c = counts[s]
        c0 += c
        w0 += c * centres[s]
        thr = edges[s + 1]
        if lo <= thr <= hi:
            c1 = total - c0
            if c0 > 0.0 and c1 > 0.0:
                p0 = c0 / total
                p1 = c1 / total
                m0 = w0 / c0
                m1 = (total_weighted - w0) / c1
                eta = (p0 * p1 * ((m0 - m1) ** 2)) / var_total
                if math.isfinite(eta):
                    etas[int(s)] = float(eta)
    return etas


def bmax_otsu(payload: dict) -> dict:
    if not isinstance(payload, dict):
        raise ValueError("payload must be a dict")

    for req_key in ("bin_edges", "tiles", "bmax_cutoff", "threshold_range"):
        if req_key not in payload:
            raise ValueError(f"missing required key: {req_key}")

    edges = _to_float_list(payload["bin_edges"], "bin_edges")
    if len(edges) < 2:
        raise ValueError("bin_edges must have at least 2 elements (B >= 1)")
    for i in range(len(edges) - 1):
        if not (edges[i] < edges[i + 1]):
            raise ValueError("bin_edges must be strictly increasing")
    b_count = len(edges) - 1

    cutoff_raw = payload["bmax_cutoff"]
    if isinstance(cutoff_raw, bool):
        raise ValueError("bmax_cutoff must not be boolean")
    cutoff = float(cutoff_raw)
    if not math.isfinite(cutoff) or not (0.0 < cutoff < 1.0):
        raise ValueError("bmax_cutoff must satisfy 0 < bmax_cutoff < 1")

    tr_range = _to_float_list(payload["threshold_range"], "threshold_range")
    if len(tr_range) != 2:
        raise ValueError("threshold_range must have length 2")
    lo, hi = tr_range[0], tr_range[1]
    if lo > hi:
        raise ValueError("threshold_range must satisfy lo <= hi")

    tiles = payload["tiles"]
    if not isinstance(tiles, (list, tuple)) or len(tiles) == 0:
        raise ValueError("tiles must be a non-empty list")

    parsed_tiles: list[tuple[list[float], int, int]] = []
    for idx, tile in enumerate(tiles):
        if not isinstance(tile, dict):
            raise ValueError(f"tile {idx} must be a dict")
        for tk in ("counts", "valid_pixels", "tile_pixels"):
            if tk not in tile:
                raise ValueError(f"tile {idx} missing {tk}")
        counts = _to_float_list(tile["counts"], f"tile[{idx}].counts")
        if len(counts) != b_count:
            raise ValueError(f"tile {idx} counts length mismatch: expected {b_count}")
        if any(c < 0.0 for c in counts):
            raise ValueError(f"tile {idx} has negative count")

        vp_raw = tile["valid_pixels"]
        tp_raw = tile["tile_pixels"]
        if not _is_int_like(vp_raw) or not _is_int_like(tp_raw):
            raise ValueError(f"tile {idx} valid_pixels and tile_pixels must be integers")
        vp = int(vp_raw)
        tp = int(tp_raw)
        if tp <= 0 or vp < 0 or vp > tp:
            raise ValueError(f"tile {idx} invalid pixel counts: {vp} / {tp}")
        parsed_tiles.append((counts, vp, tp))

    tile_bmax: list[float | None] = []
    selected_tiles: list[int] = []

    for idx, (counts, vp, tp) in enumerate(parsed_tiles):
        if 2 * vp < tp:
            tile_bmax.append(None)
            continue
        etas = _compute_candidate_etas(counts, edges, lo, hi)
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

    pooled = [
        float(math.fsum(parsed_tiles[idx][0][b] for idx in selected_tiles))
        for b in range(b_count)
    ]
    pooled_etas = _compute_candidate_etas(pooled, edges, lo, hi)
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
        "selected_tiles": [int(i) for i in selected_tiles],
        "split_index": int(best_s),
        "threshold": threshold,
        "criterion": criterion,
    }


def _tile_region(cfg: dict, row: int, col: int, size: int, ee_mod):
    tr = cfg["window_transform"]
    left = tr[2] + col * tr[0] + row * tr[1]
    top = tr[5] + col * tr[3] + row * tr[4]
    right = left + size * tr[0]
    bottom = top + size * tr[4]
    x_min, x_max = (left, right) if left <= right else (right, left)
    y_min, y_max = (bottom, top) if bottom <= top else (top, bottom)
    return ee_mod.Geometry.Rectangle(
        [x_min, y_min, x_max, y_max],
        proj=ee_mod.Projection(cfg["crs"]),
        geodesic=False,
    )


def _parse_fixed_histogram(raw, h_min: float, h_max: float, bins: int) -> list[int]:
    if raw is None:
        return [0] * bins
    if not isinstance(raw, list):
        raise ValueError("Malformed histogram result: expected list")
    if len(raw) == 0:
        return [0] * bins
    counts = [0] * bins
    span = float(h_max - h_min)
    for entry in raw:
        if not isinstance(entry, (list, tuple)) or len(entry) != 2:
            raise ValueError("Malformed histogram entry")
        left, cnt = entry[0], entry[1]
        if left is None or cnt is None:
            raise ValueError("Malformed histogram entry values")
        idx_f = (float(left) - float(h_min)) * float(bins) / span
        idx = int(round(idx_f))
        if abs(idx_f - idx) > 1e-4 or idx < 0 or idx >= bins:
            raise ValueError(f"Malformed histogram bin edge: {left}")
        cnt_f = float(cnt)
        if not math.isfinite(cnt_f) or cnt_f < 0:
            raise ValueError(f"Malformed histogram bin count: {cnt}")
        counts[idx] = int(round(cnt_f))
    return counts


def main() -> None:
    import ee
    import runner_io_s24 as rio

    cfg = json.loads(Path("task.json").read_text(encoding="utf-8"))
    inputs = rio.get_inputs()
    county = inputs["county_mask"]

    pre_vv = ee.Image(cfg["pre_id"]).select("VV").updateMask(county)
    post_vv = ee.Image(cfg["post_id"]).select("VV").updateMask(county)
    images = {"pre": pre_vv, "post": post_vv}

    hist_cfg = cfg["histogram"]
    h_min = float(hist_cfg["min"])
    h_max = float(hist_cfg["max"])
    bins = int(hist_cfg["bins"])
    bin_edges = [h_min + i * ((h_max - h_min) / bins) for i in range(bins + 1)]

    tile_size = int(cfg.get("tile_size", 512))
    tile_pixels = int(tile_size * tile_size)
    width = int(cfg["width"])
    height = int(cfg["height"])
    max_pixels = int(cfg["max_pixels"])
    tile_scale = int(cfg["tile_scale"])
    bmax_cutoff = float(cfg["bmax_cutoff"])
    threshold_range = [float(cfg["threshold_range"][0]), float(cfg["threshold_range"][1])]

    both = ee.Image.cat(pre_vv.rename("pre"), post_vv.rename("post"))
    comb_reducer = (
        ee.Reducer.fixedHistogram(h_min, h_max, bins, False)
        .unweighted()
        .combine(ee.Reducer.count().unweighted(), sharedInputs=True)
    )

    n_rows = height // tile_size
    n_cols = width // tile_size

    raw_grid = []
    for i in range(n_rows):
        row_tasks = []
        for j in range(n_cols):
            geom = _tile_region(cfg, i * tile_size, j * tile_size, tile_size, ee)
            red = both.reduceRegion(
                reducer=comb_reducer,
                geometry=geom,
                crs=cfg["crs"],
                crsTransform=cfg["window_transform"],
                maxPixels=max_pixels,
                tileScale=tile_scale,
                bestEffort=False,
            )
            row_tasks.append(red)
        raw_grid.append(ee.List(row_tasks).getInfo())

    date_results: dict[str, dict] = {}
    water_images: dict[str, ee.Image] = {}

    for date in ("pre", "post"):
        tiles_payload = []
        valid_pixels_list: list[int] = []
        for i in range(n_rows):
            for j in range(n_cols):
                cell = raw_grid[i][j] or {}
                vp_raw = cell.get(f"{date}_count")
                vp = int(round(float(vp_raw))) if vp_raw is not None else 0
                hist_raw = cell.get(f"{date}_histogram")
                counts = _parse_fixed_histogram(hist_raw, h_min, h_max, bins)
                valid_pixels_list.append(int(vp))
                tiles_payload.append(
                    {
                        "counts": counts,
                        "valid_pixels": int(vp),
                        "tile_pixels": int(tile_pixels),
                    }
                )

        bo_out = bmax_otsu(
            {
                "bin_edges": bin_edges,
                "tiles": tiles_payload,
                "bmax_cutoff": bmax_cutoff,
                "threshold_range": threshold_range,
            }
        )

        status = str(bo_out["status"])
        selected_tiles = [int(idx) for idx in bo_out["selected_tiles"]]
        if status == "OK" and selected_tiles:
            pooled_counts = [
                int(sum(tiles_payload[idx]["counts"][b] for idx in selected_tiles))
                for b in range(bins)
            ]
            thr = float(bo_out["threshold"])
            water_img = images[date].lt(thr).updateMask(images[date].mask()).updateMask(county)
            split_index = int(bo_out["split_index"])
            threshold_val = float(bo_out["threshold"])
            criterion_val = float(bo_out["criterion"])
        else:
            status = "NO_BIMODAL_TILE"
            selected_tiles = []
            pooled_counts = [0] * bins
            split_index = None
            threshold_val = None
            criterion_val = None
            water_img = ee.Image(0).updateMask(ee.Image(0)).updateMask(county)

        tile_bmax_clean = [
            float(v) if v is not None else None for v in bo_out["tile_bmax"]
        ]

        date_results[date] = {
            "status": status,
            "tile_valid_pixels": [int(v) for v in valid_pixels_list],
            "tile_bmax": tile_bmax_clean,
            "selected_tiles": selected_tiles,
            "split_index": split_index,
            "threshold": threshold_val,
            "criterion": criterion_val,
            "pooled_histogram_counts": pooled_counts,
        }
        water_images[date] = water_img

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

    if date_results["pre"]["status"] == "OK" and date_results["post"]["status"] == "OK":
        flood_img = (
            water_images["post"]
            .And(water_images["pre"].Not())
            .And(permanent.Not())
            .updateMask(known)
            .updateMask(pre_vv.mask())
            .updateMask(post_vv.mask())
            .updateMask(county)
        )
    else:
        flood_img = ee.Image(0).updateMask(ee.Image(0)).updateMask(county)

    outputs = {
        "pre_water": rio.save_raster(water_images["pre"], "pre_water"),
        "post_water": rio.save_raster(water_images["post"], "post_water"),
        "flood": rio.save_raster(flood_img, "flood"),
    }

    all_exports_ok = all(
        isinstance(outputs.get(k), dict) and outputs[k].get("status") == "completed"
        for k in ("pre_water", "post_water", "flood")
    )
    top_status = (
        "OK"
        if (
            date_results["pre"]["status"] == "OK"
            and date_results["post"]["status"] == "OK"
            and all_exports_ok
        )
        else "NO_BIMODAL_TILE"
    )

    result = {
        "status": top_status,
        "pre": date_results["pre"],
        "post": date_results["post"],
        "outputs": outputs,
    }
    Path("result.json").write_text(
        json.dumps(result, allow_nan=False, indent=2), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
