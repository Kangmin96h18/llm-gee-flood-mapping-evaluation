from __future__ import annotations

import json
import math
from pathlib import Path
import ee
import runner_io_s24 as rio


def _compute_otsu_for_histogram(
    counts: list[float | int],
    bin_edges: list[float],
    candidate_splits: list[int],
) -> tuple[float | None, int | None, float | None, float | None]:
    """Compute Bmax / Otsu split for a single histogram.

    Returns (bmax, best_s, best_threshold, best_criterion).
    """
    b_count = len(bin_edges) - 1
    if len(counts) != b_count:
        raise ValueError("Histogram counts length must match len(bin_edges) - 1")

    f_counts = [float(c) for c in counts]
    total_count = math.fsum(f_counts)
    positive_bins = sum(1 for c in f_counts if c > 0.0)

    if total_count <= 0.0 or positive_bins < 2 or not candidate_splits:
        return None, None, None, None

    centres = [0.5 * (float(bin_edges[i]) + float(bin_edges[i + 1])) for i in range(b_count)]
    total_mean = math.fsum(f_counts[i] * centres[i] for i in range(b_count)) / total_count
    sigma_t2 = math.fsum(
        f_counts[i] * ((centres[i] - total_mean) ** 2) for i in range(b_count)
    ) / total_count

    if sigma_t2 <= 0.0:
        return None, None, None, None

    cum_count = [0.0] * b_count
    cum_weighted = [0.0] * b_count
    running_c = 0.0
    running_w = 0.0
    for i in range(b_count):
        running_c += f_counts[i]
        running_w += f_counts[i] * centres[i]
        cum_count[i] = running_c
        cum_weighted[i] = running_w

    total_weighted = cum_weighted[-1]

    etas: dict[int, float] = {}
    for s in candidate_splits:
        w0 = cum_count[s]
        w1 = total_count - w0
        if w0 <= 0.0 or w1 <= 0.0:
            continue
        p0 = w0 / total_count
        p1 = w1 / total_count
        m0 = cum_weighted[s] / w0
        m1 = (total_weighted - cum_weighted[s]) / w1
        diff = m0 - m1
        eta = (p0 * p1 * (diff * diff)) / sigma_t2
        etas[s] = float(eta)

    if not etas:
        return None, None, None, None

    eta_max = max(etas.values())
    best_s = None
    for s in sorted(etas.keys()):
        if etas[s] >= eta_max - 1e-12:
            best_s = int(s)
            break

    assert best_s is not None
    best_threshold = float(bin_edges[best_s + 1])
    best_criterion = float(etas[best_s])
    return float(eta_max), best_s, best_threshold, best_criterion


def bmax_otsu(payload: dict) -> dict:
    """Pure function implementing tile-based Bmax-Otsu threshold selection."""
    if not isinstance(payload, dict):
        raise ValueError("payload must be a dict")

    bin_edges_raw = payload.get("bin_edges")
    if not isinstance(bin_edges_raw, (list, tuple)) or len(bin_edges_raw) < 2:
        raise ValueError("bin_edges must have at least 2 elements")
    bin_edges = [float(x) for x in bin_edges_raw]
    for x in bin_edges:
        if not math.isfinite(x):
            raise ValueError("bin_edges must be finite")
    for i in range(len(bin_edges) - 1):
        if not (bin_edges[i] < bin_edges[i + 1]):
            raise ValueError("bin_edges must be strictly increasing")

    b_count = len(bin_edges) - 1

    tiles = payload.get("tiles")
    if not isinstance(tiles, (list, tuple)) or len(tiles) == 0:
        raise ValueError("tiles must be a non-empty list")

    bmax_cutoff_raw = payload.get("bmax_cutoff")
    if bmax_cutoff_raw is None:
        raise ValueError("bmax_cutoff is required")
    bmax_cutoff = float(bmax_cutoff_raw)
    if not (math.isfinite(bmax_cutoff) and 0.0 < bmax_cutoff < 1.0):
        raise ValueError("bmax_cutoff must satisfy 0 < bmax_cutoff < 1")

    tr_raw = payload.get("threshold_range")
    if not isinstance(tr_raw, (list, tuple)) or len(tr_raw) != 2:
        raise ValueError("threshold_range must be [lo, hi]")
    lo, hi = float(tr_raw[0]), float(tr_raw[1])
    if not (math.isfinite(lo) and math.isfinite(hi) and lo <= hi):
        raise ValueError("threshold_range must be finite with lo <= hi")

    candidate_splits = [
        s for s in range(b_count - 1) if lo <= bin_edges[s + 1] <= hi
    ]

    tile_bmax: list[float | None] = []
    selected_tiles: list[int] = []
    pooled_counts = [0.0] * b_count

    for idx, tile in enumerate(tiles):
        if not isinstance(tile, dict):
            raise ValueError("each tile must be a dict")
        counts_raw = tile.get("counts")
        if not isinstance(counts_raw, (list, tuple)) or len(counts_raw) != b_count:
            raise ValueError("tile counts length mismatch")
        t_counts = [float(c) for c in counts_raw]
        for c in t_counts:
            if not math.isfinite(c) or c < 0.0:
                raise ValueError("tile counts must be nonnegative finite numbers")

        valid_pixels = tile.get("valid_pixels")
        tile_pixels = tile.get("tile_pixels")
        if isinstance(valid_pixels, bool) or isinstance(tile_pixels, bool):
            raise ValueError("valid_pixels and tile_pixels must be integers")
        valid_pixels_int = int(valid_pixels)
        tile_pixels_int = int(tile_pixels)
        if valid_pixels_int != valid_pixels or tile_pixels_int != tile_pixels:
            raise ValueError("valid_pixels and tile_pixels must be integers")
        if tile_pixels_int <= 0 or not (0 <= valid_pixels_int <= tile_pixels_int):
            raise ValueError("invalid valid_pixels or tile_pixels")

        if 2 * valid_pixels_int < tile_pixels_int:
            tile_bmax.append(None)
            continue

        bmax_val, _, _, _ = _compute_otsu_for_histogram(
            t_counts, bin_edges, candidate_splits
        )
        tile_bmax.append(bmax_val)
        if bmax_val is not None and bmax_val > bmax_cutoff:
            selected_tiles.append(int(idx))
            for i in range(b_count):
                pooled_counts[i] += t_counts[i]

    if not selected_tiles:
        return {
            "status": "NO_BIMODAL_TILE",
            "tile_bmax": tile_bmax,
            "selected_tiles": [],
            "split_index": None,
            "threshold": None,
            "criterion": None,
        }

    _, split_index, threshold, criterion = _compute_otsu_for_histogram(
        pooled_counts, bin_edges, candidate_splits
    )
    if split_index is None or threshold is None or criterion is None:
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
        "selected_tiles": [int(i) for i in selected_tiles],
        "split_index": int(split_index),
        "threshold": float(threshold),
        "criterion": float(criterion),
    }


def _parse_histogram(raw_hist, h_min: float, h_max: float, bins: int) -> list[int]:
    counts = [0] * bins
    if raw_hist is None:
        return counts
    if not isinstance(raw_hist, list):
        raise ValueError("Malformed histogram: not a list")
    step = (h_max - h_min) / bins
    for entry in raw_hist:
        if not isinstance(entry, (list, tuple)) or len(entry) != 2:
            raise ValueError("Malformed histogram entry")
        left, count = entry[0], entry[1]
        if left is None or count is None:
            raise ValueError("Malformed histogram entry values")
        left_f = float(left)
        count_f = float(count)
        if not (math.isfinite(left_f) and math.isfinite(count_f)) or count_f < 0:
            raise ValueError("Invalid histogram numerical values")
        idx_f = (left_f - h_min) / step
        idx = int(round(idx_f))
        if abs(idx_f - idx) > 1e-4 or not (0 <= idx < bins):
            raise ValueError(f"Histogram bin edge {left_f} out of alignment")
        counts[idx] = int(round(count_f))
    return counts


def _tile_geometry(cfg: dict, row: int, col: int, tile_size: int):
    tr = cfg["window_transform"]
    x0 = tr[2] + col * tr[0]
    x1 = tr[2] + (col + tile_size) * tr[0]
    y0 = tr[5] + row * tr[4]
    y1 = tr[5] + (row + tile_size) * tr[4]
    xmin, xmax = min(x0, x1), max(x0, x1)
    ymin, ymax = min(y0, y1), max(y0, y1)
    return ee.Geometry.Rectangle(
        [xmin, ymin, xmax, ymax],
        proj=ee.Projection(cfg["crs"]),
        geodesic=False,
    )


def _analyse_date(image, cfg: dict, bin_edges: list[float]) -> tuple[dict, object]:
    hist_cfg = cfg["histogram"]
    h_min = float(hist_cfg["min"])
    h_max = float(hist_cfg["max"])
    bins = int(hist_cfg["bins"])
    tile_size = int(cfg.get("tile_size", 512))
    width = int(cfg["width"])
    height = int(cfg["height"])
    n_rows = height // tile_size
    n_cols = width // tile_size
    tile_pixels = tile_size * tile_size

    reducer = (
        ee.Reducer.fixedHistogram(h_min, h_max, bins, False)
        .unweighted()
        .combine(ee.Reducer.count().unweighted(), sharedInputs=True)
    )

    tiles_payload = []
    tile_valid_pixels = []

    for i in range(n_rows):
        for j in range(n_cols):
            geom = _tile_geometry(cfg, i * tile_size, j * tile_size, tile_size)
            res = image.reduceRegion(
                reducer=reducer,
                geometry=geom,
                crs=cfg["crs"],
                crsTransform=cfg["window_transform"],
                maxPixels=int(cfg["max_pixels"]),
                tileScale=int(cfg["tile_scale"]),
                bestEffort=False,
            ).getInfo()

            raw_count = res.get("VV_count") if res else None
            valid_px = 0 if raw_count is None else int(round(float(raw_count)))
            raw_hist = res.get("VV_histogram") if res else None
            counts = _parse_histogram(raw_hist, h_min, h_max, bins)

            tile_valid_pixels.append(int(valid_px))
            tiles_payload.append(
                {
                    "counts": counts,
                    "valid_pixels": int(valid_px),
                    "tile_pixels": int(tile_pixels),
                }
            )

    payload = {
        "bin_edges": bin_edges,
        "tiles": tiles_payload,
        "bmax_cutoff": float(cfg["bmax_cutoff"]),
        "threshold_range": [
            float(cfg["threshold_range"][0]),
            float(cfg["threshold_range"][1]),
        ],
    }

    bo_res = bmax_otsu(payload)

    selected_set = set(bo_res["selected_tiles"])
    pooled_counts = [0] * bins
    for idx in selected_set:
        t_counts = tiles_payload[idx]["counts"]
        for b_idx in range(bins):
            pooled_counts[b_idx] += int(t_counts[b_idx])

    status = str(bo_res["status"])
    threshold = bo_res["threshold"]
    if status == "OK" and threshold is not None:
        water = image.lt(float(threshold))
    else:
        water = image.multiply(0).updateMask(ee.Image(0))

    date_dict = {
        "status": status,
        "tile_valid_pixels": [int(v) for v in tile_valid_pixels],
        "tile_bmax": [
            None if v is None else float(v) for v in bo_res["tile_bmax"]
        ],
        "selected_tiles": [int(i) for i in bo_res["selected_tiles"]],
        "split_index": (
            None if bo_res["split_index"] is None else int(bo_res["split_index"])
        ),
        "threshold": (
            None if bo_res["threshold"] is None else float(bo_res["threshold"])
        ),
        "criterion": (
            None if bo_res["criterion"] is None else float(bo_res["criterion"])
        ),
        "pooled_histogram_counts": [int(c) for c in pooled_counts],
    }
    return date_dict, water


def main() -> None:
    cfg = json.loads(Path("task.json").read_text(encoding="utf-8"))
    inputs = rio.get_inputs()
    county = inputs["county_mask"]

    hist_cfg = cfg["histogram"]
    h_min = float(hist_cfg["min"])
    h_max = float(hist_cfg["max"])
    bins = int(hist_cfg["bins"])
    bin_edges = [h_min + i * (h_max - h_min) / bins for i in range(bins + 1)]

    images = {
        date: ee.Image(cfg[f"{date}_id"]).select("VV").toDouble().updateMask(county)
        for date in ("pre", "post")
    }

    dates = {}
    water = {}
    for date in ("pre", "post"):
        dates[date], water[date] = _analyse_date(images[date], cfg, bin_edges)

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
            .updateMask(county)
        )
    else:
        flood = ee.Image(0).updateMask(ee.Image(0))

    outputs = {
        "pre_water": rio.save_raster(water["pre"], "pre_water"),
        "post_water": rio.save_raster(water["post"], "post_water"),
        "flood": rio.save_raster(flood, "flood"),
    }

    both_ok = dates["pre"]["status"] == "OK" and dates["post"]["status"] == "OK"
    exports_ok = all(
        isinstance(r, dict) and r.get("status") == "completed"
        for r in outputs.values()
    )
    top_status = "OK" if (both_ok and exports_ok) else "NO_BIMODAL_TILE"

    result = {
        "status": top_status,
        "pre": dates["pre"],
        "post": dates["post"],
        "outputs": outputs,
    }

    Path("result.json").write_text(
        json.dumps(result, allow_nan=False, indent=2), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
