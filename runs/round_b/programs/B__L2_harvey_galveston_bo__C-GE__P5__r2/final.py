from __future__ import annotations

import json
import math
import time
from pathlib import Path


def _compute_candidate_etas(
    counts: list[float],
    edges: list[float],
    centers: list[float],
    lo: float,
    hi: float,
) -> list[tuple[int, float]]:
    b = len(counts)
    if b < 2:
        return []
    pos_bins = sum(1 for c in counts if c > 0.0)
    total = math.fsum(counts)
    if total <= 0.0 or pos_bins < 2:
        return []

    mu_t = math.fsum(c * x for c, x in zip(counts, centers)) / total
    var_t = math.fsum(c * ((x - mu_t) ** 2) for c, x in zip(counts, centers)) / total
    if var_t <= 0.0:
        return []

    results: list[tuple[int, float]] = []
    for s in range(b - 1):
        edge = edges[s + 1]
        if edge < lo or edge > hi:
            continue
        n0 = math.fsum(counts[: s + 1])
        n1 = math.fsum(counts[s + 1 :])
        if n0 <= 0.0 or n1 <= 0.0:
            continue
        m0 = math.fsum(counts[i] * centers[i] for i in range(s + 1)) / n0
        m1 = math.fsum(counts[i] * centers[i] for i in range(s + 1, b)) / n1
        p0 = n0 / total
        p1 = n1 / total
        eta = (p0 * p1 * ((m0 - m1) ** 2)) / var_t
        results.append((int(s), float(eta)))
    return results


def bmax_otsu(payload: dict) -> dict:
    if not isinstance(payload, dict):
        raise ValueError("payload must be a dict")

    raw_edges = payload.get("bin_edges")
    raw_tiles = payload.get("tiles")
    bmax_cutoff = payload.get("bmax_cutoff")
    threshold_range = payload.get("threshold_range")

    if raw_edges is None or len(raw_edges) < 2:
        raise ValueError("bin_edges must have at least 2 elements")
    edges = [float(e) for e in raw_edges]
    if any(not math.isfinite(e) for e in edges):
        raise ValueError("bin_edges must be finite")
    for i in range(len(edges) - 1):
        if not (edges[i] < edges[i + 1]):
            raise ValueError("bin_edges must be strictly increasing")

    b = len(edges) - 1
    if not raw_tiles or len(raw_tiles) < 1:
        raise ValueError("tiles must be a non-empty list")

    if bmax_cutoff is None or not math.isfinite(float(bmax_cutoff)):
        raise ValueError("bmax_cutoff must be finite")
    cutoff = float(bmax_cutoff)
    if not (0.0 < cutoff < 1.0):
        raise ValueError("bmax_cutoff must be in (0, 1)")

    if threshold_range is None or len(threshold_range) != 2:
        raise ValueError("threshold_range must have 2 elements")
    lo, hi = float(threshold_range[0]), float(threshold_range[1])
    if not (math.isfinite(lo) and math.isfinite(hi) and lo <= hi):
        raise ValueError("threshold_range must be finite with lo <= hi")

    centers = [(edges[i] + edges[i + 1]) / 2.0 for i in range(b)]

    tile_bmax: list[float | None] = []
    selected_tiles: list[int] = []
    parsed_counts: list[list[float]] = []

    for idx, tile in enumerate(raw_tiles):
        t_counts_raw = tile.get("counts")
        valid_pixels = tile.get("valid_pixels")
        tile_pixels = tile.get("tile_pixels")

        if t_counts_raw is None or len(t_counts_raw) != b:
            raise ValueError(f"tile {idx} counts length mismatch")
        t_counts = [float(c) for c in t_counts_raw]
        if any((not math.isfinite(c)) or c < 0.0 for c in t_counts):
            raise ValueError(f"tile {idx} counts must be finite and nonnegative")

        if (
            valid_pixels is None
            or tile_pixels is None
            or isinstance(valid_pixels, bool)
            or isinstance(tile_pixels, bool)
        ):
            raise ValueError(f"tile {idx} valid_pixels/tile_pixels invalid")
        vp = int(valid_pixels)
        tp = int(tile_pixels)
        if tp <= 0 or vp < 0 or vp > tp:
            raise ValueError(f"tile {idx} pixel counts out of range")

        parsed_counts.append(t_counts)

        if 2 * vp < tp:
            tile_bmax.append(None)
            continue

        etas = _compute_candidate_etas(t_counts, edges, centers, lo, hi)
        if not etas:
            tile_bmax.append(None)
            continue

        bmax_val = float(max(eta for _, eta in etas))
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
        math.fsum(parsed_counts[idx][bin_i] for idx in selected_tiles)
        for bin_i in range(b)
    ]
    pooled_etas = _compute_candidate_etas(pooled, edges, centers, lo, hi)
    if not pooled_etas:
        return {
            "status": "NO_BIMODAL_TILE",
            "tile_bmax": tile_bmax,
            "selected_tiles": [],
            "split_index": None,
            "threshold": None,
            "criterion": None,
        }

    eta_max = max(eta for _, eta in pooled_etas)
    best_s, best_eta = pooled_etas[0]
    for s, eta in pooled_etas:
        if eta >= eta_max - 1e-12:
            best_s, best_eta = int(s), float(eta)
            break

    return {
        "status": "OK",
        "tile_bmax": tile_bmax,
        "selected_tiles": [int(i) for i in selected_tiles],
        "split_index": int(best_s),
        "threshold": float(edges[best_s + 1]),
        "criterion": float(best_eta),
    }


def _tile_region(cfg: dict, row: int, col: int, size: int):
    import ee

    tr = cfg["window_transform"]
    x0 = tr[2] + col * tr[0]
    x1 = x0 + size * tr[0]
    y1 = tr[5] + row * tr[4]
    y0 = y1 + size * tr[4]
    xmin, xmax = (x0, x1) if x0 <= x1 else (x1, x0)
    ymin, ymax = (y0, y1) if y0 <= y1 else (y1, y0)
    return ee.Geometry.Rectangle(
        [xmin, ymin, xmax, ymax],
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


def _get_info_with_retry(computed_obj, max_attempts: int = 6):
    for attempt in range(max_attempts):
        try:
            return computed_obj.getInfo()
        except Exception:
            if attempt + 1 >= max_attempts:
                raise
            time.sleep(2.0 * (attempt + 1))


def _save_raster_with_retry(rio, image, name: str, max_attempts: int = 6) -> dict:
    for attempt in range(max_attempts):
        try:
            return rio.save_raster(image, name)
        except Exception:
            if attempt + 1 >= max_attempts or (Path("outputs") / f"{name}.tif").exists():
                raise
            time.sleep(3.0 * (attempt + 1))
    raise RuntimeError(f"Failed to save raster {name}")


def _parse_fixed_histogram(
    raw,
    hist_min: float = -40.0,
    hist_max: float = 10.0,
    n_bins: int = 256,
) -> list[int]:
    if raw is None or raw == []:
        return [0] * n_bins
    if not isinstance(raw, (list, tuple)) or len(raw) > n_bins:
        raise ValueError("Malformed non-empty histogram result")
    counts = [0] * n_bins
    seen: set[int] = set()
    step = (hist_max - hist_min) / n_bins
    for entry in raw:
        if not isinstance(entry, (list, tuple)) or len(entry) != 2:
            raise ValueError("Malformed histogram entry")
        left, count = entry[0], entry[1]
        if left is None or count is None:
            raise ValueError("Malformed histogram entry values")
        left_f = float(left)
        count_f = float(count)
        if not (math.isfinite(left_f) and math.isfinite(count_f)) or count_f < 0:
            raise ValueError("Invalid histogram entry numbers")
        idx = int(round((left_f - hist_min) * n_bins / (hist_max - hist_min)))
        if idx < 0 or idx >= n_bins:
            raise ValueError("Histogram bin index out of range")
        expected_left = hist_min + idx * step
        if abs(left_f - expected_left) > 1e-5:
            raise ValueError("Histogram bin edge alignment mismatch")
        if idx in seen:
            raise ValueError("Duplicate histogram bin")
        seen.add(idx)
        counts[idx] = int(round(count_f))
    return counts


def _analyse_date(image, cfg: dict):
    import ee

    hist_cfg = cfg.get("histogram", {})
    hist_min = float(hist_cfg.get("min", -40))
    hist_max = float(hist_cfg.get("max", 10))
    n_bins = int(hist_cfg.get("bins", 256))
    tile_size = int(cfg.get("tile_size", 512))
    width = int(cfg.get("width", 4096))
    height = int(cfg.get("height", 4096))
    n_rows = height // tile_size
    n_cols = width // tile_size
    tile_pixels = tile_size * tile_size

    bin_edges = [
        hist_min + i * (hist_max - hist_min) / n_bins for i in range(n_bins + 1)
    ]

    hist_reducer = ee.Reducer.fixedHistogram(
        hist_min, hist_max, n_bins, False
    ).unweighted()
    count_reducer = ee.Reducer.count().unweighted()

    tiles_payload: list[dict] = []
    tile_valid_pixels: list[int] = []

    for i in range(n_rows):
        for j in range(n_cols):
            geom = _tile_region(cfg, i * tile_size, j * tile_size, tile_size)
            r_args = _reduction_args(cfg, geom)

            raw_hist_dict = _get_info_with_retry(
                image.reduceRegion(reducer=hist_reducer, **r_args)
            )
            raw_count_dict = _get_info_with_retry(
                image.reduceRegion(reducer=count_reducer, **r_args)
            )

            raw_hist = None if raw_hist_dict is None else raw_hist_dict.get("VV")
            raw_count = None if raw_count_dict is None else raw_count_dict.get("VV")

            counts = _parse_fixed_histogram(raw_hist, hist_min, hist_max, n_bins)
            valid_px = 0 if raw_count is None else int(round(float(raw_count)))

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
        "bmax_cutoff": float(cfg.get("bmax_cutoff", 0.65)),
        "threshold_range": [
            float(cfg["threshold_range"][0]),
            float(cfg["threshold_range"][1]),
        ],
    }
    bo_res = bmax_otsu(payload)

    selected_tiles = [int(idx) for idx in bo_res["selected_tiles"]]
    if selected_tiles and bo_res["status"] == "OK":
        pooled_counts = [
            int(sum(int(tiles_payload[idx]["counts"][b]) for idx in selected_tiles))
            for b in range(n_bins)
        ]
    else:
        pooled_counts = [0] * n_bins

    status = str(bo_res["status"])
    threshold = (
        float(bo_res["threshold"])
        if (status == "OK" and bo_res["threshold"] is not None)
        else None
    )
    split_index = (
        int(bo_res["split_index"])
        if (status == "OK" and bo_res["split_index"] is not None)
        else None
    )
    criterion = (
        float(bo_res["criterion"])
        if (status == "OK" and bo_res["criterion"] is not None)
        else None
    )

    if status == "OK" and threshold is not None:
        water = image.lt(threshold)
    else:
        water = image.multiply(0).updateMask(ee.Image(0))

    date_result = {
        "status": status,
        "tile_valid_pixels": [int(v) for v in tile_valid_pixels],
        "tile_bmax": [
            None if v is None else float(v) for v in bo_res["tile_bmax"]
        ],
        "selected_tiles": selected_tiles if status == "OK" else [],
        "split_index": split_index,
        "threshold": threshold,
        "criterion": criterion,
        "pooled_histogram_counts": pooled_counts,
    }
    return date_result, water


def main() -> None:
    cfg = json.loads(Path("task.json").read_text(encoding="utf-8"))
    import runner_io_s24 as rio
    import ee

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
        "pre_water": _save_raster_with_retry(rio, water["pre"], "pre_water"),
        "post_water": _save_raster_with_retry(rio, water["post"], "post_water"),
        "flood": _save_raster_with_retry(rio, flood, "flood"),
    }

    both_ok = (
        dates["pre"]["status"] == "OK"
        and dates["post"]["status"] == "OK"
        and all(
            isinstance(outputs.get(k), dict)
            and outputs[k].get("status") == "completed"
            for k in ("pre_water", "post_water", "flood")
        )
    )
    top_status = "OK" if both_ok else "NO_BIMODAL_TILE"

    result = {
        "status": top_status,
        "pre": dates["pre"],
        "post": dates["post"],
        "outputs": outputs,
    }
    Path("result.json").write_text(
        json.dumps(result, allow_nan=False, indent=2),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
