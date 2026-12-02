import concurrent.futures
import json
import math
from pathlib import Path
import ee
import runner_io_main as rio


def _clean_float(val):
    if val is None:
        return None
    f = float(val)
    if not math.isfinite(f):
        raise ValueError("Non-finite float encountered")
    return f


def _compute_tile_etas(counts, bin_edges, lo, hi):
    b_len = len(bin_edges) - 1
    if len(counts) != b_len or b_len < 1:
        raise ValueError("Malformed histogram counts or bin_edges")

    f_counts = [float(c) for c in counts]
    if any((not math.isfinite(c)) or c < 0.0 for c in f_counts):
        raise ValueError("Invalid count value")

    pos_bins = sum(1 for c in f_counts if c > 0.0)
    total = sum(f_counts)
    if total <= 0.0 or pos_bins < 2:
        return {}

    centres = [0.5 * (float(bin_edges[i]) + float(bin_edges[i + 1])) for i in range(b_len)]
    mu_t = sum(f_counts[i] * centres[i] for i in range(b_len)) / total
    sigma_t_sq = sum(f_counts[i] * ((centres[i] - mu_t) ** 2) for i in range(b_len)) / total
    if sigma_t_sq <= 0.0:
        return {}

    etas = {}
    for s in range(b_len - 1):
        edge_val = float(bin_edges[s + 1])
        if lo <= edge_val <= hi:
            n0 = sum(f_counts[: s + 1])
            n1 = sum(f_counts[s + 1 :])
            if n0 > 0.0 and n1 > 0.0:
                p0 = n0 / total
                p1 = n1 / total
                m0 = sum(f_counts[i] * centres[i] for i in range(0, s + 1)) / n0
                m1 = sum(f_counts[i] * centres[i] for i in range(s + 1, b_len)) / n1
                eta = (p0 * p1 * ((m0 - m1) ** 2)) / sigma_t_sq
                etas[s] = _clean_float(eta)
    return etas


def bmax_otsu(payload):
    if not isinstance(payload, dict):
        raise ValueError("payload must be a dict")

    bin_edges = [float(e) for e in payload["bin_edges"]]
    if len(bin_edges) < 2 or any(not math.isfinite(e) for e in bin_edges):
        raise ValueError("Invalid bin_edges")
    for i in range(len(bin_edges) - 1):
        if not (bin_edges[i] < bin_edges[i + 1]):
            raise ValueError("bin_edges must be strictly increasing")

    b_len = len(bin_edges) - 1
    tiles = payload["tiles"]
    if not isinstance(tiles, list) or len(tiles) == 0:
        raise ValueError("tiles must be a non-empty list")

    bmax_cutoff = float(payload["bmax_cutoff"])
    if not (math.isfinite(bmax_cutoff) and 0.0 < bmax_cutoff < 1.0):
        raise ValueError("Invalid bmax_cutoff")

    lo, hi = float(payload["threshold_range"][0]), float(payload["threshold_range"][1])
    if not (math.isfinite(lo) and math.isfinite(hi) and lo <= hi):
        raise ValueError("Invalid threshold_range")

    tile_bmax = []
    selected_tiles = []

    for idx, tile in enumerate(tiles):
        valid_pixels = int(tile["valid_pixels"])
        tile_pixels = int(tile["tile_pixels"])
        counts = tile["counts"]
        if tile_pixels <= 0 or valid_pixels < 0 or valid_pixels > tile_pixels:
            raise ValueError("Invalid valid_pixels or tile_pixels")
        if len(counts) != b_len:
            raise ValueError("Tile counts length mismatch")

        if 2 * valid_pixels < tile_pixels:
            tile_bmax.append(None)
            continue

        etas = _compute_tile_etas(counts, bin_edges, lo, hi)
        if not etas:
            tile_bmax.append(None)
        else:
            bmax_val = _clean_float(max(etas.values()))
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

    pooled_counts = [0.0] * b_len
    for idx in selected_tiles:
        t_counts = tiles[idx]["counts"]
        for b_idx in range(b_len):
            pooled_counts[b_idx] += float(t_counts[b_idx])

    pooled_etas = _compute_tile_etas(pooled_counts, bin_edges, lo, hi)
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
    best_threshold = _clean_float(bin_edges[best_s + 1])
    best_criterion = _clean_float(pooled_etas[best_s])

    return {
        "status": "OK",
        "tile_bmax": tile_bmax,
        "selected_tiles": [int(i) for i in selected_tiles],
        "split_index": int(best_s),
        "threshold": best_threshold,
        "criterion": best_criterion,
    }


def _tile_geometry(cfg, tile_row, tile_col, tile_size):
    tr = cfg["window_transform"]
    row0 = tile_row * tile_size
    col0 = tile_col * tile_size
    left = tr[2] + col0 * tr[0]
    right = tr[2] + (col0 + tile_size) * tr[0]
    top = tr[5] + row0 * tr[4]
    bottom = tr[5] + (row0 + tile_size) * tr[4]
    return ee.Geometry.Rectangle(
        [left, bottom, right, top],
        proj=ee.Projection(cfg["crs"]),
        geodesic=False,
    )


def _parse_histogram(raw_hist, h_min, h_max, h_bins):
    counts = [0] * h_bins
    if raw_hist is None:
        return counts
    if not isinstance(raw_hist, list):
        raise ValueError("Malformed histogram result")
    step = (h_max - h_min) / float(h_bins)
    for entry in raw_hist:
        if not isinstance(entry, (list, tuple)) or len(entry) != 2:
            raise ValueError("Malformed histogram bin entry")
        left, count = entry
        idx = int(round((float(left) - h_min) / step))
        if idx < 0 or idx >= h_bins:
            raise ValueError(f"Histogram bin index out of range: {idx}")
        counts[idx] = int(round(float(count)))
    return counts


def _reduce_single_tile(image, cfg, geom, h_min, h_max, h_bins):
    reducer = (
        ee.Reducer.fixedHistogram(h_min, h_max, h_bins, False)
        .unweighted()
        .combine(ee.Reducer.count().unweighted(), sharedInputs=True)
    )
    res = image.reduceRegion(
        reducer=reducer,
        geometry=geom,
        crs=cfg["crs"],
        crsTransform=cfg["window_transform"],
        maxPixels=int(cfg.get("max_pixels", 100000000)),
        tileScale=int(cfg.get("tile_scale", 4)),
        bestEffort=False,
    ).getInfo()

    raw_hist = res.get("VV_histogram")
    raw_count = res.get("VV_count")
    counts = _parse_histogram(raw_hist, h_min, h_max, h_bins)
    valid_pixels = 0 if raw_count is None else int(round(float(raw_count)))
    return counts, valid_pixels


def _analyse_date(image, cfg):
    h_cfg = cfg["histogram"]
    h_min = float(h_cfg["min"])
    h_max = float(h_cfg["max"])
    h_bins = int(h_cfg["bins"])
    bin_edges = [h_min + i * (h_max - h_min) / float(h_bins) for i in range(h_bins + 1)]

    tile_size = int(cfg.get("tile_size", 512))
    n_rows = int(cfg["height"]) // tile_size
    n_cols = int(cfg["width"]) // tile_size
    tile_pixels = tile_size * tile_size

    geoms = [
        _tile_geometry(cfg, r, c, tile_size)
        for r in range(n_rows)
        for c in range(n_cols)
    ]

    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as executor:
        futures = [
            executor.submit(_reduce_single_tile, image, cfg, geom, h_min, h_max, h_bins)
            for geom in geoms
        ]
        results = [f.result() for f in futures]

    tiles_payload = []
    tile_valid_pixels = []
    for counts, valid_pixels in results:
        tile_valid_pixels.append(int(valid_pixels))
        tiles_payload.append(
            {
                "counts": [int(c) for c in counts],
                "valid_pixels": int(valid_pixels),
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

    selected_tiles = [int(i) for i in bo_res["selected_tiles"]]
    pooled_histogram_counts = [0] * h_bins
    for idx in selected_tiles:
        t_counts = tiles_payload[idx]["counts"]
        for b_idx in range(h_bins):
            pooled_histogram_counts[b_idx] += int(t_counts[b_idx])

    date_summary = {
        "status": str(bo_res["status"]),
        "tile_valid_pixels": tile_valid_pixels,
        "tile_bmax": [None if v is None else _clean_float(v) for v in bo_res["tile_bmax"]],
        "selected_tiles": selected_tiles,
        "split_index": None if bo_res["split_index"] is None else int(bo_res["split_index"]),
        "threshold": None if bo_res["threshold"] is None else _clean_float(bo_res["threshold"]),
        "criterion": None if bo_res["criterion"] is None else _clean_float(bo_res["criterion"]),
        "pooled_histogram_counts": pooled_histogram_counts,
    }

    if date_summary["status"] == "OK" and date_summary["threshold"] is not None:
        water_img = image.lt(date_summary["threshold"])
    else:
        water_img = ee.Image.constant(0).updateMask(ee.Image.constant(0))

    return date_summary, water_img


def main():
    cfg = json.loads(Path("task.json").read_text(encoding="utf-8"))
    inputs = rio.get_inputs()
    county = inputs["county_mask"]

    images = {
        date: ee.Image(cfg[date + "_id"]).select("VV").updateMask(county)
        for date in ("pre", "post")
    }

    dates = {}
    water = {}
    for date in ("pre", "post"):
        dates[date], water[date] = _analyse_date(images[date], cfg)

    if dates["pre"]["status"] == "OK" and dates["post"]["status"] == "OK":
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
        flood = (
            water["post"]
            .And(water["pre"].Not())
            .And(permanent.Not())
            .updateMask(known)
            .updateMask(county)
        )
    else:
        flood = ee.Image.constant(0).updateMask(ee.Image.constant(0))

    outputs = {
        "pre_water": rio.save_raster(water["pre"], "pre_water"),
        "post_water": rio.save_raster(water["post"], "post_water"),
        "flood": rio.save_raster(flood, "flood"),
    }

    exports_ok = all(
        isinstance(r, dict) and r.get("status") == "completed"
        for r in outputs.values()
    )
    if dates["pre"]["status"] == "OK" and dates["post"]["status"] == "OK" and exports_ok:
        top_status = "OK"
    else:
        top_status = "NO_BIMODAL_TILE"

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
