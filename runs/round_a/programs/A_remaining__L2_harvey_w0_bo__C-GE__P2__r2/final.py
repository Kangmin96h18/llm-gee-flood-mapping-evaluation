import json
import time
from pathlib import Path
import numpy as np
import ee
import runner_io_main as rio


def _compute_eta_candidates(counts, edges, lo, hi):
    B = len(edges) - 1
    if len(counts) != B or B < 2:
        return {}
    c = [float(v) for v in counts]
    pos_bins = sum(1 for v in c if v > 0.0)
    total = sum(c)
    if total <= 0.0 or pos_bins < 2:
        return {}

    centres = [0.5 * (float(edges[i]) + float(edges[i + 1])) for i in range(B)]
    mean_t = sum(c[i] * centres[i] for i in range(B)) / total
    var_t = sum(c[i] * ((centres[i] - mean_t) ** 2) for i in range(B)) / total
    if var_t <= 0.0:
        return {}

    cum_count = 0.0
    cum_weighted = 0.0
    total_weighted = sum(c[i] * centres[i] for i in range(B))
    etas = {}

    for s in range(B - 1):
        cum_count += c[s]
        cum_weighted += c[s] * centres[s]
        thr = float(edges[s + 1])
        if lo <= thr <= hi:
            n0 = cum_count
            n1 = total - cum_count
            if n0 > 0.0 and n1 > 0.0:
                p0 = n0 / total
                p1 = n1 / total
                m0 = cum_weighted / n0
                m1 = (total_weighted - cum_weighted) / n1
                eta = (p0 * p1 * ((m0 - m1) ** 2)) / var_t
                etas[s] = float(eta)
    return etas


def bmax_otsu(payload):
    edges = [float(e) for e in payload["bin_edges"]]
    B = len(edges) - 1
    tiles = payload["tiles"]
    bmax_cutoff = float(payload["bmax_cutoff"])
    lo, hi = float(payload["threshold_range"][0]), float(payload["threshold_range"][1])

    tile_bmax = []
    selected_tiles = []

    for idx, tile in enumerate(tiles):
        valid_pixels = int(tile["valid_pixels"])
        tile_pixels = int(tile["tile_pixels"])
        counts = tile["counts"]
        if 2 * valid_pixels < tile_pixels:
            tile_bmax.append(None)
            continue
        etas = _compute_eta_candidates(counts, edges, lo, hi)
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

    pooled = [0.0] * B
    for idx in selected_tiles:
        t_counts = tiles[idx]["counts"]
        for b in range(B):
            pooled[b] += float(t_counts[b])

    pooled_etas = _compute_eta_candidates(pooled, edges, lo, hi)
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
    chosen_s = min(s for s, val in pooled_etas.items() if val >= eta_max - 1e-12)
    return {
        "status": "OK",
        "tile_bmax": tile_bmax,
        "selected_tiles": [int(i) for i in selected_tiles],
        "split_index": int(chosen_s),
        "threshold": float(edges[chosen_s + 1]),
        "criterion": float(pooled_etas[chosen_s]),
    }


def tile_region(cfg, tile_row, tile_col, tile_size):
    tr = cfg["window_transform"]
    col0 = tile_col * tile_size
    row0 = tile_row * tile_size
    left = tr[2] + col0 * tr[0]
    top = tr[5] + row0 * tr[4]
    right = left + tile_size * tr[0]
    bottom = top + tile_size * tr[4]
    return ee.Geometry.Rectangle(
        [left, bottom, right, top],
        proj=ee.Projection(cfg["crs"]),
        geodesic=False,
    )


def reduction_args(cfg, geometry):
    return {
        "geometry": geometry,
        "crs": cfg["crs"],
        "crsTransform": cfg["window_transform"],
        "maxPixels": int(cfg.get("max_pixels", 100000000)),
        "tileScale": int(cfg.get("tile_scale", 4)),
        "bestEffort": False,
    }


def get_info_with_retry(ee_obj, max_retries=6):
    for attempt in range(max_retries):
        try:
            return ee_obj.getInfo()
        except Exception:
            if attempt + 1 == max_retries:
                raise
            time.sleep(1.5 * (2 ** attempt))


def parse_histogram(raw, h_min, h_max, h_bins):
    if raw is None:
        return [0] * h_bins
    if not isinstance(raw, list):
        raise ValueError("Malformed histogram result")
    if len(raw) == 0:
        return [0] * h_bins
    counts = [0] * h_bins
    step = (h_max - h_min) / h_bins
    for entry in raw:
        if not isinstance(entry, (list, tuple)) or len(entry) != 2:
            raise ValueError("Malformed histogram bin entry")
        left, cnt = entry
        idx = int(round((float(left) - h_min) / step))
        if idx < 0 or idx >= h_bins:
            raise ValueError(f"Histogram bin index out of range: {idx}")
        counts[idx] = int(round(float(cnt)))
    return counts


def analyse_date(image, cfg):
    h_cfg = cfg["histogram"]
    h_min = float(h_cfg["min"])
    h_max = float(h_cfg["max"])
    h_bins = int(h_cfg["bins"])
    edges = [h_min + i * (h_max - h_min) / h_bins for i in range(h_bins + 1)]

    tile_size = int(cfg.get("tile_size", 512))
    n_rows = int(cfg["height"]) // tile_size
    n_cols = int(cfg["width"]) // tile_size
    tile_pixels = tile_size * tile_size

    hist_reducer = ee.Reducer.fixedHistogram(h_min, h_max, h_bins, False).unweighted()
    count_reducer = ee.Reducer.count().unweighted()

    tile_jobs = []
    for i in range(n_rows):
        for j in range(n_cols):
            geom = tile_region(cfg, i, j, tile_size)
            args = reduction_args(cfg, geom)
            h_dict = image.reduceRegion(reducer=hist_reducer, **args)
            c_dict = image.reduceRegion(reducer=count_reducer, **args)
            tile_jobs.append((h_dict, c_dict))

    raw_tiles = []
    batch_size = 2
    for start in range(0, len(tile_jobs), batch_size):
        chunk = tile_jobs[start : start + batch_size]
        ee_batch = ee.List(
            [ee.Dictionary({"hist": h.get("VV"), "cnt": c.get("VV")}) for h, c in chunk]
        )
        try:
            batch_res = get_info_with_retry(ee_batch, max_retries=4)
            raw_tiles.extend(batch_res)
        except Exception:
            for h, c in chunk:
                h_val = get_info_with_retry(h).get("VV")
                c_val = get_info_with_retry(c).get("VV")
                raw_tiles.append({"hist": h_val, "cnt": c_val})

    tiles_payload = []
    tile_valid_pixels = []
    for item in raw_tiles:
        cnt_raw = item.get("cnt") if item is not None else None
        valid_px = 0 if cnt_raw is None else int(round(float(cnt_raw)))
        counts = parse_histogram(item.get("hist") if item is not None else None, h_min, h_max, h_bins)
        tile_valid_pixels.append(int(valid_px))
        tiles_payload.append(
            {
                "counts": counts,
                "valid_pixels": int(valid_px),
                "tile_pixels": int(tile_pixels),
            }
        )

    payload = {
        "bin_edges": edges,
        "tiles": tiles_payload,
        "bmax_cutoff": float(cfg["bmax_cutoff"]),
        "threshold_range": [float(cfg["threshold_range"][0]), float(cfg["threshold_range"][1])],
    }
    res = bmax_otsu(payload)

    pooled_counts = [0] * h_bins
    if res["status"] == "OK" and res["selected_tiles"]:
        for idx in res["selected_tiles"]:
            t_c = tiles_payload[idx]["counts"]
            for b in range(h_bins):
                pooled_counts[b] += int(t_c[b])
        threshold = float(res["threshold"])
        water = image.lt(threshold)
        date_summary = {
            "status": "OK",
            "tile_valid_pixels": [int(x) for x in tile_valid_pixels],
            "tile_bmax": [None if v is None else float(v) for v in res["tile_bmax"]],
            "selected_tiles": [int(i) for i in res["selected_tiles"]],
            "split_index": int(res["split_index"]),
            "threshold": float(res["threshold"]),
            "criterion": float(res["criterion"]),
            "pooled_histogram_counts": [int(x) for x in pooled_counts],
        }
    else:
        water = image.multiply(0).updateMask(ee.Image(0))
        date_summary = {
            "status": "NO_BIMODAL_TILE",
            "tile_valid_pixels": [int(x) for x in tile_valid_pixels],
            "tile_bmax": [None if v is None else float(v) for v in res["tile_bmax"]],
            "selected_tiles": [],
            "split_index": None,
            "threshold": None,
            "criterion": None,
            "pooled_histogram_counts": [0] * h_bins,
        }

    return date_summary, water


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
        dates[date], water[date] = analyse_date(images[date], cfg)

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
        flood = images["post"].multiply(0).updateMask(ee.Image(0))

    outputs = {
        "pre_water": rio.save_raster(water["pre"], "pre_water"),
        "post_water": rio.save_raster(water["post"], "post_water"),
        "flood": rio.save_raster(flood, "flood"),
    }

    exports_ok = all(
        isinstance(r, dict) and r.get("status") == "completed"
        for r in outputs.values()
    )
    both_ok = dates["pre"]["status"] == "OK" and dates["post"]["status"] == "OK"
    top_status = "OK" if (both_ok and exports_ok) else "NO_BIMODAL_TILE"

    result = {
        "status": top_status,
        "pre": dates["pre"],
        "post": dates["post"],
        "outputs": outputs,
    }
    Path("result.json").write_text(json.dumps(result, allow_nan=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
