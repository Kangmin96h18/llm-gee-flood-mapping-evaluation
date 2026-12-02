import json
import math
import numpy as np


def _compute_eta_candidates(counts, edges, lo, hi):
    """
    Compute candidate splits and their eta values for a histogram.
    Returns a dict mapping split index s -> float(eta(s)), or None if histogram eta is undefined.
    """
    B = len(counts)
    if B < 2:
        return None
    
    c = np.asarray(counts, dtype=np.float64)
    if np.any(c < 0) or not np.all(np.isfinite(c)):
        raise ValueError("Invalid counts in histogram")
        
    pos_bins = int(np.sum(c > 0))
    total_count = float(np.sum(c))
    if total_count <= 0.0 or pos_bins < 2:
        return None

    edges_arr = np.asarray(edges, dtype=np.float64)
    centres = 0.5 * (edges_arr[:-1] + edges_arr[1:])

    mean_total = float(np.sum(c * centres) / total_count)
    var_total = float(np.sum(c * ((centres - mean_total) ** 2)) / total_count)
    if var_total <= 0.0:
        return None

    cum_count = np.cumsum(c)
    cum_sum = np.cumsum(c * centres)

    etas = {}
    for s in range(B - 1):
        thresh = float(edges_arr[s + 1])
        if lo <= thresh <= hi:
            c0 = float(cum_count[s])
            c1 = float(total_count - c0)
            if c0 > 0.0 and c1 > 0.0:
                p0 = c0 / total_count
                p1 = c1 / total_count
                m0 = float(cum_sum[s]) / c0
                m1 = float(cum_sum[-1] - cum_sum[s]) / c1
                eta = (p0 * p1 * ((m0 - m1) ** 2)) / var_total
                etas[s] = float(eta)
    return etas


def bmax_otsu(payload):
    if not isinstance(payload, dict):
        raise ValueError("payload must be a dict")

    bin_edges = payload.get("bin_edges")
    tiles = payload.get("tiles")
    bmax_cutoff = payload.get("bmax_cutoff")
    threshold_range = payload.get("threshold_range")

    if bin_edges is None or len(bin_edges) < 2:
        raise ValueError("bin_edges must have at least 2 elements")
    edges = [float(x) for x in bin_edges]
    if not all(math.isfinite(x) for x in edges):
        raise ValueError("bin_edges must be finite")
    for i in range(len(edges) - 1):
        if not (edges[i] < edges[i + 1]):
            raise ValueError("bin_edges must be strictly increasing")

    B = len(edges) - 1

    if not tiles or not isinstance(tiles, (list, tuple)):
        raise ValueError("tiles must be a non-empty list")

    if bmax_cutoff is None or not (0.0 < float(bmax_cutoff) < 1.0) or not math.isfinite(float(bmax_cutoff)):
        raise ValueError("0 < bmax_cutoff < 1 required")
    cutoff = float(bmax_cutoff)

    if threshold_range is None or len(threshold_range) != 2:
        raise ValueError("threshold_range must be [lo, hi]")
    lo, hi = float(threshold_range[0]), float(threshold_range[1])
    if not (math.isfinite(lo) and math.isfinite(hi)) or lo > hi:
        raise ValueError("Invalid threshold_range")

    tile_bmax = []
    selected_tiles = []

    for idx, t in enumerate(tiles):
        counts = t.get("counts")
        valid_pixels = t.get("valid_pixels")
        tile_pixels = t.get("tile_pixels")

        if counts is None or len(counts) != B:
            raise ValueError(f"Tile {idx} counts length mismatch")
        if isinstance(valid_pixels, bool) or not isinstance(valid_pixels, (int, np.integer)):
            raise ValueError(f"Tile {idx} valid_pixels must be integer")
        if isinstance(tile_pixels, bool) or not isinstance(tile_pixels, (int, np.integer)):
            raise ValueError(f"Tile {idx} tile_pixels must be integer")

        vp = int(valid_pixels)
        tp = int(tile_pixels)
        if tp <= 0 or vp < 0 or vp > tp:
            raise ValueError(f"Tile {idx} invalid pixel counts")

        c_arr = [float(x) for x in counts]
        if not all(math.isfinite(x) and x >= 0.0 for x in c_arr):
            raise ValueError(f"Tile {idx} counts must be finite and nonnegative")

        if 2 * vp < tp:
            tile_bmax.append(None)
            continue

        etas = _compute_eta_candidates(c_arr, edges, lo, hi)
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

    pooled_counts = np.zeros(B, dtype=np.float64)
    for idx in selected_tiles:
        pooled_counts += np.asarray(tiles[idx]["counts"], dtype=np.float64)

    pooled_etas = _compute_eta_candidates(pooled_counts, edges, lo, hi)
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
    best_s = None
    for s in sorted(pooled_etas.keys()):
        if pooled_etas[s] >= eta_max - 1e-12:
            best_s = int(s)
            break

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


def _parse_histogram(raw_hist, expected_bins):
    if raw_hist is None:
        return [0] * expected_bins
    if isinstance(raw_hist, dict):
        raw_hist = raw_hist.get("histogram", [])
    if not isinstance(raw_hist, list):
        raise ValueError(f"Malformed histogram type: {type(raw_hist)}")
    if len(raw_hist) == 0:
        return [0] * expected_bins
    if len(raw_hist) != expected_bins:
        raise ValueError(f"Histogram bin count mismatch: {len(raw_hist)} != {expected_bins}")
    counts = []
    for row in raw_hist:
        if not isinstance(row, (list, tuple)) or len(row) < 2:
            raise ValueError("Malformed histogram row")
        cnt = row[1]
        if cnt is None or not math.isfinite(float(cnt)) or float(cnt) < 0:
            raise ValueError(f"Invalid histogram count: {cnt}")
        if float(cnt).is_integer():
            counts.append(int(round(float(cnt))))
        else:
            counts.append(float(cnt))
    return counts


def _extract_ date_stats(ee, vv_masked, crs, window_transform, width, height, tile_size, hist_min, hist_max, hist_bins, max_pixels, tile_scale):
    num_tiles_y = height // tile_size
    num_tiles_x = width // tile_size
    
    a, b, c, d, e, f = window_transform
    proj = ee.Projection(crs)

    features = []
    for i in range(num_tiles_y):
        for j in range(num_tiles_x):
            tile_id = i * num_tiles_x + j
            col0 = j * tile_size
            col1 = (j + 1) * tile_size
            row0 = i * tile_size
            row1 = (i + 1) * tile_size

            x0 = c + col0 * a
            x1 = c + col1 * a
            y0 = f + row0 * e
            y1 = f + row1 * e

            xmin, xmax = min(x0, x1), max(x0, x1)
            ymin, ymax = min(y0, y1), max(y0, y1)

            rect = ee.Geometry.Rectangle([xmin, ymin, xmax, ymax], proj=proj, geodesic=False)
            feat = ee.Feature(rect, {"tile_id": tile_id})
            features.append(feat)

    fc = ee.FeatureCollection(features)

    reducer = ee.Reducer.fixedHistogram(hist_min, hist_max, hist_bins, False).unweighted().combine(
        reducer2=ee.Reducer.count().unweighted(),
        sharedInputs=True
    )

    def reduce_tile(feat):
        stats = vv_masked.reduceRegion(
            reducer=reducer,
            geometry=feat.geometry(),
            crs=crs,
            crsTransform=window_transform,
            maxPixels=max_pixels,
            tileScale=tile_scale,
            bestEffort=False
        )
        return feat.set(stats)

    reduced_fc = fc.map(reduce_tile).getInfo()
    props_by_id = {}
    for feat in reduced_fc.get("features", []):
        p = feat.get("properties", {})
        tid = int(p["tile_id"])
        props_by_id[tid] = p

    tile_pixels = tile_size * tile_size
    tiles_payload = []
    tile_valid_pixels = []

    for tid in range(num_tiles_y * num_tiles_x):
        p = props_by_id.get(tid, {})
        hist_raw = p.get("VV_histogram", p.get("histogram", None))
        cnt_raw = p.get("VV_count", p.get("count", 0))
        if cnt_raw is None:
            cnt_raw = 0
        vp = int(round(float(cnt_raw)))
        counts = _parse_histogram(hist_raw, hist_bins)
        tile_valid_pixels.append(vp)
        tiles_payload.append({
            "counts": counts,
            "valid_pixels": vp,
            "tile_pixels": tile_pixels
        })

    return tiles_payload, tile_valid_pixels


def _run_main():
    import ee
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

    crs = task["crs"]
    window_transform = task["window_transform"]
    width = int(task["width"])
    height = int(task["height"])
    pre_id = task["pre_id"]
    post_id = task["post_id"]
    hist_cfg = task["histogram"]
    hist_min = float(hist_cfg["min"])
    hist_max = float(hist_cfg["max"])
    hist_bins = int(hist_cfg["bins"])
    max_pixels = int(task["max_pixels"])
    tile_scale = int(task["tile_scale"])
    threshold_range = [float(x) for x in task["threshold_range"]]
    tile_size = int(task.get("tile_size", 512))
    bmax_cutoff = float(task.get("bmax_cutoff", 0.65))

    bin_edges = [hist_min + i * ((hist_max - hist_min) / hist_bins) for i in range(hist_bins + 1)]

    county_bool = county_mask.mask().And(county_mask.eq(1))

    pre_vv = ee.Image(pre_id).select("VV").updateMask(county_bool)
    post_vv = ee.Image(post_id).select("VV").updateMask(county_bool)

    pre_tiles, pre_valid_pixels = _extract_date_stats(
        ee, pre_vv, crs, window_transform, width, height, tile_size,
        hist_min, hist_max, hist_bins, max_pixels, tile_scale
    )
    post_tiles, post_valid_pixels = _extract_date_stats(
        ee, post_vv, crs, window_transform, width, height, tile_size,
        hist_min, hist_max, hist_bins, max_pixels, tile_scale
    )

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

    pre_res = bmax_otsu(pre_payload)
    post_res = bmax_otsu(post_payload)

    def _compute_pooled_counts(tiles, selected_indices, bins):
        if not selected_indices:
            return [0] * bins
        pooled = [0] * bins
        for idx in selected_indices:
            t_counts = tiles[idx]["counts"]
            for b_i in range(bins):
                pooled[b_i] += t_counts[b_i]
        return [int(round(x)) if float(x).is_integer() else float(x) for x in pooled]

    pre_pooled = _compute_pooled_counts(pre_tiles, pre_res["selected_tiles"], hist_bins)
    post_pooled = _compute_pooled_counts(post_tiles, post_res["selected_tiles"], hist_bins)

    empty_masked = ee.Image.constant(0).updateMask(ee.Image.constant(0))

    if pre_res["status"] == "OK":
        pre_water_img = pre_vv.lt(pre_res["threshold"]).rename("pre_water")
    else:
        pre_water_img = empty_masked.rename("pre_water")

    if post_res["status"] == "OK":
        post_water_img = post_vv.lt(post_res["threshold"]).rename("post_water")
    else:
        post_water_img = empty_masked.rename("post_water")

    wc_mask = jrc_waterclass.mask()
    wc_unmasked = jrc_waterclass.unmask(0)
    vo_mask = jrc_valid_obs.mask()
    vo_unmasked = jrc_valid_obs.unmask(0)

    wc_in_123 = wc_mask.And(
        wc_unmasked.eq(1).Or(wc_unmasked.eq(2)).Or(wc_unmasked.eq(3))
    )
    wc_masked_vo_pos = wc_mask.Not().And(vo_mask).And(vo_unmasked.gt(0))
    jrc_known = wc_in_123.Or(wc_masked_vo_pos)
    permanent_water = wc_mask.And(wc_unmasked.eq(3))

    if pre_res["status"] == "OK" and post_res["status"] == "OK":
        flood_img = (
            post_water_img.And(pre_water_img.Not())
            .And(permanent_water.Not())
            .updateMask(jrc_known)
            .rename("flood")
        )
    else:
        flood_img = empty_masked.rename("flood")

    receipt_pre = runner_io_main.save_raster(pre_water_img, "pre_water")
    receipt_post = runner_io_main.save_raster(post_water_img, "post_water")
    receipt_flood = runner_io_main.save_raster(flood_img, "flood")

    def _format_date_dict(res, valid_pixels, pooled_counts):
        return {
            "status": str(res["status"]),
            "tile_valid_pixels": [int(x) for x in valid_pixels],
            "tile_bmax": [None if x is None else float(x) for x in res["tile_bmax"]],
            "selected_tiles": [int(x) for x in res["selected_tiles"]],
            "split_index": None if res["split_index"] is None else int(res["split_index"]),
            "threshold": None if res["threshold"] is None else float(res["threshold"]),
            "criterion": None if res["criterion"] is None else float(res["criterion"]),
            "pooled_histogram_counts": pooled_counts,
        }

    top_status = "OK" if (pre_res["status"] == "OK" and post_res["status"] == "OK") else "NO_BIMODAL_TILE"

    result_data = {
        "status": top_status,
        "pre": _format_date_dict(pre_res, pre_valid_pixels, pre_pooled),
        "post": _format_date_dict(post_res, post_valid_pixels, post_pooled),
        "outputs": {
            "pre_water": receipt_pre,
            "post_water": receipt_post,
            "flood": receipt_flood,
        }
    }

    with open("result.json", "w", encoding="utf-8") as f:
        json.dump(result_data, f, ensure_ascii=False, indent=2, allow_nan=False)


if __name__ == "__main__":
    _run_main()
