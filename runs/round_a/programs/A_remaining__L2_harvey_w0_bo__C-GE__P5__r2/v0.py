import json
import math
from pathlib import Path
import ee
import runner_io_main as rio


def _compute_histogram_etas(counts, bin_edges, lo, hi):
    b_count = len(bin_edges) - 1
    if b_count < 2 or len(counts) != b_count:
        return {}
    f_counts = [float(c) for c in counts]
    pos_bins = sum(1 for c in f_counts if c > 0.0)
    total = sum(f_counts)
    if total <= 0.0 or pos_bins < 2:
        return {}
    centres = [(float(bin_edges[i]) + float(bin_edges[i + 1])) * 0.5 for i in range(b_count)]
    sum_all = sum(f_counts[i] * centres[i] for i in range(b_count))
    mean_total = sum_all / total
    var_total = sum(f_counts[i] * ((centres[i] - mean_total) ** 2) for i in range(b_count)) / total
    if var_total <= 0.0:
        return {}

    etas = {}
    c0 = 0.0
    sum0 = 0.0
    for s in range(b_count - 1):
        c0 += f_counts[s]
        sum0 += f_counts[s] * centres[s]
        c1 = total - c0
        thresh = float(bin_edges[s + 1])
        if lo <= thresh <= hi and c0 > 0.0 and c1 > 0.0:
            p0 = c0 / total
            p1 = c1 / total
            m0 = sum0 / c0
            m1 = (sum_all - sum0) / c1
            eta = (p0 * p1 * ((m0 - m1) ** 2)) / var_total
            etas[int(s)] = float(eta)
    return etas


def bmax_otsu(payload):
    bin_edges = [float(e) for e in payload["bin_edges"]]
    tiles = payload["tiles"]
    bmax_cutoff = float(payload["bmax_cutoff"])
    lo, hi = float(payload["threshold_range"][0]), float(payload["threshold_range"][1])
    b_count = len(bin_edges) - 1

    tile_bmax = []
    selected_tiles = []

    for idx, tile in enumerate(tiles):
        valid_pixels = int(tile["valid_pixels"])
        tile_pixels = int(tile["tile_pixels"])
        counts = tile["counts"]
        if 2 * valid_pixels >= tile_pixels:
            etas = _compute_histogram_etas(counts, bin_edges, lo, hi)
            if etas:
                bm = float(max(etas.values()))
            else:
                bm = None
        else:
            bm = None
        tile_bmax.append(bm)
        if bm is not None and bm > bmax_cutoff:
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
        sum(float(tiles[idx]["counts"][b]) for idx in selected_tiles)
        for b in range(b_count)
    ]
    pooled_etas = _compute_histogram_etas(pooled_counts, bin_edges, lo, hi)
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
    return {
        "status": "OK",
        "tile_bmax": tile_bmax,
        "selected_tiles": [int(i) for i in selected_tiles],
        "split_index": int(best_s),
        "threshold": float(bin_edges[best_s + 1]),
        "criterion": float(pooled_etas[best_s]),
    }


def _tile_rectangle(cfg, row_idx, col_idx, tile_size):
    tr = cfg["window_transform"]
    row_start = row_idx * tile_size
    col_start = col_idx * tile_size
    left = tr[2] + col_start * tr[0]
    top = tr[5] + row_start * tr[4]
    right = left + tile_size * tr[0]
    bottom = top + tile_size * tr[4]
    return ee.Geometry.Rectangle(
        [left, bottom, right, top],
        proj=ee.Projection(cfg["crs"]),
        geodesic=False,
    )


def _reduction_args(cfg, geometry):
    return {
        "geometry": geometry,
        "crs": cfg["crs"],
        "crsTransform": cfg["window_transform"],
        "maxPixels": int(cfg.get("max_pixels", 100000000)),
        "tileScale": int(cfg.get("tile_scale", 4)),
        "bestEffort": False,
    }


def _parse_histogram(raw, hist_min, hist_max, nbins):
    counts = [0] * nbins
    if raw is None:
        return counts
    if not isinstance(raw, list):
        raise ValueError("Malformed histogram result")
    step = (hist_max - hist_min) / float(nbins)
    for item in raw:
        if not isinstance(item, (list, tuple)) or len(item) != 2:
            raise ValueError("Malformed histogram entry")
        left, cnt = item
        idx = int(round((float(left) - hist_min) / step))
        if idx < 0 or idx >= nbins or cnt is None or float(cnt) < 0:
            raise ValueError("Histogram bin out of bounds or negative count")
        counts[idx] = int(round(float(cnt)))
    return counts


def _analyse_date(image, cfg):
    hist_cfg = cfg["histogram"]
    hist_min = float(hist_cfg["min"])
    hist_max = float(hist_cfg["max"])
    nbins = int(hist_cfg["bins"])
    tile_size = int(cfg.get("tile_size", 512))
    n_rows = int(cfg["height"]) // tile_size
    n_cols = int(cfg["width"]) // tile_size
    tile_pixels = tile_size * tile_size

    hist_reducer = ee.Reducer.fixedHistogram(hist_min, hist_max, nbins, False).unweighted()
    count_reducer = ee.Reducer.count().unweighted()

    coords = [(i, j) for i in range(n_rows) for j in range(n_cols)]
    tiles_data = []
    batch_size = 4
    for start in range(0, len(coords), batch_size):
        batch = coords[start:start + batch_size]
        req_list = []
        for i, j in batch:
            geom = _tile_rectangle(cfg, i, j, tile_size)
            r_args = _reduction_args(cfg, geom)
            req_list.append(
                ee.Dictionary({
                    "hist": image.reduceRegion(reducer=hist_reducer, **r_args).get("VV"),
                    "count": image.reduceRegion(reducer=count_reducer, **r_args).get("VV"),
                })
            )
        batch_info = ee.List(req_list).getInfo()
        for item in batch_info:
            raw_hist = item.get("hist") if item is not None else None
            raw_cnt = item.get("count") if item is not None else 0
            counts = _parse_histogram(raw_hist, hist_min, hist_max, nbins)
            valid_pixels = int(round(float(raw_cnt))) if raw_cnt is not None else 0
            tiles_data.append({
                "counts": counts,
                "valid_pixels": valid_pixels,
                "tile_pixels": tile_pixels,
            })

    bin_edges = [hist_min + i * (hist_max - hist_min) / float(nbins) for i in range(nbins + 1)]
    payload = {
        "bin_edges": bin_edges,
        "tiles": tiles_data,
        "bmax_cutoff": float(cfg["bmax_cutoff"]),
        "threshold_range": [float(cfg["threshold_range"][0]), float(cfg["threshold_range"][1])],
    }
    bo_res = bmax_otsu(payload)

    selected = bo_res["selected_tiles"]
    if selected:
        pooled_counts = [
            int(sum(tiles_data[idx]["counts"][b] for idx in selected))
            for b in range(nbins)
        ]
    else:
        pooled_counts = [0] * nbins

    if bo_res["status"] == "OK" and bo_res["threshold"] is not None:
        water = image.lt(float(bo_res["threshold"]))
    else:
        water = image.multiply(0).updateMask(ee.Image(0))

    date_json = {
        "status": str(bo_res["status"]),
        "tile_valid_pixels": [int(t["valid_pixels"]) for t in tiles_data],
        "tile_bmax": [float(v) if v is not None else None for v in bo_res["tile_bmax"]],
        "selected_tiles": [int(idx) for idx in selected],
        "split_index": int(bo_res["split_index"]) if bo_res["split_index"] is not None else None,
        "threshold": float(bo_res["threshold"]) if bo_res["threshold"] is not None else None,
        "criterion": float(bo_res["criterion"]) if bo_res["criterion"] is not None else None,
        "pooled_histogram_counts": pooled_counts,
    }
    return date_json, water


def main():
    cfg = json.loads(Path("task.json").read_text(encoding="utf-8"))
    inputs = rio.get_inputs()
    county = inputs["county_mask"]

    images = {
        date: ee.Image(cfg[date + "_id"]).select("VV").toDouble().updateMask(county)
        for date in ("pre", "post")
    }
    dates, water = {}, {}
    for date in ("pre", "post"):
        dates[date], water[date] = _analyse_date(images[date], cfg)

    wc, obs = inputs["jrc_waterclass"], inputs["jrc_valid_obs"]
    known = (
        wc.eq(1).Or(wc.eq(2)).Or(wc.eq(3)).unmask(0)
        .Or(wc.mask().Not().And(obs.gt(0)).unmask(0))
    )
    permanent = wc.eq(3).unmask(0)

    if dates["pre"]["status"] == "OK" and dates["post"]["status"] == "OK":
        flood = water["post"].And(water["pre"].Not()).And(permanent.Not()).updateMask(known)
    else:
        flood = images["post"].multiply(0).updateMask(ee.Image(0))

    outputs = {
        "pre_water": rio.save_raster(water["pre"], "pre_water"),
        "post_water": rio.save_raster(water["post"], "post_water"),
        "flood": rio.save_raster(flood, "flood"),
    }

    for name, receipt in outputs.items():
        if not isinstance(receipt, dict) or receipt.get("status") != "completed":
            raise RuntimeError(f"Export failed for {name}: {receipt}")

    top_status = (
        "OK"
        if all(dates[d]["status"] == "OK" for d in ("pre", "post"))
        else "NO_BIMODAL_TILE"
    )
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
