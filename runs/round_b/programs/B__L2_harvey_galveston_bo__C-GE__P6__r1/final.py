import json
import math
from pathlib import Path
import ee
import runner_io_s24 as rio


def _compute_otsu_candidates(counts, bin_edges, threshold_range):
    B = len(bin_edges) - 1
    if len(counts) != B:
        raise ValueError("counts length must match len(bin_edges) - 1")
    lo, hi = float(threshold_range[0]), float(threshold_range[1])

    pos_bins = 0
    total = 0.0
    for c in counts:
        fc = float(c)
        if not math.isfinite(fc) or fc < 0.0:
            raise ValueError("invalid count")
        if fc > 0.0:
            pos_bins += 1
        total += fc

    if total == 0.0 or pos_bins < 2:
        return None

    centres = [(float(bin_edges[i]) + float(bin_edges[i + 1])) * 0.5 for i in range(B)]
    mean_total = sum(float(counts[i]) * centres[i] for i in range(B)) / total
    var_total = sum(float(counts[i]) * ((centres[i] - mean_total) ** 2) for i in range(B)) / total
    if var_total <= 0.0 or not math.isfinite(var_total):
        return None

    candidates = []
    w0 = 0.0
    sum0 = 0.0
    sum_total = sum(float(counts[i]) * centres[i] for i in range(B))

    for s in range(B - 1):
        c_s = float(counts[s])
        w0 += c_s
        sum0 += c_s * centres[s]
        w1 = total - w0
        edge_val = float(bin_edges[s + 1])
        if lo <= edge_val <= hi:
            if w0 > 0.0 and w1 > 0.0:
                p0 = w0 / total
                p1 = w1 / total
                m0 = sum0 / w0
                m1 = (sum_total - sum0) / w1
                eta = (p0 * p1 * ((m0 - m1) ** 2)) / var_total
                if math.isfinite(eta):
                    candidates.append((s, edge_val, float(eta)))

    if not candidates:
        return None
    return candidates


def bmax_otsu(payload):
    if not isinstance(payload, dict):
        raise ValueError("payload must be a dict")
    bin_edges = [float(x) for x in payload["bin_edges"]]
    B = len(bin_edges) - 1
    if B < 1:
        raise ValueError("must have at least 1 bin")
    for i in range(B + 1):
        if not math.isfinite(bin_edges[i]):
            raise ValueError("bin edges must be finite")
        if i > 0 and not (bin_edges[i] > bin_edges[i - 1]):
            raise ValueError("bin edges must be strictly increasing")

    tiles = payload["tiles"]
    if not isinstance(tiles, (list, tuple)) or len(tiles) == 0:
        raise ValueError("tiles must be a non-empty list")

    bmax_cutoff = float(payload["bmax_cutoff"])
    if not (math.isfinite(bmax_cutoff) and 0.0 < bmax_cutoff < 1.0):
        raise ValueError("bmax_cutoff must be in (0, 1)")

    tr = payload["threshold_range"]
    lo, hi = float(tr[0]), float(tr[1])
    if not (math.isfinite(lo) and math.isfinite(hi) and lo <= hi):
        raise ValueError("invalid threshold_range")

    tile_bmax = []
    selected_tiles = []
    pooled_counts = [0.0] * B

    for idx, tile in enumerate(tiles):
        counts = tile["counts"]
        if len(counts) != B:
            raise ValueError("tile counts length mismatch")
        valid_pixels = int(tile["valid_pixels"])
        tile_pixels = int(tile["tile_pixels"])
        if tile_pixels <= 0 or valid_pixels < 0 or valid_pixels > tile_pixels:
            raise ValueError("invalid valid_pixels or tile_pixels")

        if 2 * valid_pixels < tile_pixels:
            tile_bmax.append(None)
            continue

        cands = _compute_otsu_candidates(counts, bin_edges, (lo, hi))
        if not cands:
            tile_bmax.append(None)
            continue

        bmax_val = max(c[2] for c in cands)
        tile_bmax.append(float(bmax_val))
        if bmax_val > bmax_cutoff:
            selected_tiles.append(int(idx))
            for b_i in range(B):
                pooled_counts[b_i] += float(counts[b_i])

    if not selected_tiles:
        return {
            "status": "NO_BIMODAL_TILE",
            "tile_bmax": tile_bmax,
            "selected_tiles": [],
            "split_index": None,
            "threshold": None,
            "criterion": None,
        }

    pooled_cands = _compute_otsu_candidates(pooled_counts, bin_edges, (lo, hi))
    if not pooled_cands:
        return {
            "status": "NO_BIMODAL_TILE",
            "tile_bmax": tile_bmax,
            "selected_tiles": [],
            "split_index": None,
            "threshold": None,
            "criterion": None,
        }

    eta_max = max(c[2] for c in pooled_cands)
    chosen = None
    for s, edge_val, eta in pooled_cands:
        if eta >= eta_max - 1e-12:
            chosen = (int(s), float(edge_val), float(eta))
            break

    return {
        "status": "OK",
        "tile_bmax": tile_bmax,
        "selected_tiles": [int(i) for i in selected_tiles],
        "split_index": int(chosen[0]),
        "threshold": float(chosen[1]),
        "criterion": float(chosen[2]),
    }


def region(cfg, row=0, col=0, size=None):
    size = cfg["width"] if size is None else size
    tr = cfg["window_transform"]
    left = tr[2] + col * tr[0]
    top = tr[5] + row * tr[4]
    right = left + size * tr[0]
    bottom = top + size * tr[4]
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


def parse_fixed_histogram(raw, h_min=-40.0, h_max=10.0, n_bins=256):
    counts = [0] * n_bins
    if raw is None:
        return counts
    if not isinstance(raw, list):
        raise ValueError("Malformed histogram: expected list")
    step = (h_max - h_min) / n_bins
    for entry in raw:
        if not isinstance(entry, (list, tuple)) or len(entry) != 2:
            raise ValueError("Malformed histogram entry")
        left, cnt = entry[0], entry[1]
        if left is None or cnt is None:
            raise ValueError("Malformed histogram entry values")
        idx = int(round((float(left) - h_min) / step))
        if idx < 0 or idx >= n_bins or abs((h_min + idx * step) - float(left)) > 1e-6:
            raise ValueError(f"Malformed histogram bin edge: {left}")
        counts[idx] = int(round(float(cnt)))
    return counts


def analyse_date(image, cfg):
    h_cfg = cfg["histogram"]
    h_min = float(h_cfg["min"])
    h_max = float(h_cfg["max"])
    n_bins = int(h_cfg["bins"])
    tile_size = int(cfg.get("tile_size", 512))
    tile_pixels = tile_size * tile_size

    bin_edges = [h_min + i * (h_max - h_min) / n_bins for i in range(n_bins + 1)]
    valid_img = image.multiply(0).add(1).rename("valid")
    hist_reducer = ee.Reducer.fixedHistogram(-40, 10, 256, False).unweighted()
    valid_reducer = ee.Reducer.sum().unweighted()

    tiles_payload = []
    tile_valid_pixels = []
    tile_counts_list = []

    for row in range(0, int(cfg["height"]), tile_size):
        for col in range(0, int(cfg["width"]), tile_size):
            geom = region(cfg, row, col, tile_size)
            args = reduction_args(cfg, geom)
            raw_hist = image.reduceRegion(reducer=hist_reducer, **args).getInfo().get("VV")
            raw_valid = valid_img.reduceRegion(reducer=valid_reducer, **args).getInfo().get("valid")

            counts = parse_fixed_histogram(raw_hist, h_min, h_max, n_bins)
            valid_px = int(round(float(raw_valid or 0)))

            tile_valid_pixels.append(valid_px)
            tile_counts_list.append(counts)
            tiles_payload.append({
                "counts": counts,
                "valid_pixels": valid_px,
                "tile_pixels": tile_pixels,
            })

    bo_res = bmax_otsu({
        "bin_edges": bin_edges,
        "tiles": tiles_payload,
        "bmax_cutoff": float(cfg["bmax_cutoff"]),
        "threshold_range": [float(cfg["threshold_range"][0]), float(cfg["threshold_range"][1])],
    })

    pooled_counts = [0] * n_bins
    for t_idx in bo_res["selected_tiles"]:
        t_cnts = tile_counts_list[int(t_idx)]
        for b_i in range(n_bins):
            pooled_counts[b_i] += int(t_cnts[b_i])

    status = str(bo_res["status"])
    if status == "OK" and bo_res["threshold"] is not None:
        thresh = float(bo_res["threshold"])
        water = image.lt(thresh)
        date_result = {
            "status": "OK",
            "tile_valid_pixels": [int(v) for v in tile_valid_pixels],
            "tile_bmax": [float(x) if x is not None else None for x in bo_res["tile_bmax"]],
            "selected_tiles": [int(i) for i in bo_res["selected_tiles"]],
            "split_index": int(bo_res["split_index"]),
            "threshold": thresh,
            "criterion": float(bo_res["criterion"]),
            "pooled_histogram_counts": [int(c) for c in pooled_counts],
        }
    else:
        water = image.multiply(0).updateMask(ee.Image(0))
        date_result = {
            "status": "NO_BIMODAL_TILE",
            "tile_valid_pixels": [int(v) for v in tile_valid_pixels],
            "tile_bmax": [float(x) if x is not None else None for x in bo_res["tile_bmax"]],
            "selected_tiles": [],
            "split_index": None,
            "threshold": None,
            "criterion": None,
            "pooled_histogram_counts": [0] * n_bins,
        }

    return date_result, water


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
        wc.eq(1).Or(wc.eq(2)).Or(wc.eq(3)).unmask(0)
        .Or(wc.mask().Not().And(obs.gt(0)).unmask(0))
    )
    permanent = wc.eq(3).unmask(0)

    both_ok = (dates["pre"]["status"] == "OK") and (dates["post"]["status"] == "OK")
    if both_ok:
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

    all_exports_ok = all(
        isinstance(r, dict) and r.get("status") == "completed"
        for r in outputs.values()
    )
    top_status = "OK" if (both_ok and all_exports_ok) else "NO_BIMODAL_TILE"

    result = {
        "status": top_status,
        "pre": dates["pre"],
        "post": dates["post"],
        "outputs": outputs,
    }

    Path("result.json").write_text(json.dumps(result, allow_nan=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
