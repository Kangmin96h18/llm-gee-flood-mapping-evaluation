import json
import math
from pathlib import Path
import ee
import runner_io_main as rio


def _is_int(val):
    return isinstance(val, int) and not isinstance(val, bool)


def _is_finite_num(val):
    return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val))


def _compute_etas(counts, centres, candidate_splits):
    pos_bins = sum(1 for c in counts if c > 0.0)
    total = float(sum(counts))
    if total <= 0.0 or pos_bins < 2 or not candidate_splits:
        return {}
    mu_t = sum(c * x for c, x in zip(counts, centres)) / total
    sigma_t2 = sum(c * ((x - mu_t) ** 2) for c, x in zip(counts, centres)) / total
    if sigma_t2 <= 0.0:
        return {}
    b_len = len(counts)
    etas = {}
    for s in candidate_splits:
        n0 = float(sum(counts[: s + 1]))
        n1 = float(sum(counts[s + 1 :]))
        if n0 <= 0.0 or n1 <= 0.0:
            continue
        p0 = n0 / total
        p1 = n1 / total
        m0 = sum(counts[i] * centres[i] for i in range(s + 1)) / n0
        m1 = sum(counts[i] * centres[i] for i in range(s + 1, b_len)) / n1
        eta = (p0 * p1 * ((m0 - m1) ** 2)) / sigma_t2
        etas[int(s)] = float(eta)
    return etas


def bmax_otsu(payload):
    if not isinstance(payload, dict):
        raise ValueError("payload must be a dict")
    bin_edges = payload.get("bin_edges")
    tiles = payload.get("tiles")
    bmax_cutoff = payload.get("bmax_cutoff")
    threshold_range = payload.get("threshold_range")

    if not isinstance(bin_edges, (list, tuple)) or len(bin_edges) < 2:
        raise ValueError("bin_edges must have at least 2 elements")
    edges = []
    for e in bin_edges:
        if not _is_finite_num(e):
            raise ValueError("bin_edges must be finite numbers")
        edges.append(float(e))
    for i in range(len(edges) - 1):
        if not (edges[i] < edges[i + 1]):
            raise ValueError("bin_edges must be strictly increasing")
    b_len = len(edges) - 1

    if not isinstance(tiles, (list, tuple)) or len(tiles) == 0:
        raise ValueError("tiles must be a non-empty list")

    if not _is_finite_num(bmax_cutoff) or not (0.0 < float(bmax_cutoff) < 1.0):
        raise ValueError("bmax_cutoff must be in (0, 1)")
    cutoff = float(bmax_cutoff)

    if not isinstance(threshold_range, (list, tuple)) or len(threshold_range) != 2:
        raise ValueError("threshold_range must be [lo, hi]")
    if not (_is_finite_num(threshold_range[0]) and _is_finite_num(threshold_range[1])):
        raise ValueError("threshold_range values must be finite")
    lo, hi = float(threshold_range[0]), float(threshold_range[1])
    if lo > hi:
        raise ValueError("threshold_range must satisfy lo <= hi")

    centres = [(edges[i] + edges[i + 1]) / 2.0 for i in range(b_len)]
    candidate_splits = [
        s for s in range(b_len - 1) if lo <= edges[s + 1] <= hi
    ]

    parsed_tiles = []
    for t in tiles:
        if not isinstance(t, dict):
            raise ValueError("each tile must be a dict")
        counts_raw = t.get("counts")
        valid_pixels = t.get("valid_pixels")
        tile_pixels = t.get("tile_pixels")
        if not isinstance(counts_raw, (list, tuple)) or len(counts_raw) != b_len:
            raise ValueError("tile counts length mismatch")
        counts = []
        for c in counts_raw:
            if not _is_finite_num(c) or float(c) < 0.0:
                raise ValueError("tile counts must be nonnegative finite numbers")
            counts.append(float(c))
        if not (_is_int(valid_pixels) and _is_int(tile_pixels)):
            raise ValueError("valid_pixels and tile_pixels must be integers")
        if tile_pixels <= 0 or valid_pixels < 0 or valid_pixels > tile_pixels:
            raise ValueError("invalid valid_pixels or tile_pixels")
        parsed_tiles.append((counts, int(valid_pixels), int(tile_pixels)))

    tile_bmax = []
    selected_tiles = []
    for idx, (counts, valid_pixels, tile_pixels) in enumerate(parsed_tiles):
        if 2 * valid_pixels < tile_pixels:
            tile_bmax.append(None)
            continue
        etas = _compute_etas(counts, centres, candidate_splits)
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

    pooled_counts = [0.0] * b_len
    for idx in selected_tiles:
        c_list = parsed_tiles[idx][0]
        for b in range(b_len):
            pooled_counts[b] += c_list[b]

    pooled_etas = _compute_etas(pooled_counts, centres, candidate_splits)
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
    chosen_s = None
    for s in candidate_splits:
        if s in pooled_etas and pooled_etas[s] >= eta_max - 1e-12:
            chosen_s = int(s)
            break

    return {
        "status": "OK",
        "tile_bmax": tile_bmax,
        "selected_tiles": [int(i) for i in selected_tiles],
        "split_index": int(chosen_s),
        "threshold": float(edges[chosen_s + 1]),
        "criterion": float(pooled_etas[chosen_s]),
    }


def _region(cfg, row=0, col=0, size=None):
    size = int(cfg["width"]) if size is None else int(size)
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


def _reduction_args(cfg, geometry):
    return {
        "geometry": geometry,
        "crs": cfg["crs"],
        "crsTransform": cfg["window_transform"],
        "maxPixels": int(cfg.get("max_pixels", 100000000)),
        "tileScale": int(cfg.get("tile_scale", 4)),
        "bestEffort": False,
    }


def _parse_histogram(raw, h_min=-40.0, h_max=10.0, bins=256):
    if raw is None or raw == []:
        return [0] * bins
    if not isinstance(raw, (list, tuple)) or len(raw) > bins:
        raise ValueError("Malformed histogram result")
    counts = [0] * bins
    seen = set()
    step = (h_max - h_min) / bins
    for item in raw:
        if not isinstance(item, (list, tuple)) or len(item) != 2:
            raise ValueError("Malformed histogram bin entry")
        left, count = item
        if not (_is_finite_num(left) and _is_finite_num(count)):
            raise ValueError("Non-finite histogram entry")
        idx = int(round((float(left) - h_min) / step))
        expected_left = h_min + idx * step
        if idx < 0 or idx >= bins or abs(float(left) - expected_left) > 1e-6 or idx in seen:
            raise ValueError("Invalid histogram bin edge")
        if float(count) < 0:
            raise ValueError("Negative histogram count")
        seen.add(idx)
        counts[idx] = int(round(float(count)))
    return counts


def _analyse_date(image, cfg):
    hist_cfg = cfg["histogram"]
    h_min = float(hist_cfg["min"])
    h_max = float(hist_cfg["max"])
    bins = int(hist_cfg["bins"])
    tile_size = int(cfg.get("tile_size", 512))
    tile_pixels = tile_size * tile_size
    bin_edges = [h_min + i * (h_max - h_min) / bins for i in range(bins + 1)]

    valid_img = image.multiply(0).add(1).rename("valid")
    hist_reducer = ee.Reducer.fixedHistogram(-40, 10, 256, False).unweighted()
    sum_reducer = ee.Reducer.sum().unweighted()

    tiles_payload = []
    tile_valid_pixels = []
    tile_counts_list = []

    height = int(cfg["height"])
    width = int(cfg["width"])
    for row in range(0, height, tile_size):
        for col in range(0, width, tile_size):
            geom = _region(cfg, row, col, tile_size)
            r_args = _reduction_args(cfg, geom)
            valid_info = valid_img.reduceRegion(reducer=sum_reducer, **r_args).getInfo()
            hist_info = image.reduceRegion(reducer=hist_reducer, **r_args).getInfo()
            valid_val = int(round(float(valid_info.get("valid") or 0)))
            counts = _parse_histogram(hist_info.get("VV"), h_min=h_min, h_max=h_max, bins=bins)
            tile_valid_pixels.append(int(valid_val))
            tile_counts_list.append(counts)
            tiles_payload.append({
                "counts": counts,
                "valid_pixels": int(valid_val),
                "tile_pixels": int(tile_pixels),
            })

    bo_res = bmax_otsu({
        "bin_edges": bin_edges,
        "tiles": tiles_payload,
        "bmax_cutoff": float(cfg["bmax_cutoff"]),
        "threshold_range": [float(cfg["threshold_range"][0]), float(cfg["threshold_range"][1])],
    })

    pooled_counts = [0] * bins
    for idx in bo_res["selected_tiles"]:
        c_list = tile_counts_list[idx]
        for b in range(bins):
            pooled_counts[b] += int(c_list[b])

    status = bo_res["status"]
    threshold = bo_res["threshold"]
    if status == "OK" and threshold is not None:
        water = image.lt(float(threshold))
    else:
        water = image.multiply(0).updateMask(ee.Image(0))

    date_dict = {
        "status": status,
        "tile_valid_pixels": [int(v) for v in tile_valid_pixels],
        "tile_bmax": [None if x is None else float(x) for x in bo_res["tile_bmax"]],
        "selected_tiles": [int(i) for i in bo_res["selected_tiles"]],
        "split_index": None if bo_res["split_index"] is None else int(bo_res["split_index"]),
        "threshold": None if threshold is None else float(threshold),
        "criterion": None if bo_res["criterion"] is None else float(bo_res["criterion"]),
        "pooled_histogram_counts": [int(c) for c in pooled_counts],
    }
    return date_dict, water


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
        "pre_water": rio.save_raster(water["pre"], "pre_water"),
        "post_water": rio.save_raster(water["post"], "post_water"),
        "flood": rio.save_raster(flood, "flood"),
    }
    for name, receipt in outputs.items():
        if not isinstance(receipt, dict) or receipt.get("status") != "completed":
            raise RuntimeError(f"Export failed for {name}: {receipt}")

    overall_status = (
        "OK"
        if all(dates[d]["status"] == "OK" for d in ("pre", "post"))
        else "NO_BIMODAL_TILE"
    )
    result = {
        "status": overall_status,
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
