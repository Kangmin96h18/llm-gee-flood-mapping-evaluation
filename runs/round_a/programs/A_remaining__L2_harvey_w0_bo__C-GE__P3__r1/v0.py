import json
from pathlib import Path
import ee
import runner_io_main as rio


def _compute_eta_splits(counts, bin_edges, candidates):
    counts_f = [float(c) for c in counts]
    B = len(counts_f)
    if B < 2:
        return {}
    pos_bins = sum(1 for c in counts_f if c > 0.0)
    total = sum(counts_f)
    if total <= 0.0 or pos_bins < 2:
        return {}

    centres = [(float(bin_edges[i]) + float(bin_edges[i + 1])) / 2.0 for i in range(B)]
    total_wx = sum(counts_f[i] * centres[i] for i in range(B))
    mu_T = total_wx / total
    var_T = sum(counts_f[i] * (centres[i] - mu_T) ** 2 for i in range(B)) / total
    if var_T <= 0.0:
        return {}

    etas = {}
    c0 = 0.0
    wx0 = 0.0
    for s in range(B - 1):
        c0 += counts_f[s]
        wx0 += counts_f[s] * centres[s]
        if s in candidates:
            c1 = total - c0
            if c0 > 0.0 and c1 > 0.0:
                p0 = c0 / total
                p1 = c1 / total
                m0 = wx0 / c0
                m1 = (total_wx - wx0) / c1
                eta = (p0 * p1 * (m0 - m1) ** 2) / var_T
                etas[s] = float(eta)
    return etas


def bmax_otsu(payload):
    bin_edges = [float(e) for e in payload["bin_edges"]]
    tiles = payload["tiles"]
    bmax_cutoff = float(payload["bmax_cutoff"])
    lo, hi = float(payload["threshold_range"][0]), float(payload["threshold_range"][1])

    B = len(bin_edges) - 1
    candidates = {s for s in range(B - 1) if lo <= bin_edges[s + 1] <= hi}

    tile_bmax = []
    selected_tiles = []

    for idx, tile in enumerate(tiles):
        valid_pixels = int(tile["valid_pixels"])
        tile_pixels = int(tile["tile_pixels"])
        counts = tile["counts"]

        if 2 * valid_pixels < tile_pixels:
            tile_bmax.append(None)
            continue

        etas = _compute_eta_splits(counts, bin_edges, candidates)
        if not etas:
            tile_bmax.append(None)
            continue

        bmax = float(max(etas.values()))
        tile_bmax.append(bmax)
        if bmax > bmax_cutoff:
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

    pooled_counts = [0.0] * B
    for idx in selected_tiles:
        t_counts = tiles[idx]["counts"]
        for b in range(B):
            pooled_counts[b] += float(t_counts[b])

    pooled_etas = _compute_eta_splits(pooled_counts, bin_edges, candidates)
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
        "selected_tiles": selected_tiles,
        "split_index": int(best_s),
        "threshold": float(bin_edges[best_s + 1]),
        "criterion": float(pooled_etas[best_s]),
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


def parse_histogram(raw, h_min=-40.0, h_max=10.0, h_bins=256):
    counts = [0] * h_bins
    if raw is None:
        return counts
    if not isinstance(raw, list):
        raise ValueError(f"Malformed histogram result: {type(raw)}")
    for entry in raw:
        if not isinstance(entry, (list, tuple)) or len(entry) != 2:
            raise ValueError(f"Malformed histogram entry: {entry}")
        left, count = entry
        idx = int(round((float(left) - h_min) * h_bins / (h_max - h_min)))
        if idx < 0 or idx >= h_bins:
            raise ValueError(f"Histogram bin index out of range: {idx} for left={left}")
        counts[idx] = int(round(float(count)))
    return counts


def analyse_date(image, cfg):
    h_cfg = cfg.get("histogram", {"min": -40, "max": 10, "bins": 256})
    h_min = float(h_cfg["min"])
    h_max = float(h_cfg["max"])
    h_bins = int(h_cfg["bins"])
    tile_size = int(cfg.get("tile_size", 512))
    tile_pixels = tile_size * tile_size

    bin_edges = [h_min + i * (h_max - h_min) / h_bins for i in range(h_bins + 1)]

    features = []
    idx = 0
    for row in range(0, int(cfg["height"]), tile_size):
        for col in range(0, int(cfg["width"]), tile_size):
            geom = region(cfg, row, col, tile_size)
            features.append(ee.Feature(geom, {"tile_index": idx}))
            idx += 1
    fc = ee.FeatureCollection(features)

    valid_img = image.multiply(0).add(1).rename("valid")
    combined_img = ee.Image.cat(image.rename("VV"), valid_img)

    reducer = (
        ee.Reducer.fixedHistogram(-40, 10, 256, False)
        .unweighted()
        .combine(reducer2=ee.Reducer.sum().unweighted(), sharedInputs=False)
    )

    reduced_fc = combined_img.reduceRegions(
        collection=fc,
        reducer=reducer,
        crs=cfg["crs"],
        crsTransform=cfg["window_transform"],
        tileScale=int(cfg.get("tile_scale", 4)),
    )
    info = reduced_fc.getInfo()

    props_by_idx = {}
    for feat in info.get("features", []):
        p = feat.get("properties", {})
        props_by_idx[int(p["tile_index"])] = p

    tiles_payload = []
    tile_valid_pixels = []
    for i in range(len(features)):
        p = props_by_idx.get(i, {})
        raw_hist = p.get("VV")
        counts = parse_histogram(raw_hist, h_min, h_max, h_bins)
        valid_px = int(round(float(p.get("valid") or 0)))
        tile_valid_pixels.append(valid_px)
        tiles_payload.append(
            {
                "counts": counts,
                "valid_pixels": valid_px,
                "tile_pixels": tile_pixels,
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

    selected_tiles = [int(t) for t in bo_res["selected_tiles"]]
    pooled_counts = [0] * h_bins
    for t_idx in selected_tiles:
        t_counts = tiles_payload[t_idx]["counts"]
        for b in range(h_bins):
            pooled_counts[b] += int(t_counts[b])

    status = str(bo_res["status"])
    threshold = float(bo_res["threshold"]) if bo_res["threshold"] is not None else None
    split_index = int(bo_res["split_index"]) if bo_res["split_index"] is not None else None
    criterion = float(bo_res["criterion"]) if bo_res["criterion"] is not None else None
    tile_bmax = [float(x) if x is not None else None for x in bo_res["tile_bmax"]]

    if status == "OK" and threshold is not None:
        water = image.lt(threshold)
    else:
        water = image.multiply(0).updateMask(ee.Image(0))

    date_result = {
        "status": status,
        "tile_valid_pixels": tile_valid_pixels,
        "tile_bmax": tile_bmax,
        "selected_tiles": selected_tiles,
        "split_index": split_index,
        "threshold": threshold,
        "criterion": criterion,
        "pooled_histogram_counts": pooled_counts,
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

    dates, water = {}, {}
    for date in ("pre", "post"):
        dates[date], water[date] = analyse_date(images[date], cfg)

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
    top_status = (
        "OK"
        if (dates["pre"]["status"] == "OK" and dates["post"]["status"] == "OK" and exports_ok)
        else "NO_BIMODAL_TILE"
    )

    result = {
        "status": top_status,
        "pre": dates["pre"],
        "post": dates["post"],
        "outputs": outputs,
    }

    Path("result.json").write_text(json.dumps(result, allow_nan=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
