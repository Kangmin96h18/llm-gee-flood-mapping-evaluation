import json
import math
from pathlib import Path
import ee
import runner_io_s24 as rio


def _compute_etas(counts: list[float], edges: list[float], lo: float, hi: float) -> dict[int, float]:
    B = len(counts)
    pos_bins = sum(1 for c in counts if c > 0.0)
    total = float(sum(counts))
    if total <= 0.0 or pos_bins < 2:
        return {}
    centers = [(edges[i] + edges[i + 1]) / 2.0 for i in range(B)]
    mean_total = sum(counts[i] * centers[i] for i in range(B)) / total
    var_total = sum(counts[i] * ((centers[i] - mean_total) ** 2) for i in range(B)) / total
    if var_total <= 0.0:
        return {}
    etas: dict[int, float] = {}
    c0 = 0.0
    sum0 = 0.0
    total_weighted = total * mean_total
    for s in range(B - 1):
        c0 += counts[s]
        sum0 += counts[s] * centers[s]
        c1 = total - c0
        thr = edges[s + 1]
        if lo <= thr <= hi:
            if c0 > 0.0 and c1 > 0.0:
                p0 = c0 / total
                p1 = c1 / total
                m0 = sum0 / c0
                m1 = (total_weighted - sum0) / c1
                eta = p0 * p1 * ((m0 - m1) ** 2) / var_total
                if math.isfinite(eta):
                    etas[int(s)] = float(eta)
    return etas


def bmax_otsu(payload: dict) -> dict:
    if not isinstance(payload, dict):
        raise ValueError("payload must be a dict")
    edges = [float(x) for x in payload["bin_edges"]]
    if len(edges) < 2 or not all(math.isfinite(x) for x in edges):
        raise ValueError("bin_edges must have at least 2 finite values")
    for i in range(len(edges) - 1):
        if not (edges[i] < edges[i + 1]):
            raise ValueError("bin_edges must be strictly increasing")
    B = len(edges) - 1

    tiles = payload["tiles"]
    if not isinstance(tiles, (list, tuple)) or len(tiles) == 0:
        raise ValueError("tiles must be a non-empty list")

    cutoff = float(payload["bmax_cutoff"])
    if not (math.isfinite(cutoff) and 0.0 < cutoff < 1.0):
        raise ValueError("bmax_cutoff must be in (0, 1)")

    tr = payload["threshold_range"]
    if not isinstance(tr, (list, tuple)) or len(tr) != 2:
        raise ValueError("threshold_range must be [lo, hi]")
    lo, hi = float(tr[0]), float(tr[1])
    if not (math.isfinite(lo) and math.isfinite(hi) and lo <= hi):
        raise ValueError("threshold_range must be finite with lo <= hi")

    tile_bmax: list[float | None] = []
    selected_tiles: list[int] = []

    for idx, t in enumerate(tiles):
        vp = int(t["valid_pixels"])
        tp = int(t["tile_pixels"])
        if tp <= 0 or vp < 0 or vp > tp:
            raise ValueError("invalid valid_pixels or tile_pixels")
        raw_counts = t["counts"]
        if len(raw_counts) != B:
            raise ValueError("tile counts length must equal B")
        counts = [float(c) for c in raw_counts]
        if not all(math.isfinite(c) and c >= 0.0 for c in counts):
            raise ValueError("counts must be nonnegative finite numbers")

        if 2 * vp < tp:
            tile_bmax.append(None)
            continue

        etas = _compute_etas(counts, edges, lo, hi)
        if not etas:
            tile_bmax.append(None)
            continue

        bm = float(max(etas.values()))
        tile_bmax.append(bm)
        if bm > cutoff:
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
        tc = tiles[idx]["counts"]
        for b in range(B):
            pooled[b] += float(tc[b])

    etas = _compute_etas(pooled, edges, lo, hi)
    if not etas:
        return {
            "status": "NO_BIMODAL_TILE",
            "tile_bmax": tile_bmax,
            "selected_tiles": [],
            "split_index": None,
            "threshold": None,
            "criterion": None,
        }

    eta_max = max(etas.values())
    best_s = min(s for s, val in etas.items() if val >= eta_max - 1e-12)
    return {
        "status": "OK",
        "tile_bmax": tile_bmax,
        "selected_tiles": [int(i) for i in selected_tiles],
        "split_index": int(best_s),
        "threshold": float(edges[best_s + 1]),
        "criterion": float(etas[best_s]),
    }


def _tile_geometry(cfg: dict, row: int, col: int, size: int):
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


def _parse_histogram(raw_hist, hmin: float, hmax: float, bins: int) -> list[int]:
    counts = [0] * bins
    if raw_hist is None:
        return counts
    if not isinstance(raw_hist, list):
        raise ValueError("malformed histogram: expected list")
    span = hmax - hmin
    for entry in raw_hist:
        if not isinstance(entry, (list, tuple)) or len(entry) != 2:
            raise ValueError("malformed histogram entry")
        left, cnt = entry[0], entry[1]
        if left is None or cnt is None:
            raise ValueError("malformed histogram entry values")
        idx = int(round((float(left) - hmin) * bins / span))
        if idx < 0 or idx >= bins:
            raise ValueError(f"histogram bin index out of range: {idx}")
        counts[idx] = int(round(float(cnt)))
    return counts


def main():
    cfg = json.loads(Path("task.json").read_text(encoding="utf-8"))
    inputs = rio.get_inputs()
    county = inputs["county_mask"]

    pre_img = ee.Image(cfg["pre_id"]).select("VV").toDouble().updateMask(county)
    post_img = ee.Image(cfg["post_id"]).select("VV").toDouble().updateMask(county)
    comb = ee.Image.cat([pre_img.rename("pre"), post_img.rename("post")])

    hcfg = cfg.get("histogram", {"min": -40, "max": 10, "bins": 256})
    hmin = float(hcfg.get("min", -40))
    hmax = float(hcfg.get("max", 10))
    bins = int(hcfg.get("bins", 256))
    tile_size = int(cfg.get("tile_size", 512))
    tile_pixels = tile_size * tile_size
    n_rows = int(cfg["height"]) // tile_size
    n_cols = int(cfg["width"]) // tile_size
    max_pixels = int(cfg.get("max_pixels", 100000000))
    tile_scale = int(cfg.get("tile_scale", 4))
    bmax_cutoff = float(cfg.get("bmax_cutoff", 0.65))
    threshold_range = [float(x) for x in cfg.get("threshold_range", [-30, -5])]

    reducer = ee.Reducer.fixedHistogram(-40, 10, 256, False).unweighted().combine(
        reducer2=ee.Reducer.count().unweighted(), sharedInputs=True
    )

    res_all = {}
    for i in range(n_rows):
        batch_dict = {}
        for j in range(n_cols):
            tid = n_cols * i + j
            geom = _tile_geometry(cfg, i * tile_size, j * tile_size, tile_size)
            batch_dict[str(tid)] = comb.reduceRegion(
                reducer=reducer,
                geometry=geom,
                crs=cfg["crs"],
                crsTransform=cfg["window_transform"],
                maxPixels=max_pixels,
                tileScale=tile_scale,
                bestEffort=False,
            )
        batch_res = ee.Dictionary(batch_dict).getInfo()
        for k, v in batch_res.items():
            res_all[k] = v

    edges = [hmin + i * ((hmax - hmin) / bins) for i in range(bins + 1)]
    images = {"pre": pre_img, "post": post_img}
    date_results = {}
    water_images = {}

    for date in ("pre", "post"):
        tiles_payload = []
        valid_pixels_list = []
        for tid in range(n_rows * n_cols):
            d = res_all[str(tid)]
            raw_h = d.get(f"{date}_histogram")
            counts = _parse_histogram(raw_h, hmin, hmax, bins)
            raw_c = d.get(f"{date}_count")
            vp = int(raw_c) if raw_c is not None else 0
            valid_pixels_list.append(int(vp))
            tiles_payload.append({
                "counts": counts,
                "valid_pixels": int(vp),
                "tile_pixels": int(tile_pixels),
            })

        bo = bmax_otsu({
            "bin_edges": edges,
            "tiles": tiles_payload,
            "bmax_cutoff": bmax_cutoff,
            "threshold_range": threshold_range,
        })

        pooled_counts = [0] * bins
        if bo["status"] == "OK":
            for idx in bo["selected_tiles"]:
                tc = tiles_payload[idx]["counts"]
                for b in range(bins):
                    pooled_counts[b] += int(tc[b])
            thr = float(bo["threshold"])
            water_images[date] = images[date].lt(thr)
            date_results[date] = {
                "status": "OK",
                "tile_valid_pixels": [int(v) for v in valid_pixels_list],
                "tile_bmax": [float(x) if x is not None else None for x in bo["tile_bmax"]],
                "selected_tiles": [int(i) for i in bo["selected_tiles"]],
                "split_index": int(bo["split_index"]),
                "threshold": thr,
                "criterion": float(bo["criterion"]),
                "pooled_histogram_counts": [int(c) for c in pooled_counts],
            }
        else:
            water_images[date] = images[date].multiply(0).updateMask(ee.Image(0))
            date_results[date] = {
                "status": "NO_BIMODAL_TILE",
                "tile_valid_pixels": [int(v) for v in valid_pixels_list],
                "tile_bmax": [float(x) if x is not None else None for x in bo["tile_bmax"]],
                "selected_tiles": [],
                "split_index": None,
                "threshold": None,
                "criterion": None,
                "pooled_histogram_counts": [0] * bins,
            }

    wc = inputs["jrc_waterclass"]
    obs = inputs["jrc_valid_obs"]
    known = (
        wc.eq(1).Or(wc.eq(2)).Or(wc.eq(3)).unmask(0)
        .Or(wc.mask().Not().And(obs.gt(0)).unmask(0))
    )
    permanent = wc.eq(3).unmask(0)

    if date_results["pre"]["status"] == "OK" and date_results["post"]["status"] == "OK":
        flood_img = (
            water_images["post"]
            .And(water_images["pre"].Not())
            .And(permanent.Not())
            .updateMask(known)
            .updateMask(county)
        )
    else:
        flood_img = pre_img.multiply(0).updateMask(ee.Image(0))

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
    Path("result.json").write_text(json.dumps(result, allow_nan=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
