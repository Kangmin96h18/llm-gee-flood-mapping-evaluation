import json
import math
from pathlib import Path

import ee


def bmax_otsu(payload):
    """Pure Bmax/Otsu calculation over supplied histogram tiles."""
    edges = [float(x) for x in payload["bin_edges"]]
    tiles = payload["tiles"]
    cutoff = float(payload["bmax_cutoff"])
    lo, hi = [float(x) for x in payload["threshold_range"]]

    B = len(edges) - 1
    centers = [(edges[i] + edges[i + 1]) / 2.0 for i in range(B)]

    tile_bmax = []
    selected = []

    for tile_idx, tile in enumerate(tiles):
        counts = [float(c) for c in tile["counts"]]
        valid_pixels = int(tile["valid_pixels"])
        tile_pixels = int(tile["tile_pixels"])

        # Eligibility: at least half of the tile pixels are valid.
        if 2 * valid_pixels < tile_pixels:
            tile_bmax.append(None)
            continue

        total = sum(counts)
        positive_bins = sum(1 for c in counts if c > 0.0)

        # Undefined whole-histogram variance rule, applied directly.
        if total <= 0.0 or positive_bins < 2:
            tile_bmax.append(None)
            continue

        sx_total = sum(c * x for c, x in zip(counts, centers))
        mean = sx_total / total
        var = sum(c * (x - mean) * (x - mean) for c, x in zip(counts, centers)) / total

        if var <= 0.0 or not math.isfinite(var):
            tile_bmax.append(None)
            continue

        c0 = 0.0
        sx0 = 0.0
        best = None

        for s in range(B - 1):
            c0 += counts[s]
            sx0 += counts[s] * centers[s]

            # Candidate split threshold must be in the inclusive range.
            if edges[s + 1] < lo or edges[s + 1] > hi:
                continue

            c1 = total - c0
            if c0 <= 0.0 or c1 <= 0.0:
                continue

            m0 = sx0 / c0
            m1 = (sx_total - sx0) / c1
            eta = (c0 / total) * (c1 / total) * (m0 - m1) * (m0 - m1) / var

            if not math.isfinite(eta):
                continue
            if best is None or eta > best:
                best = eta

        if best is None:
            tile_bmax.append(None)
        else:
            tile_bmax.append(float(best))
            if best > cutoff:
                selected.append(tile_idx)

    no_result = {
        "status": "NO_BIMODAL_TILE",
        "tile_bmax": tile_bmax,
        "selected_tiles": [],
        "split_index": None,
        "threshold": None,
        "criterion": None,
    }

    if not selected:
        return no_result

    pooled = [0.0] * B
    for idx in selected:
        cts = tiles[idx]["counts"]
        for i, c in enumerate(cts):
            pooled[i] += float(c)

    total = sum(pooled)
    positive_bins = sum(1 for c in pooled if c > 0.0)
    if total <= 0.0 or positive_bins < 2:
        return no_result

    sx_total = sum(c * x for c, x in zip(pooled, centers))
    mean = sx_total / total
    var = sum(c * (x - mean) * (x - mean) for c, x in zip(pooled, centers)) / total
    if var <= 0.0 or not math.isfinite(var):
        return no_result

    c0 = 0.0
    sx0 = 0.0
    candidates = []

    for s in range(B - 1):
        c0 += pooled[s]
        sx0 += pooled[s] * centers[s]

        if edges[s + 1] < lo or edges[s + 1] > hi:
            continue

        c1 = total - c0
        if c0 <= 0.0 or c1 <= 0.0:
            continue

        m0 = sx0 / c0
        m1 = (sx_total - sx0) / c1
        eta = (c0 / total) * (c1 / total) * (m0 - m1) * (m0 - m1) / var

        if math.isfinite(eta):
            candidates.append((s, eta))

    if not candidates:
        return no_result

    eta_max = max(eta for _, eta in candidates)
    chosen_s = None
    chosen_eta = None
    for s, eta in candidates:
        if eta >= eta_max - 1e-12:
            chosen_s = s
            chosen_eta = eta
            break

    if chosen_s is None:
        return no_result

    return {
        "status": "OK",
        "tile_bmax": tile_bmax,
        "selected_tiles": [int(i) for i in selected],
        "split_index": int(chosen_s),
        "threshold": float(edges[chosen_s + 1]),
        "criterion": float(chosen_eta),
    }


def _tile_rectangle(cfg, i, j):
    a, b, c, d, e, f = [float(x) for x in cfg["window_transform"]]
    ts = int(cfg.get("tile_size", 512))

    row0 = i * ts
    row1 = row0 + ts
    col0 = j * ts
    col1 = col0 + ts

    xs = []
    ys = []
    for r in (row0, row1):
        for cc in (col0, col1):
            xs.append(a * cc + b * r + c)
            ys.append(d * cc + e * r + f)

    return ee.Geometry.Rectangle(
        [min(xs), min(ys), max(xs), max(ys)],
        proj=ee.Projection(cfg["crs"]),
        geodesic=False,
    )


def _reduce_args(cfg, geometry):
    return {
        "geometry": geometry,
        "crs": cfg["crs"],
        "crsTransform": cfg["window_transform"],
        "maxPixels": cfg["max_pixels"],
        "tileScale": cfg["tile_scale"],
        "bestEffort": False,
    }


def _parse_histogram(raw, hmin, hmax, nbins):
    counts = [0] * nbins
    if raw is None:
        return counts
    if not isinstance(raw, list):
        raise ValueError("malformed non-empty histogram")
    if len(raw) == 0:
        return counts

    span = hmax - hmin
    for item in raw:
        if not isinstance(item, (list, tuple)) or len(item) != 2:
            raise ValueError("malformed histogram bin entry")

        left = float(item[0])
        value = float(item[1])
        if not math.isfinite(left) or not math.isfinite(value) or value < 0.0:
            raise ValueError("malformed histogram values")

        idx = int(round((left - hmin) * nbins / span))
        if idx < 0 or idx >= nbins:
            raise ValueError("histogram bin outside expected range")
        counts[idx] = int(round(value))

    return counts


def _analyse_date(vv, county, cfg):
    hmin = float(cfg["histogram"]["min"])
    hmax = float(cfg["histogram"]["max"])
    nbins = int(cfg["histogram"]["bins"])
    edges = [hmin + k * (hmax - hmin) / nbins for k in range(nbins + 1)]

    ts = int(cfg.get("tile_size", 512))
    n_rows = int(cfg["height"]) // ts
    n_cols = int(cfg["width"]) // ts

    hist_reducer = ee.Reducer.fixedHistogram(hmin, hmax, nbins, False).unweighted()
    vv_county = vv.updateMask(county)

    tiles = []
    tile_valid_pixels = []

    for i in range(n_rows):
        for j in range(n_cols):
            geom = _tile_rectangle(cfg, i, j)
            args = _reduce_args(cfg, geom)

            hist_info = vv_county.reduceRegion(reducer=hist_reducer, **args).getInfo()
            raw_hist = hist_info.get("VV") if hist_info else None
            counts = _parse_histogram(raw_hist, hmin, hmax, nbins)

            count_info = vv_county.reduceRegion(
                reducer=ee.Reducer.count(), **args
            ).getInfo()
            raw_count = count_info.get("VV") if count_info else None
            valid = int(round(float(raw_count))) if raw_count is not None else 0

            tiles.append(
                {
                    "counts": counts,
                    "valid_pixels": valid,
                    "tile_pixels": ts * ts,
                }
            )
            tile_valid_pixels.append(valid)

    payload = {
        "bin_edges": edges,
        "tiles": tiles,
        "bmax_cutoff": float(cfg["bmax_cutoff"]),
        "threshold_range": [float(x) for x in cfg["threshold_range"]],
    }
    result = bmax_otsu(payload)

    pooled = [0] * nbins
    for idx in result["selected_tiles"]:
        for k, c in enumerate(tiles[idx]["counts"]):
            pooled[k] += int(c)

    return result, tile_valid_pixels, pooled


def _water_image(vv, county, result):
    if result["status"] == "OK" and result["threshold"] is not None:
        return vv.lt(float(result["threshold"])).updateMask(county)
    return vv.multiply(0).updateMask(ee.Image(0))


def _date_result(result, tile_valid_pixels, pooled_counts):
    return {
        "status": result["status"],
        "tile_valid_pixels": [int(v) for v in tile_valid_pixels],
        "tile_bmax": [
            None if v is None else float(v) for v in result["tile_bmax"]
        ],
        "selected_tiles": [int(i) for i in result["selected_tiles"]],
        "split_index": (
            None if result["split_index"] is None else int(result["split_index"])
        ),
        "threshold": (
            None if result["threshold"] is None else float(result["threshold"])
        ),
        "criterion": (
            None if result["criterion"] is None else float(result["criterion"])
        ),
        "pooled_histogram_counts": [int(c) for c in pooled_counts],
    }


def main():
    cfg = json.loads(Path("task.json").read_text(encoding="utf-8"))

    import runner_io_main as rio

    inputs = rio.get_inputs()

    county = inputs["county_mask"].unmask(0).eq(1)

    pre_vv = ee.Image(cfg["pre_id"]).select("VV")
    post_vv = ee.Image(cfg["post_id"]).select("VV")

    pre_res, pre_valid, pre_pooled = _analyse_date(pre_vv, county, cfg)
    post_res, post_valid, post_pooled = _analyse_date(post_vv, county, cfg)

    pre_water = _water_image(pre_vv, county, pre_res)
    post_water = _water_image(post_vv, county, post_res)

    wc = inputs["jrc_waterclass"]
    obs = inputs["jrc_valid_obs"]

    known = (
        wc.eq(1)
        .Or(wc.eq(2))
        .Or(wc.eq(3))
        .unmask(0)
        .Or(wc.mask().Not().And(obs.gt(0)).unmask(0))
        .gt(0)
    )
    permanent = wc.eq(3).unmask(0)

    if pre_res["status"] == "OK" and post_res["status"] == "OK":
        flood = (
            post_water.And(pre_water.Not())
            .And(permanent.Not())
            .updateMask(known)
        )
    else:
        flood = post_vv.multiply(0).updateMask(ee.Image(0))

    outputs = {
        "pre_water": rio.save_raster(pre_water, "pre_water"),
        "post_water": rio.save_raster(post_water, "post_water"),
        "flood": rio.save_raster(flood, "flood"),
    }

    both_dates_ok = (
        pre_res["status"] == "OK" and post_res["status"] == "OK"
    )
    exports_ok = all(
        isinstance(receipt, dict) and receipt.get("status") == "completed"
        for receipt in outputs.values()
    )

    top_status = "OK" if both_dates_ok and exports_ok else "NO_BIMODAL_TILE"

    result = {
        "status": top_status,
        "pre": _date_result(pre_res, pre_valid, pre_pooled),
        "post": _date_result(post_res, post_valid, post_pooled),
        "outputs": outputs,
    }

    Path("result.json").write_text(
        json.dumps(result, allow_nan=False), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
