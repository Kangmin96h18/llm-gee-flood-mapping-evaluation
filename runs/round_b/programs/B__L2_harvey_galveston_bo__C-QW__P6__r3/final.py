"""L2: tile-based Bmax-Otsu pre/post flood workflow.

Module import is side-effect free: the pure function bmax_otsu() does no GEE
or file/network I/O, and the workflow runs only under __main__.
"""

from __future__ import annotations

import json
import math
from pathlib import Path


# ---------------------------------------------------------------------------
# Pure function (no GEE, no file/network I/O)
# ---------------------------------------------------------------------------

def bmax_otsu(payload):
    """Per-tile Bmax screening plus pooled Otsu split.

    payload keys:
      bin_edges      : B+1 strictly increasing finite edges (B >= 1)
      tiles          : non-empty row-major list of dicts with
                       counts (B nonnegative finite numbers),
                       valid_pixels (int, 0 <= vp <= tile_pixels),
                       tile_pixels (int > 0)
      bmax_cutoff    : 0 < cutoff < 1
      threshold_range: inclusive [lo, hi], lo <= hi

    Returns dict with exactly: status, tile_bmax, selected_tiles,
    split_index, threshold, criterion.
    """
    edges = [float(v) for v in payload["bin_edges"]]
    n_b = len(edges) - 1
    if n_b < 1:
        raise ValueError("bin_edges must contain at least two edges")
    for i, e in enumerate(edges):
        if not math.isfinite(e):
            raise ValueError("bin edges must be finite")
        if i > 0 and edges[i - 1] >= e:
            raise ValueError("bin edges must be strictly increasing")
    lo = float(payload["threshold_range"][0])
    hi = float(payload["threshold_range"][1])
    if not (math.isfinite(lo) and math.isfinite(hi)) or lo > hi:
        raise ValueError("threshold_range must be an inclusive [lo, hi] with lo <= hi")
    cutoff = float(payload["bmax_cutoff"])
    if not (0.0 < cutoff < 1.0):
        raise ValueError("bmax_cutoff must lie in (0, 1)")
    tiles = payload["tiles"]
    if not isinstance(tiles, (list, tuple)) or len(tiles) == 0:
        raise ValueError("tiles must be a non-empty list")

    centres = [0.5 * (edges[i] + edges[i + 1]) for i in range(n_b)]

    def eta_profile(counts):
        c = [float(v) for v in counts]
        if len(c) != n_b:
            raise ValueError("counts length does not match the bin layout")
        for v in c:
            if not math.isfinite(v) or v < 0.0:
                raise ValueError("counts must be nonnegative and finite")
        total = 0.0
        positive_bins = 0
        for v in c:
            total += v
            if v > 0.0:
                positive_bins += 1
        # Undefined rule applied directly: zero total count or fewer than two
        # positive bins (sigma_T^2 is then exactly zero).
        if total <= 0.0 or positive_bins < 2:
            return None
        total_sum = 0.0
        for ci, xi in zip(c, centres):
            total_sum += ci * xi
        mean = total_sum / total
        var_t = 0.0
        for ci, xi in zip(c, centres):
            var_t += ci * (xi - mean) * (xi - mean)
        var_t /= total
        if var_t <= 0.0:
            return None
        profile = [None] * (n_b - 1)
        w0 = 0.0
        s0 = 0.0
        for s in range(n_b - 1):
            w0 += c[s]
            s0 += c[s] * centres[s]
            edge = edges[s + 1]
            if edge < lo or edge > hi:
                continue
            w1 = total - w0
            if w0 <= 0.0 or w1 <= 0.0:
                continue  # undefined candidate split
            m0 = s0 / w0
            m1 = (total_sum - s0) / w1
            profile[s] = (w0 / total) * (w1 / total) * ((m0 - m1) ** 2) / var_t
        return profile

    tile_bmax = []
    selected_tiles = []
    for idx, tile in enumerate(tiles):
        valid_pixels = int(tile["valid_pixels"])
        tile_pixels = int(tile["tile_pixels"])
        if tile_pixels <= 0:
            raise ValueError("tile_pixels must be positive")
        if valid_pixels < 0 or valid_pixels > tile_pixels:
            raise ValueError("valid_pixels out of range")
        bmax = None
        if 2 * valid_pixels >= tile_pixels:  # eligibility
            profile = eta_profile(tile["counts"])
            if profile is not None:
                best = None
                for value in profile:
                    if value is not None and (best is None or value > best):
                        best = value
                bmax = best
        tile_bmax.append(None if bmax is None else float(bmax))
        if bmax is not None and bmax > cutoff:  # strict selection
            selected_tiles.append(idx)

    if not selected_tiles:
        return {"status": "NO_BIMODAL_TILE", "tile_bmax": tile_bmax,
                "selected_tiles": [], "split_index": None,
                "threshold": None, "criterion": None}

    pooled = [0.0] * n_b
    for idx in selected_tiles:
        counts = tiles[idx]["counts"]
        for i in range(n_b):
            pooled[i] += float(counts[i])
    profile = eta_profile(pooled)
    best_value = None
    if profile is not None:
        for value in profile:
            if value is not None and (best_value is None or value > best_value):
                best_value = value
    if best_value is None:
        return {"status": "NO_BIMODAL_TILE", "tile_bmax": tile_bmax,
                "selected_tiles": [], "split_index": None,
                "threshold": None, "criterion": None}
    split_index = None
    for s in range(n_b - 1):
        value = profile[s]
        if value is not None and value >= best_value - 1e-12:
            split_index = s
            break
    return {"status": "OK",
            "tile_bmax": tile_bmax,
            "selected_tiles": [int(i) for i in selected_tiles],
            "split_index": int(split_index),
            "threshold": float(edges[split_index + 1]),
            "criterion": float(profile[split_index])}


# ---------------------------------------------------------------------------
# GEE-side helpers (used only from main())
# ---------------------------------------------------------------------------

def _tile_rectangles(cfg, tile_size):
    import ee
    a, b, c, d, e, f = cfg["window_transform"]
    n_rows = int(cfg["height"]) // tile_size
    n_cols = int(cfg["width"]) // tile_size
    rects = []
    for i in range(n_rows):
        for j in range(n_cols):
            x0 = c + a * (j * tile_size) + b * (i * tile_size)
            y0 = f + d * (j * tile_size) + e * (i * tile_size)
            x1 = c + a * ((j + 1) * tile_size) + b * ((i + 1) * tile_size)
            y1 = f + d * ((j + 1) * tile_size) + e * ((i + 1) * tile_size)
            rects.append(ee.Geometry.Rectangle(
                [min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1)],
                proj=ee.Projection(cfg["crs"]), geodesic=False))
    return rects


def _parse_histogram(raw, hmin, hmax, bins):
    """Parse a fixedHistogram reduction result into per-bin counts."""
    counts = [0] * bins
    if raw is None:
        return counts
    if not isinstance(raw, dict):
        raise ValueError("malformed histogram reduction result")
    series = raw.get("VV")
    if series is None:
        return counts
    if not isinstance(series, (list, tuple)):
        raise ValueError("malformed histogram reduction result")
    if len(series) == 0:
        return counts
    width = (hmax - hmin) / bins
    for pair in series:
        if not isinstance(pair, (list, tuple)) or len(pair) != 2:
            raise ValueError("malformed histogram bin entry")
        left, count = pair
        if left is None or count is None:
            raise ValueError("malformed histogram bin entry")
        left = float(left)
        count = float(count)
        if not (math.isfinite(left) and math.isfinite(count)) or count < 0.0:
            raise ValueError("malformed histogram bin entry")
        idx = int(round((left - hmin) / width))
        if idx < 0 or idx >= bins or abs(hmin + idx * width - left) > 1e-6:
            raise ValueError("histogram bin edge outside the fixed layout")
        icount = int(round(count))
        counts[idx] = icount if abs(icount - count) <= 1e-9 else count
    return counts


def main():
    import ee
    import runner_io_s24 as rio

    cfg = json.loads(Path("task.json").read_text(encoding="utf-8"))
    inputs = rio.get_inputs()
    county = inputs["county_mask"]
    wc = inputs["jrc_waterclass"]
    obs = inputs["jrc_valid_obs"]

    hist = cfg["histogram"]
    hmin = float(hist["min"])
    hmax = float(hist["max"])
    bins = int(hist["bins"])
    tile_size = int(cfg.get("tile_size", 512))
    tile_pixels = tile_size * tile_size
    cutoff = float(cfg["bmax_cutoff"])
    threshold_range = [float(cfg["threshold_range"][0]), float(cfg["threshold_range"][1])]
    edges = [hmin + i * (hmax - hmin) / bins for i in range(bins + 1)]
    max_pixels = int(cfg.get("max_pixels", 100000000))
    tile_scale = int(cfg.get("tile_scale", 4))

    rects = _tile_rectangles(cfg, tile_size)
    n_tiles = len(rects)

    def reduction_kwargs(rect):
        return {"geometry": rect, "crs": cfg["crs"],
                "crsTransform": cfg["window_transform"],
                "maxPixels": max_pixels, "tileScale": tile_scale,
                "bestEffort": False}

    hist_reducer = ee.Reducer.fixedHistogram(hmin, hmax, bins, False).unweighted()
    count_reducer = ee.Reducer.count()

    vv = {}
    vvc = {}
    for date in ("pre", "post"):
        img = ee.Image(cfg[date + "_id"]).select("VV")
        vv[date] = img
        vvc[date] = img.updateMask(county)

    results = {}
    for date in ("pre", "post"):
        image = vvc[date]
        hist_req = {}
        count_req = {}
        for k in range(n_tiles):
            kwargs = reduction_kwargs(rects[k])
            hist_req["h%d" % k] = image.reduceRegion(reducer=hist_reducer, **kwargs)
            count_req["c%d" % k] = image.reduceRegion(reducer=count_reducer, **kwargs)
        hist_all = ee.Dictionary(hist_req).getInfo() or {}
        count_all = ee.Dictionary(count_req).getInfo() or {}

        tiles = []
        valid_pixels_list = []
        for k in range(n_tiles):
            counts = _parse_histogram(hist_all.get("h%d" % k), hmin, hmax, bins)
            raw_count = count_all.get("c%d" % k)
            value = raw_count.get("VV") if isinstance(raw_count, dict) else None
            vp = int(round(float(value))) if value is not None else 0
            valid_pixels_list.append(vp)
            tiles.append({"counts": counts, "valid_pixels": vp,
                          "tile_pixels": tile_pixels})

        payload = {"bin_edges": edges, "tiles": tiles,
                   "bmax_cutoff": cutoff, "threshold_range": threshold_range}
        outcome = bmax_otsu(payload)

        pooled = [0] * bins
        for idx in outcome["selected_tiles"]:
            cts = tiles[idx]["counts"]
            for i in range(bins):
                pooled[i] += cts[i]
        results[date] = {"outcome": outcome, "pooled": pooled,
                         "valid_pixels": valid_pixels_list}
        print("DATE", date, outcome["status"], "selected:", len(outcome["selected_tiles"]))

    # Water / flood images -------------------------------------------------
    waters = {}
    for date in ("pre", "post"):
        outcome = results[date]["outcome"]
        if outcome["status"] == "OK":
            waters[date] = vv[date].lt(outcome["threshold"]).updateMask(county)
        else:
            waters[date] = vv[date].multiply(0).updateMask(ee.Image(0))

    known = (wc.eq(1).Or(wc.eq(2)).Or(wc.eq(3)).unmask(0)
             .Or(wc.mask().Not().And(obs.gt(0)).unmask(0)))
    permanent = wc.eq(3).unmask(0)
    flood = (waters["post"].And(waters["pre"].Not())
             .And(permanent.Not()).updateMask(known))

    outputs = {
        "pre_water": rio.save_raster(waters["pre"], "pre_water"),
        "post_water": rio.save_raster(waters["post"], "post_water"),
        "flood": rio.save_raster(flood, "flood"),
    }

    # result.json ------------------------------------------------------------
    def date_record(date):
        r = results[date]
        outcome = r["outcome"]
        pooled = []
        for c in r["pooled"]:
            if isinstance(c, float) and c.is_integer():
                pooled.append(int(c))
            else:
                pooled.append(c)
        return {
            "status": outcome["status"],
            "tile_valid_pixels": [int(v) for v in r["valid_pixels"]],
            "tile_bmax": [None if v is None else float(v) for v in outcome["tile_bmax"]],
            "selected_tiles": [int(i) for i in outcome["selected_tiles"]],
            "split_index": None if outcome["split_index"] is None else int(outcome["split_index"]),
            "threshold": None if outcome["threshold"] is None else float(outcome["threshold"]),
            "criterion": None if outcome["criterion"] is None else float(outcome["criterion"]),
            "pooled_histogram_counts": pooled,
        }

    both_ok = (results["pre"]["outcome"]["status"] == "OK"
               and results["post"]["outcome"]["status"] == "OK")
    result = {
        "status": "OK" if both_ok else "NO_BIMODAL_TILE",
        "pre": date_record("pre"),
        "post": date_record("post"),
        "outputs": outputs,
    }
    Path("result.json").write_text(json.dumps(result, allow_nan=False), encoding="utf-8")
    print("DONE", result["status"])


if __name__ == "__main__":
    main()
