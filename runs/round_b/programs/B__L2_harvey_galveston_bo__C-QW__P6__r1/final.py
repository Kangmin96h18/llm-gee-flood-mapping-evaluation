"""L2 solution: tile-based Bmax-Otsu pre/post flood workflow.

Module import is side-effect free with respect to Earth Engine: the pure
function bmax_otsu() is defined at top level and the GEE workflow runs only
under `if __name__ == "__main__":`.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import ee

import runner_io_s24 as rio


# ---------------------------------------------------------------------------
# Pure function (no GEE, no file/network I/O)
# ---------------------------------------------------------------------------

def bmax_otsu(payload):
    """Tile Bmax screening, selection and pooled Otsu split.

    payload keys:
      bin_edges       : B+1 strictly increasing finite edges (B >= 1)
      tiles           : non-empty list of dicts with
                        counts (B nonnegative finite numbers),
                        valid_pixels (int, 0 <= vp <= tile_pixels),
                        tile_pixels (int > 0)
      bmax_cutoff     : 0 < cutoff < 1
      threshold_range : inclusive [lo, hi], lo <= hi

    Returns dict with exactly:
      status, tile_bmax, selected_tiles, split_index, threshold, criterion
    """
    edges = [float(v) for v in payload["bin_edges"]]
    n_bins = len(edges) - 1
    centers = [(edges[i] + edges[i + 1]) / 2.0 for i in range(n_bins)]
    lo = float(payload["threshold_range"][0])
    hi = float(payload["threshold_range"][1])
    cutoff = float(payload["bmax_cutoff"])
    tiles = list(payload["tiles"])

    def candidate_etas(counts):
        """List of (split_index, eta) for defined candidates, or None if the
        whole histogram has undefined eta (zero total count or fewer than two
        bins with positive count -> sigma_T^2 exactly zero)."""
        total = math.fsum(counts)
        positive = 0
        for c in counts:
            if c > 0.0:
                positive += 1
        if not (total > 0.0) or positive < 2:
            return None
        total_cx = math.fsum(c * x for c, x in zip(counts, centers))
        mean = total_cx / total
        var = math.fsum(c * (x - mean) * (x - mean) for c, x in zip(counts, centers)) / total
        if not (var > 0.0):
            return None
        etas = []
        c0 = 0.0
        m0 = 0.0
        for s in range(n_bins - 1):
            c0 += counts[s]
            m0 += counts[s] * centers[s]
            edge = edges[s + 1]
            if edge < lo or edge > hi:
                continue  # candidate split outside the inclusive range
            c1 = total - c0
            if c0 <= 0.0 or c1 <= 0.0:
                continue  # undefined candidate: one class has total count 0
            d = (m0 / c0) - ((total_cx - m0) / c1)
            etas.append((s, (c0 / total) * (c1 / total) * d * d / var))
        return etas

    tile_bmax = []
    counts_all = []
    for tile in tiles:
        counts = [float(v) for v in tile["counts"]]
        counts_all.append(counts)
        valid_pixels = int(tile["valid_pixels"])
        tile_pixels = int(tile["tile_pixels"])
        best = None
        if tile_pixels > 0 and 2 * valid_pixels >= tile_pixels:
            etas = candidate_etas(counts)
            if etas:
                best = max(eta for _, eta in etas)
        tile_bmax.append(None if best is None else float(best))

    selected = [k for k, v in enumerate(tile_bmax) if v is not None and v > cutoff]
    if not selected:
        return {
            "status": "NO_BIMODAL_TILE",
            "tile_bmax": tile_bmax,
            "selected_tiles": [],
            "split_index": None,
            "threshold": None,
            "criterion": None,
        }

    pooled = [math.fsum(counts_all[k][b] for k in selected) for b in range(n_bins)]
    etas = candidate_etas(pooled)
    if not etas:
        return {
            "status": "NO_BIMODAL_TILE",
            "tile_bmax": tile_bmax,
            "selected_tiles": [],
            "split_index": None,
            "threshold": None,
            "criterion": None,
        }
    eta_max = max(eta for _, eta in etas)
    split_index = None
    criterion = None
    for s, eta in etas:
        if eta >= eta_max - 1e-12:
            split_index = s
            criterion = eta
            break
    return {
        "status": "OK",
        "tile_bmax": tile_bmax,
        "selected_tiles": [int(k) for k in selected],
        "split_index": int(split_index),
        "threshold": float(edges[split_index + 1]),
        "criterion": float(criterion),
    }


# ---------------------------------------------------------------------------
# GEE helpers
# ---------------------------------------------------------------------------

def _tile_rect(cfg, i, j, size):
    """Axis-aligned tile rectangle on the frozen affine grid."""
    tr = cfg["window_transform"]
    left = tr[2] + tr[0] * (size * j)
    top = tr[5] + tr[4] * (size * i)
    right = left + tr[0] * size
    bottom = top + tr[4] * size
    return ee.Geometry.Rectangle(
        [min(left, right), min(top, bottom), max(left, right), max(top, bottom)],
        proj=ee.Projection(cfg["crs"]),
        geodesic=False,
    )


def _batch(computations):
    """Force a list of server-side elements, preferring one round trip."""
    try:
        return ee.List(computations).getInfo()
    except Exception:
        return [c.getInfo() for c in computations]


def _parse_histogram(raw, hmin, hmax, nbins):
    """Parse a fixedHistogram result into nbins counts (ints when integral).

    Missing/null/empty results become all-zero counts; malformed non-empty
    results raise ValueError.
    """
    counts = [0] * nbins
    if raw is None:
        return counts
    if not isinstance(raw, (list, tuple)):
        raise ValueError("malformed histogram reduction result")
    if len(raw) == 0:
        return counts
    width = (hmax - hmin) / nbins
    for item in raw:
        if not isinstance(item, (list, tuple)) or len(item) != 2:
            raise ValueError("malformed histogram bin entry")
        left = float(item[0])
        value = float(item[1])
        if not math.isfinite(left) or not math.isfinite(value) or value < 0.0:
            raise ValueError("malformed histogram bin entry")
        idx = int(round((left - hmin) / width))
        if idx < 0 or idx >= nbins:
            raise ValueError("histogram bin edge out of range")
        counts[idx] = int(value) if float(value).is_integer() else value
    return counts


# ---------------------------------------------------------------------------
# Main flow
# ---------------------------------------------------------------------------

def main():
    cfg = json.loads(Path("task.json").read_text(encoding="utf-8"))
    inputs = rio.get_inputs()
    county = inputs["county_mask"]
    wc = inputs["jrc_waterclass"]
    obs = inputs["jrc_valid_obs"]

    hmin = float(cfg["histogram"]["min"])
    hmax = float(cfg["histogram"]["max"])
    nbins = int(cfg["histogram"]["bins"])
    edges = [hmin + i * ((hmax - hmin) / nbins) for i in range(nbins + 1)]

    tile_size = int(cfg["tile_size"])
    n_rows = int(cfg["height"]) // tile_size
    n_cols = int(cfg["width"]) // tile_size
    tile_pixels = tile_size * tile_size
    # row-major order: tile id = n_cols * i + j (8*i + j here)
    rects = [_tile_rect(cfg, i, j, tile_size) for i in range(n_rows) for j in range(n_cols)]

    rargs = {
        "crs": cfg["crs"],
        "crsTransform": cfg["window_transform"],
        "maxPixels": int(cfg["max_pixels"]),
        "tileScale": int(cfg["tile_scale"]),
        "bestEffort": False,
    }
    hist_reducer = ee.Reducer.fixedHistogram(hmin, hmax, nbins, False).unweighted()
    sum_reducer = ee.Reducer.sum().unweighted()

    lo = float(cfg["threshold_range"][0])
    hi = float(cfg["threshold_range"][1])
    cutoff = float(cfg["bmax_cutoff"])

    vv = {}
    dates = {}
    for date in ("pre", "post"):
        image = ee.Image(cfg[date + "_id"]).select("VV")  # already dB, mask preserved
        vv[date] = image
        masked = image.updateMask(county)
        indicator = masked.multiply(0).add(1).rename("valid")
        hist_computations = [
            masked.reduceRegion(reducer=hist_reducer, geometry=g, **rargs).get("VV")
            for g in rects
        ]
        count_computations = [
            indicator.reduceRegion(reducer=sum_reducer, geometry=g, **rargs).get("valid")
            for g in rects
        ]
        hist_raw = _batch(hist_computations)
        counts_raw = _batch(count_computations)

        tiles = []
        valid_list = []
        for k in range(len(rects)):
            counts = _parse_histogram(hist_raw[k], hmin, hmax, nbins)
            raw = counts_raw[k]
            vp = 0 if raw is None else int(round(float(raw)))
            valid_list.append(vp)
            tiles.append({"counts": counts, "valid_pixels": vp, "tile_pixels": tile_pixels})

        res = bmax_otsu({
            "bin_edges": edges,
            "tiles": tiles,
            "bmax_cutoff": cutoff,
            "threshold_range": [lo, hi],
        })

        pooled = [0] * nbins
        for k in res["selected_tiles"]:
            for b in range(nbins):
                pooled[b] += tiles[k]["counts"][b]
        pooled = [int(v) if float(v).is_integer() else float(v) for v in pooled]

        dates[date] = {
            "status": res["status"],
            "tile_valid_pixels": [int(v) for v in valid_list],
            "tile_bmax": res["tile_bmax"],
            "selected_tiles": res["selected_tiles"],
            "split_index": res["split_index"],
            "threshold": res["threshold"],
            "criterion": res["criterion"],
            "pooled_histogram_counts": pooled,
        }
        print(date, dates[date]["status"], dates[date]["threshold"],
              len(dates[date]["selected_tiles"]), flush=True)

    # --- classification ---------------------------------------------------
    empty = ee.Image.constant(0).updateMask(ee.Image.constant(0))
    water = {}
    for date in ("pre", "post"):
        d = dates[date]
        if d["status"] == "OK" and d["threshold"] is not None:
            # water = VV < threshold (equality is non-water), defined on every
            # county pixel that is valid on that date.
            water[date] = vv[date].lt(float(d["threshold"])).updateMask(county)
        else:
            water[date] = empty

    if dates["pre"]["status"] == "OK" and dates["post"]["status"] == "OK":
        known = (wc.eq(1).Or(wc.eq(2)).Or(wc.eq(3)).unmask(0)
                 .Or(wc.mask().Not().And(obs.gt(0)).unmask(0)))
        permanent = wc.eq(3).unmask(0)
        flood = (water["post"].And(water["pre"].Not()).And(permanent.Not())
                 .updateMask(known))
    else:
        flood = empty

    outputs = {
        "pre_water": rio.save_raster(water["pre"], "pre_water"),
        "post_water": rio.save_raster(water["post"], "post_water"),
        "flood": rio.save_raster(flood, "flood"),
    }

    complete = all(outputs[n].get("status") == "completed"
                   for n in ("pre_water", "post_water", "flood"))
    top = ("OK" if dates["pre"]["status"] == "OK" and dates["post"]["status"] == "OK"
           and complete else "NO_BIMODAL_TILE")
    result = {"status": top, "pre": dates["pre"], "post": dates["post"], "outputs": outputs}
    Path("result.json").write_text(json.dumps(result, allow_nan=False), encoding="utf-8")
    print("DONE", top, flush=True)


if __name__ == "__main__":
    main()
