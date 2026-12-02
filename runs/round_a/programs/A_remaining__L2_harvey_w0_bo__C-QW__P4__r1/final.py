"""L2: tile-based Bmax-Otsu pre/post flood workflow.

Module layout
-------------
* ``bmax_otsu(payload)``  -- pure function (no GEE, no file/network I/O) that
  implements the required eligibility / Bmax / selection / pooling / Otsu
  calculation and returns exactly the fields ``status``, ``tile_bmax``,
  ``selected_tiles``, ``split_index``, ``threshold``, ``criterion``.
* ``main()`` behind ``if __name__ == "__main__":`` -- reads task.json, calls
  ``runner_io_main.get_inputs()`` before any other Earth Engine call, collects
  the per-tile fixedHistogram and count reductions for both Sentinel-1 dates,
  calls ``bmax_otsu`` once per date with the actual GEE results, builds the
  water/flood images from the returned thresholds, exports them with
  ``runner_io_main.save_raster`` (each allowed output exactly once) and writes
  result.json.
"""

import json
import math
import os
import sys

import ee  # import only; never initialized at import time


# ---------------------------------------------------------------------------
# Pure function (contract: "bmax_otsu")
# ---------------------------------------------------------------------------

def bmax_otsu(payload):
    """Pure Bmax + pooled-Otsu computation.

    Input contract:
      payload["bin_edges"]: B+1 strictly increasing finite edges, B >= 1.
      payload["tiles"]: non-empty list of tiles in row-major order; each tile
        has "counts" (B nonnegative finite numbers, fractions permitted),
        "valid_pixels" (integer, 0 <= valid_pixels <= tile_pixels) and
        "tile_pixels" (integer > 0).
      payload["bmax_cutoff"]: number with 0 < cutoff < 1.
      payload["threshold_range"]: inclusive [lo, hi] with lo <= hi.

    Returns a dict with exactly the keys: status, tile_bmax, selected_tiles,
    split_index, threshold, criterion (plain Python float/int/None values).
    """
    edges = [float(v) for v in payload["bin_edges"]]
    if len(edges) < 2:
        raise ValueError("bin_edges must contain at least two edges")
    n_bins = len(edges) - 1

    tiles = list(payload["tiles"])
    if not tiles:
        raise ValueError("tiles must be non-empty")

    cutoff = float(payload["bmax_cutoff"])
    lo = float(payload["threshold_range"][0])
    hi = float(payload["threshold_range"][1])

    # Bin centres x_i = (edge_i + edge_{i+1}) / 2.
    centres = [0.5 * (edges[i] + edges[i + 1]) for i in range(n_bins)]

    # Candidate splits s = 0..B-2 whose threshold edge_(s+1) lies in [lo, hi].
    candidates = [s for s in range(n_bins - 1) if lo <= edges[s + 1] <= hi]

    def etas_for(counts):
        """eta(s) per candidate split, or None if the whole histogram is
        undefined (total count 0 or fewer than two positive-count bins)."""
        total = math.fsum(counts)
        if not total > 0.0:
            return None
        positive = 0
        for c in counts:
            if c > 0.0:
                positive += 1
        if positive < 2:
            # sigma_T^2 is then exactly zero -> undefined (rule applied
            # directly, not via a floating-point variance test).
            return None
        mean = math.fsum(c * x for c, x in zip(counts, centres)) / total
        var = math.fsum(c * (x - mean) * (x - mean)
                        for c, x in zip(counts, centres)) / total
        if not var > 0.0:
            # Unreachable with >= 2 positive bins and strictly increasing
            # edges; guarded anyway to avoid a division by zero.
            return None
        pref_c = [0.0] * (n_bins + 1)
        pref_m = [0.0] * (n_bins + 1)
        for i in range(n_bins):
            pref_c[i + 1] = pref_c[i] + counts[i]
            pref_m[i + 1] = pref_m[i] + counts[i] * centres[i]
        out = []
        for s in candidates:
            c0 = pref_c[s + 1]
            c1 = total - c0
            if c0 <= 0.0 or c1 <= 0.0:
                out.append(None)  # undefined candidate split
                continue
            m0 = pref_m[s + 1] / c0
            m1 = (pref_m[n_bins] - pref_m[s + 1]) / c1
            p0 = c0 / total
            p1 = c1 / total
            out.append(p0 * p1 * (m0 - m1) * (m0 - m1) / var)
        return out

    tile_bmax = []
    selected_tiles = []
    selected_counts = []
    for idx, tile in enumerate(tiles):
        counts = [float(c) for c in tile["counts"]]
        if len(counts) != n_bins:
            raise ValueError("tile counts length does not match bin_edges")
        valid_pixels = int(tile["valid_pixels"])
        tile_pixels = int(tile["tile_pixels"])
        # 1. Eligibility: 2 * valid_pixels >= tile_pixels.
        if tile_pixels <= 0 or 2 * valid_pixels < tile_pixels:
            tile_bmax.append(None)
            continue
        # 2. Bmax: maximum eta over defined candidates (null if undefined).
        etas = etas_for(counts)
        if etas is None:
            tile_bmax.append(None)
            continue
        defined = [v for v in etas if v is not None]
        if not defined:
            tile_bmax.append(None)
            continue
        bmax = max(defined)
        tile_bmax.append(float(bmax))
        # 3. Selection: strictly greater than the cutoff.
        if bmax > cutoff:
            selected_tiles.append(idx)
            selected_counts.append(counts)

    if not selected_tiles:
        return {
            "status": "NO_BIMODAL_TILE",
            "tile_bmax": tile_bmax,
            "selected_tiles": [],
            "split_index": None,
            "threshold": None,
            "criterion": None,
        }

    # 4. Pooling: bin-wise sum over all selected tiles.
    pooled = [math.fsum(col) for col in zip(*selected_counts)]

    # 5. Otsu split on the pooled histogram.
    etas = etas_for(pooled)
    pairs = []
    if etas is not None:
        pairs = [(s, v) for s, v in zip(candidates, etas) if v is not None]
    if not pairs:
        return {
            "status": "NO_BIMODAL_TILE",
            "tile_bmax": tile_bmax,
            "selected_tiles": [],
            "split_index": None,
            "threshold": None,
            "criterion": None,
        }
    eta_max = max(v for _, v in pairs)
    best_s, best_e = pairs[0]
    for s, v in pairs:  # candidates are ascending -> smallest s within 1e-12
        if v >= eta_max - 1e-12:
            best_s, best_e = s, v
            break
    return {
        "status": "OK",
        "tile_bmax": tile_bmax,
        "selected_tiles": [int(i) for i in selected_tiles],
        "split_index": int(best_s),
        "threshold": float(edges[best_s + 1]),
        "criterion": float(best_e),
    }


# ---------------------------------------------------------------------------
# Main-flow helpers (no GEE work at import time)
# ---------------------------------------------------------------------------

def _resolve_input_path(name):
    here = os.path.dirname(os.path.abspath(__file__)) if "__file__" in globals() else os.getcwd()
    for directory in (os.getcwd(), here):
        candidate = os.path.join(directory, name)
        if os.path.isfile(candidate):
            return candidate
    return os.path.join(os.getcwd(), name)


def _json_number(value):
    """Plain Python int for integral values, else float; never numpy."""
    if value is None or isinstance(value, bool):
        return value
    f = float(value)
    if f.is_integer():
        return int(f)
    return f


def _extract_inputs(inputs):
    """Identify county_mask, jrc_waterclass and jrc_valid_obs from whatever
    container runner_io_main.get_inputs() returns (dict / 3-sequence /
    object with attributes)."""
    if isinstance(inputs, (tuple, list)) and len(inputs) >= 3:
        return inputs[0], inputs[1], inputs[2]
    if isinstance(inputs, dict):
        items = list(inputs.items())
    else:
        items = [(k, getattr(inputs, k)) for k in dir(inputs) if not k.startswith("_")]
    county = waterclass = valid_obs = None
    for key, value in items:
        kl = str(key).lower().replace("-", "_")
        if county is None and ("county" in kl or kl in ("mask", "b1")):
            county = value
        if waterclass is None and ("waterclass" in kl or "water_class" in kl):
            waterclass = value
        if valid_obs is None and ("valid_obs" in kl or "validobs" in kl):
            valid_obs = value
    if county is None or waterclass is None or valid_obs is None:
        raise RuntimeError("unable to identify county_mask / jrc_waterclass / jrc_valid_obs")
    return county, waterclass, valid_obs


def _parse_hist(res, nbins):
    """Histogram reduction result -> list of nbins float counts.

    Missing/null/empty results give all-zero counts; a malformed non-empty
    histogram is an error.
    """
    if res is None or (isinstance(res, dict) and len(res) == 0):
        return [0.0] * nbins
    if not isinstance(res, dict):
        raise ValueError("malformed histogram reduction result")
    hist = None
    for value in res.values():
        if value is None:
            continue
        if isinstance(value, list):
            if hist is not None:
                raise ValueError("malformed histogram reduction result")
            hist = value
        else:
            raise ValueError("unexpected scalar in histogram reduction result")
    if hist is None or len(hist) == 0:
        return [0.0] * nbins
    if len(hist) != nbins:
        raise ValueError("malformed histogram length")
    counts = []
    for entry in hist:
        if isinstance(entry, (list, tuple)):
            if len(entry) < 2 or isinstance(entry[1], bool) \
                    or not isinstance(entry[1], (int, float)):
                raise ValueError("malformed histogram entry")
            counts.append(float(entry[1]))
        elif isinstance(entry, (int, float)) and not isinstance(entry, bool):
            counts.append(float(entry))
        else:
            raise ValueError("malformed histogram entry")
    return counts


def _parse_count(res):
    """Count reduction result -> int valid_pixels (0 for missing/null)."""
    if res is None or (isinstance(res, dict) and len(res) == 0):
        return 0
    if not isinstance(res, dict):
        raise ValueError("malformed count reduction result")
    vals = [v for v in res.values() if v is not None]
    if not vals:
        return 0
    if len(vals) != 1 or isinstance(vals[0], bool) \
            or not isinstance(vals[0], (int, float)):
        raise ValueError("malformed count reduction result")
    return int(round(float(vals[0])))


def _collect_date_stats(vv, county_mask, rects, crs, crs_transform,
                        tile_scale, max_pixels, nbins, hmin, hmax):
    """Per-tile histogram + valid-pixel count for one date.

    Uses exactly ee.Reducer.fixedHistogram(min, max, bins, False).unweighted()
    for the histogram transport and ee.Reducer.count() for valid_pixels, with
    explicit crs/crsTransform (no scale), tileScale and maxPixels from
    task.json and bestEffort=False.  All per-tile reductions of one kind are
    batched into a single ee.Dictionary request.
    """
    masked = vv.updateMask(county_mask)  # county AND VV observation mask
    hist_reducer = ee.Reducer.fixedHistogram(hmin, hmax, nbins, False).unweighted()
    count_reducer = ee.Reducer.count()

    per_hist = {}
    per_count = {}
    for idx, rect in enumerate(rects):
        per_hist[str(idx)] = masked.reduceRegion(
            reducer=hist_reducer, geometry=rect, crs=crs,
            crsTransform=crs_transform, tileScale=tile_scale,
            maxPixels=max_pixels, bestEffort=False)
        per_count[str(idx)] = masked.reduceRegion(
            reducer=count_reducer, geometry=rect, crs=crs,
            crsTransform=crs_transform, tileScale=tile_scale,
            maxPixels=max_pixels, bestEffort=False)

    hist_raw = ee.Dictionary(per_hist).getInfo()
    count_raw = ee.Dictionary(per_count).getInfo()

    counts_list = []
    valid_list = []
    for idx in range(len(rects)):
        hres = hist_raw.get(str(idx)) if isinstance(hist_raw, dict) else None
        cres = count_raw.get(str(idx)) if isinstance(count_raw, dict) else None
        counts_list.append(_parse_hist(hres, nbins))
        valid_list.append(_parse_count(cres))
    return counts_list, valid_list


def _receipt_default(obj):
    if isinstance(obj, (set, frozenset, tuple)):
        return list(obj)
    if isinstance(obj, bytes):
        return obj.decode("utf-8", "replace")
    return str(obj)


# ---------------------------------------------------------------------------
# Main flow
# ---------------------------------------------------------------------------

def main():
    task_path = _resolve_input_path("task.json")
    with open(task_path, "r", encoding="utf-8") as fh:
        task = json.load(fh)

    here = os.path.dirname(os.path.abspath(__file__)) if "__file__" in globals() else os.getcwd()
    if here not in sys.path:
        sys.path.insert(0, here)
    import runner_io_main

    # Must be the first Earth Engine-related call; initializes the project and
    # verifies the county asset metadata.
    inputs = runner_io_main.get_inputs()
    county_mask, jrc_waterclass, jrc_valid_obs = _extract_inputs(inputs)

    crs = str(task["crs"])
    ta, tb, tc, td, te, tf = [float(v) for v in task["window_transform"]]
    crs_transform = [ta, tb, tc, td, te, tf]
    width = int(task["width"])
    height = int(task["height"])
    tile_size = int(task["tile_size"])
    tile_pixels = tile_size * tile_size
    max_pixels = int(task["max_pixels"])
    tile_scale = int(task["tile_scale"])
    hmin = float(task["histogram"]["min"])
    hmax = float(task["histogram"]["max"])
    nbins = int(task["histogram"]["bins"])
    step = (hmax - hmin) / nbins
    edges = [hmin + i * step for i in range(nbins + 1)]
    cutoff = float(task["bmax_cutoff"])
    thr_range = [float(task["threshold_range"][0]), float(task["threshold_range"][1])]
    out_band = str(task.get("county_asset_band", "b1"))

    proj = ee.Projection(crs)

    # Fixed tiles: row-major id = ncols*i + j over the frozen affine grid.
    nrows = height // tile_size
    ncols = width // tile_size
    rects = []
    for i in range(nrows):
        for j in range(ncols):
            col0 = tile_size * j
            col1 = tile_size * (j + 1)
            row0 = tile_size * i
            row1 = tile_size * (i + 1)
            xs = [ta * col0 + tb * row0 + tc, ta * col1 + tb * row0 + tc,
                  ta * col0 + tb * row1 + tc, ta * col1 + tb * row1 + tc]
            ys = [td * col0 + te * row0 + tf, td * col1 + te * row0 + tf,
                  td * col0 + te * row1 + tf, td * col1 + te * row1 + tf]
            rects.append(ee.Geometry.Rectangle(
                [min(xs), min(ys), max(xs), max(ys)],
                proj=proj, geodesic=False))

    # Only VV (already dB); observation masks preserved, no extra processing.
    vv_pre = ee.Image(str(task["pre_id"])).select("VV")
    vv_post = ee.Image(str(task["post_id"])).select("VV")

    date_stats = {}
    for key, vv in (("pre", vv_pre), ("post", vv_post)):
        counts_list, valid_list = _collect_date_stats(
            vv, county_mask, rects, crs, crs_transform, tile_scale,
            max_pixels, nbins, hmin, hmax)
        if len(counts_list) != nrows * ncols:
            raise RuntimeError("unexpected number of tile reduction results")

        tiles_payload = []
        for idx in range(len(rects)):
            tiles_payload.append({
                "counts": counts_list[idx],
                "valid_pixels": int(valid_list[idx]),
                "tile_pixels": tile_pixels,
            })

        # Exactly one pure-function call per date, with the actual GEE results.
        res = bmax_otsu({
            "bin_edges": edges,
            "tiles": tiles_payload,
            "bmax_cutoff": cutoff,
            "threshold_range": thr_range,
        })

        # Pooled histogram for reporting: bin-wise sum over selected tiles.
        pooled = [0.0] * nbins
        for ti in res["selected_tiles"]:
            cts = counts_list[int(ti)]
            for k in range(nbins):
                pooled[k] += cts[k]

        entry = {
            "status": str(res["status"]),
            "tile_valid_pixels": [int(v) for v in valid_list],
            "tile_bmax": [None if v is None else float(v) for v in res["tile_bmax"]],
            "selected_tiles": [int(v) for v in res["selected_tiles"]],
            "split_index": None if res["split_index"] is None else int(res["split_index"]),
            "threshold": None if res["threshold"] is None else float(res["threshold"]),
            "criterion": None if res["criterion"] is None else float(res["criterion"]),
            "pooled_histogram_counts": [_json_number(p) for p in pooled],
        }
        date_stats[key] = entry

    pre_entry = date_stats["pre"]
    post_entry = date_stats["post"]

    # ---------------- classification images ----------------
    def water_for(vv, entry):
        if entry["status"] == "OK" and entry["threshold"] is not None:
            # water = VV < threshold (equality is non-water), defined at every
            # county pixel where that date's VV is unmasked; never selfMasked.
            return vv.lt(entry["threshold"]).updateMask(county_mask).rename(out_band)
        # No result for this date: entirely masked inside the county.
        return county_mask.rename(out_band).updateMask(0)

    pre_water = water_for(vv_pre, pre_entry)
    post_water = water_for(vv_post, post_entry)

    if pre_entry["status"] == "OK" and post_entry["status"] == "OK":
        wc0 = jrc_waterclass.unmask(0, False)
        vo0 = jrc_valid_obs.unmask(0, False)
        wc_mask0 = jrc_waterclass.mask().unmask(0, False)
        # JRC known: waterClass in {1,2,3} OR (waterClass masked AND valid_obs>0)
        known = wc0.gte(1).And(wc0.lte(3)).Or(wc_mask0.Not().And(vo0.gt(0)))
        # Permanent water: waterClass == 3 (masked waterClass is not permanent)
        not_permanent = wc0.eq(3).Not()
        pre_w = vv_pre.lt(pre_entry["threshold"])
        post_w = vv_post.lt(post_entry["threshold"])
        # flood = post_water AND NOT pre_water AND NOT permanent, defined where
        # county AND both VV observations (binary-op masks) AND JRC known.
        flood = (post_w.And(pre_w.Not()).And(not_permanent)
                 .updateMask(county_mask)
                 .updateMask(known)
                 .rename(out_band))
    else:
        flood = county_mask.rename(out_band).updateMask(0)

    # ---------------- exports (each allowed output exactly once) ----------------
    receipts = {
        "pre_water": runner_io_main.save_raster(pre_water, "pre_water"),
        "post_water": runner_io_main.save_raster(post_water, "post_water"),
        "flood": runner_io_main.save_raster(flood, "flood"),
    }

    both_ok = pre_entry["status"] == "OK" and post_entry["status"] == "OK"
    exports_ok = all(receipts.get(k) is not None
                     for k in ("pre_water", "post_water", "flood"))
    top_status = "OK" if (both_ok and exports_ok) else "NO_BIMODAL_TILE"

    result = {
        "status": top_status,
        "pre": pre_entry,
        "post": post_entry,
        "outputs": receipts,
    }

    out_path = os.path.join(os.getcwd(), "result.json")
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(result, fh, ensure_ascii=False, allow_nan=False,
                  indent=2, default=_receipt_default)
        fh.write("\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
