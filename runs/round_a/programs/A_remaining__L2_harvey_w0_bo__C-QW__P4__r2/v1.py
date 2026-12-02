"""L2: tile-based Bmax-Otsu pre/post flood workflow (solution.py).

Module import is side-effect free: no Earth Engine initialisation and no main
flow execution at import time.  The pure function ``bmax_otsu`` performs no
GEE call and no file/network I/O.
"""

import json
import math
import os
import time


# --------------------------------------------------------------------------
# Pure function (contract: bmax_otsu)
# --------------------------------------------------------------------------

def _histogram_etas(counts, centers, candidates):
    """Return {split_index: eta} for all defined candidate splits.

    Returns None when the whole histogram's eta is undefined: total count is
    zero or fewer than two bins have a positive count (sigma_T^2 is then
    exactly zero; the rule is applied directly on the counts).
    """
    total = 0.0
    positive_bins = 0
    for c in counts:
        total += c
        if c > 0.0:
            positive_bins += 1
    if not (total > 0.0) or positive_bins < 2:
        return None

    n = len(counts)
    csum = [0.0] * (n + 1)
    wsum = [0.0] * (n + 1)
    for i in range(n):
        csum[i + 1] = csum[i] + counts[i]
        wsum[i + 1] = wsum[i] + counts[i] * centers[i]

    mean = wsum[n] / total
    var = 0.0
    for i in range(n):
        dev = centers[i] - mean
        var += counts[i] * dev * dev
    var /= total
    if not math.isfinite(var) or not (var > 0.0):
        # Cannot happen for contract-valid inputs with >= 2 positive bins and
        # strictly increasing edges; treated as undefined defensively.
        return None

    etas = {}
    for s in candidates:
        c0 = csum[s + 1]
        c1 = total - c0
        if c0 <= 0.0 or c1 <= 0.0:
            continue  # candidate undefined: a class has total count 0
        m0 = wsum[s + 1] / c0
        m1 = (wsum[n] - wsum[s + 1]) / c1
        p0 = c0 / total
        p1 = c1 / total
        eta = p0 * p1 * ((m0 - m1) ** 2) / var
        if math.isfinite(eta):
            etas[s] = eta
    return etas


def bmax_otsu(payload):
    """Pure Bmax-Otsu decision over per-tile fixed histograms.

    payload keys: bin_edges (B+1 strictly increasing finite edges), tiles
    (non-empty row-major list; each with counts, valid_pixels, tile_pixels),
    bmax_cutoff (0 < c < 1), threshold_range (inclusive [lo, hi], lo <= hi).
    Returns dict with status, tile_bmax, selected_tiles, split_index,
    threshold, criterion (plain Python types only; no NaN/Infinity).
    """
    edges = [float(x) for x in payload["bin_edges"]]
    tiles = list(payload["tiles"])
    cutoff = float(payload["bmax_cutoff"])
    lo = float(payload["threshold_range"][0])
    hi = float(payload["threshold_range"][1])

    n_bins = len(edges) - 1
    centers = [0.5 * (edges[i] + edges[i + 1]) for i in range(n_bins)]
    candidates = [s for s in range(n_bins - 1) if lo <= edges[s + 1] <= hi]

    tile_bmax = []
    selected_tiles = []
    all_counts = []
    for idx, tile in enumerate(tiles):
        counts = [float(c) for c in tile["counts"]]
        all_counts.append(counts)
        valid_pixels = int(tile["valid_pixels"])
        tile_pixel_count = int(tile["tile_pixels"])
        bmax = None
        if tile_pixel_count > 0 and 2 * valid_pixels >= tile_pixel_count:
            etas = _histogram_etas(counts, centers, candidates)
            if etas:
                bmax = max(etas.values())
        tile_bmax.append(None if bmax is None else float(bmax))
        if bmax is not None and bmax > cutoff:
            selected_tiles.append(idx)

    if not selected_tiles:
        return {
            "status": "NO_BIMODAL_TILE",
            "tile_bmax": tile_bmax,
            "selected_tiles": [],
            "split_index": None,
            "threshold": None,
            "criterion": None,
        }

    pooled = [0.0] * n_bins
    for idx in selected_tiles:
        row = all_counts[idx]
        for i in range(n_bins):
            pooled[i] += row[i]

    etas = _histogram_etas(pooled, centers, candidates)
    if not etas:
        # Unreachable for contract-valid inputs once a tile is selected.
        return {
            "status": "NO_BIMODAL_TILE",
            "tile_bmax": tile_bmax,
            "selected_tiles": [],
            "split_index": None,
            "threshold": None,
            "criterion": None,
        }

    eta_max = max(etas.values())
    best_split = None
    for s in candidates:
        if s in etas and etas[s] >= eta_max - 1e-12:
            best_split = s
            break

    return {
        "status": "OK",
        "tile_bmax": tile_bmax,
        "selected_tiles": selected_tiles,
        "split_index": int(best_split),
        "threshold": float(edges[best_split + 1]),
        "criterion": float(etas[best_split]),
    }


# --------------------------------------------------------------------------
# Local helpers (no GEE, no I/O)
# --------------------------------------------------------------------------

def _unpack_inputs(inputs):
    names = ("county_mask", "jrc_waterclass", "jrc_valid_obs")
    if isinstance(inputs, dict) and all(n in inputs for n in names):
        return tuple(inputs[n] for n in names)
    if isinstance(inputs, (tuple, list)) and len(inputs) == 3:
        return tuple(inputs)
    if all(hasattr(inputs, n) for n in names):
        return tuple(getattr(inputs, n) for n in names)
    if isinstance(inputs, dict):
        vals = list(inputs.values())
        if len(vals) == 3:
            return tuple(vals)
    raise ValueError("unrecognised get_inputs() result structure")


def _single_reduction_value(res):
    if isinstance(res, dict):
        vals = list(res.values())
        if len(vals) == 1:
            return vals[0]
        raise ValueError("unexpected reduction result keys: %r" % (sorted(res.keys()),))
    return res


def _clean_count_number(value, what):
    if value is None or isinstance(value, bool):
        raise ValueError("malformed %s value: %r" % (what, value))
    if isinstance(value, int):
        return int(value)
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError("non-finite %s value: %r" % (what, value))
        if value.is_integer():
            return int(value)
        raise ValueError("non-integral %s value: %r" % (what, value))
    raise ValueError("malformed %s value: %r" % (what, value))


def _parse_histogram_result(res, n_bins):
    """Missing/null/empty reduction results give n_bins zero counts.

    A malformed non-empty histogram is an error.
    """
    value = _single_reduction_value(res) if res is not None else None
    if value is None:
        return [0] * n_bins
    if isinstance(value, list):
        if len(value) == 0:
            return [0] * n_bins
        if len(value) != n_bins:
            raise ValueError("malformed histogram: %d entries (expected %d)"
                             % (len(value), n_bins))
        counts = []
        for entry in value:
            if not isinstance(entry, (list, tuple)) or len(entry) != 2:
                raise ValueError("malformed histogram entry: %r" % (entry,))
            counts.append(_clean_count_number(entry[1], "histogram count"))
        return counts
    raise ValueError("malformed histogram result: %r" % (value,))


def _parse_count_result(res):
    value = _single_reduction_value(res) if res is not None else None
    if value is None:
        return 0
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return _clean_count_number(value, "valid-pixel count")
    raise ValueError("malformed count result: %r" % (value,))


def _jsonable(obj):
    if obj is None or isinstance(obj, str) or isinstance(obj, bool):
        return obj
    if isinstance(obj, int):
        return int(obj)
    if isinstance(obj, float):
        if not math.isfinite(obj):
            raise ValueError("non-finite float in JSON output")
        return float(obj)
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    return str(obj)


# --------------------------------------------------------------------------
# Main flow (executed only as a script, after runner_io_main.get_inputs())
# --------------------------------------------------------------------------

def main():
    import ee
    import runner_io_main

    task_path = "task.json"
    if not os.path.exists(task_path):
        task_path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                 "task.json")
    with open(task_path, "r", encoding="utf-8") as fh:
        task = json.load(fh)

    # Must be the first Earth Engine related call; initialises the project.
    inputs = runner_io_main.get_inputs()
    county_mask, jrc_waterclass, jrc_valid_obs = _unpack_inputs(inputs)

    crs = task["crs"]
    transform = list(task["window_transform"])
    proj = ee.Projection(crs)
    width = int(task["width"])
    height = int(task["height"])
    tile_size = int(task["tile_size"])
    n_cols = width // tile_size
    n_rows = height // tile_size
    n_tiles = n_rows * n_cols
    tile_pixels = tile_size * tile_size

    hist_cfg = task["histogram"]
    hist_min = hist_cfg["min"]
    hist_max = hist_cfg["max"]
    n_bins = int(hist_cfg["bins"])
    step = (float(hist_max) - float(hist_min)) / float(n_bins)
    bin_edges = [float(hist_min) + i * step for i in range(n_bins + 1)]

    max_pixels = int(task["max_pixels"])
    tile_scale = int(task["tile_scale"])
    threshold_range = list(task["threshold_range"])
    bmax_cutoff = task["bmax_cutoff"]

    # Tile rectangles in row-major order: tile (i, j) -> id = n_cols * i + j.
    a, b, c, d, e, f = transform
    tile_geoms = []
    for i in range(n_rows):
        for j in range(n_cols):
            x_tl = c + a * (tile_size * j) + b * (tile_size * i)
            y_tl = f + d * (tile_size * j) + e * (tile_size * i)
            x_br = c + a * (tile_size * (j + 1)) + b * (tile_size * (i + 1))
            y_br = f + d * (tile_size * (j + 1)) + e * (tile_size * (i + 1))
            coords = [min(x_tl, x_br), min(y_tl, y_br),
                      max(x_tl, x_br), max(y_tl, y_br)]
            tile_geoms.append(
                ee.Geometry.Rectangle(coords, proj=proj, geodesic=False))

    # Exactly the required reducers, constructed once and reused per region.
    hist_reducer = ee.Reducer.fixedHistogram(hist_min, hist_max, n_bins,
                                             False).unweighted()
    count_reducer = ee.Reducer.count()

    def _get_info_with_retry(computed, attempts=6):
        last_error = None
        for attempt in range(attempts):
            try:
                return computed.getInfo()
            except ee.ee_exception.EEException as exc:
                message = str(exc)
                transient = ("429" in message
                             or "Too many concurrent" in message
                             or "Too Many Requests" in message
                             or "rate" in message.lower()
                             or "500" in message
                             or "503" in message
                             or "timed out" in message.lower()
                             or "Deadline" in message)
                if not transient or attempt == attempts - 1:
                    raise
                last_error = exc
                time.sleep(2.0 * (attempt + 1))
        if last_error is not None:
            raise last_error
        raise RuntimeError("unreachable retry state")

    def gather_tile_reductions(vv_image):
        masked_vv = vv_image.updateMask(county_mask)
        hists = [None] * n_tiles
        valid_pixels = [None] * n_tiles
        for t in range(n_tiles):
            geom = tile_geoms[t]
            hist_result = _get_info_with_retry(masked_vv.reduceRegion(
                reducer=hist_reducer,
                geometry=geom,
                crs=crs,
                crsTransform=transform,
                bestEffort=False,
                maxPixels=max_pixels,
                tileScale=tile_scale,
            ))
            count_result = _get_info_with_retry(masked_vv.reduceRegion(
                reducer=count_reducer,
                geometry=geom,
                crs=crs,
                crsTransform=transform,
                bestEffort=False,
                maxPixels=max_pixels,
                tileScale=tile_scale,
            ))
            hists[t] = _parse_histogram_result(hist_result, n_bins)
            valid_pixels[t] = _parse_count_result(count_result)
            if (t + 1) % 16 == 0:
                print("  tiles reduced:", t + 1, "/", n_tiles)
        return hists, valid_pixels

    def analyse_date(vv_image):
        hists, valid_pixels = gather_tile_reductions(vv_image)
        tiles_payload = [
            {"counts": hists[t],
             "valid_pixels": valid_pixels[t],
             "tile_pixels": tile_pixels}
            for t in range(n_tiles)
        ]
        payload = {
            "bin_edges": bin_edges,
            "tiles": tiles_payload,
            "bmax_cutoff": bmax_cutoff,
            "threshold_range": threshold_range,
        }
        decision = bmax_otsu(payload)

        pooled = [0] * n_bins
        for t in decision["selected_tiles"]:
            for i in range(n_bins):
                pooled[i] += hists[t][i]

        date_result = {
            "status": decision["status"],
            "tile_valid_pixels": [int(v) for v in valid_pixels],
            "tile_bmax": [None if v is None else float(v)
                          for v in decision["tile_bmax"]],
            "selected_tiles": [int(v) for v in decision["selected_tiles"]],
            "split_index": (None if decision["split_index"] is None
                            else int(decision["split_index"])),
            "threshold": (None if decision["threshold"] is None
                          else float(decision["threshold"])),
            "criterion": (None if decision["criterion"] is None
                          else float(decision["criterion"])),
            "pooled_histogram_counts": [_jsonable(v) for v in pooled],
        }
        return date_result

    vv_pre = ee.Image(task["pre_id"]).select("VV")
    vv_post = ee.Image(task["post_id"]).select("VV")

    print("reducing pre-date tiles ...")
    pre_result = analyse_date(vv_pre)
    print("pre status:", pre_result["status"],
          "selected:", len(pre_result["selected_tiles"]))
    print("reducing post-date tiles ...")
    post_result = analyse_date(vv_post)
    print("post status:", post_result["status"],
          "selected:", len(post_result["selected_tiles"]))

    # JRC layers: known = waterClass in {1,2,3} OR (waterClass masked AND
    # valid_obs > 0); permanent = waterClass == 3.  Band names are unified
    # before binary ops so EE pairs them.
    wc = jrc_waterclass
    vo = jrc_valid_obs
    explicit_known = wc.gte(1).And(wc.lte(3)).unmask(0).rename("k")
    masked_wc = wc.mask().Not().rename("k")
    obs_positive = vo.gt(0).unmask(0).rename("k")
    known = explicit_known.Or(masked_wc.And(obs_positive)).unmask(0).rename(
        "classification")
    permanent = wc.eq(3).unmask(0).rename("classification")

    fully_masked = ee.Image.constant(0).updateMask(ee.Image.constant(0))

    def water_image(vv_image, date_result):
        if date_result["status"] == "OK" and date_result["threshold"] is not None:
            return (vv_image.lt(float(date_result["threshold"]))
                    .rename("classification")
                    .updateMask(county_mask))
        return fully_masked.rename("classification")

    pre_water = water_image(vv_pre, pre_result)
    post_water = water_image(vv_post, post_result)

    if pre_result["status"] == "OK" and post_result["status"] == "OK":
        flood = (post_water.And(pre_water.Not()).And(permanent.Not())
                 .updateMask(known)
                 .updateMask(county_mask))
    else:
        flood = fully_masked.rename("classification")

    receipts = {}
    for name, image in (("pre_water", pre_water),
                        ("post_water", post_water),
                        ("flood", flood)):
        print("exporting", name, "...")
        receipts[name] = runner_io_main.save_raster(image, name)
        print("receipt for", name, ":", receipts[name])

    both_ok = (pre_result["status"] == "OK" and post_result["status"] == "OK")
    top_status = "OK" if both_ok else "NO_BIMODAL_TILE"

    result = {
        "status": top_status,
        "pre": _jsonable(pre_result),
        "post": _jsonable(post_result),
        "outputs": _jsonable(receipts),
    }

    with open("result.json", "w", encoding="utf-8") as fh:
        json.dump(result, fh, allow_nan=False, indent=2)
        fh.write("\n")
    print("wrote result.json with status", top_status)


if __name__ == "__main__":
    main()
