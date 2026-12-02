"""Tile-based Bmax-Otsu pre/post flood workflow (task L2).

Pure function bmax_otsu(payload) implements the specified Bmax tile selection
and pooled Otsu split.  The main flow only runs under __main__, reads
task.json, obtains the supplied inputs through runner_io_main.get_inputs(),
performs the per-tile GEE histogram/count reductions, exports the three
rasters through runner_io_main.save_raster() and writes result.json.
"""

import json
import math
import time

import ee

import runner_io_main


# ---------------------------------------------------------------------------
# Pure function (no GEE, no I/O)
# ---------------------------------------------------------------------------
def bmax_otsu(payload):
    """Bmax tile selection + pooled Otsu split.

    payload keys: bin_edges, tiles (list of dicts with counts / valid_pixels /
    tile_pixels), bmax_cutoff, threshold_range.
    """
    edges = [float(v) for v in payload["bin_edges"]]
    n_bins = len(edges) - 1
    if n_bins < 1:
        raise ValueError("bin_edges must define at least one bin")
    for k in range(len(edges) - 1):
        if not (edges[k + 1] > edges[k]):
            raise ValueError("bin_edges must be strictly increasing")
    for v in edges:
        if not math.isfinite(v):
            raise ValueError("bin_edges must be finite")

    tiles = list(payload["tiles"])
    if not tiles:
        raise ValueError("tiles must be non-empty")

    cutoff = float(payload["bmax_cutoff"])
    if not (0.0 < cutoff < 1.0):
        raise ValueError("bmax_cutoff must be in (0, 1)")

    trange = payload["threshold_range"]
    lo = float(trange[0])
    hi = float(trange[1])
    if lo > hi:
        raise ValueError("threshold_range lo must be <= hi")

    centres = [(edges[i] + edges[i + 1]) * 0.5 for i in range(n_bins)]
    candidates = [s for s in range(n_bins - 1) if lo <= edges[s + 1] <= hi]

    def _counts_of(tile):
        raw = tile["counts"]
        out = [0.0] * n_bins
        m = len(raw)
        if m > n_bins:
            m = n_bins
        for i in range(m):
            out[i] = float(raw[i])
        return out

    def _state(counts):
        total = 0.0
        n_pos = 0
        for v in counts:
            total += v
            if v > 0.0:
                n_pos += 1
        if total <= 0.0 or n_pos < 2:
            return None
        sc = [0.0] * (n_bins + 1)
        sx = [0.0] * (n_bins + 1)
        sxx = [0.0] * (n_bins + 1)
        for i in range(n_bins):
            w = counts[i]
            x = centres[i]
            sc[i + 1] = sc[i] + w
            sx[i + 1] = sx[i] + w * x
            sxx[i + 1] = sxx[i] + w * x * x
        mean_t = sx[n_bins] / total
        var_t = sxx[n_bins] / total - mean_t * mean_t
        if not (var_t > 0.0):
            return None
        return (sc, sx, sxx, total, var_t)

    def _etas(state):
        sc, sx, sxx, total, var_t = state
        out = []
        for s in candidates:
            c0 = sc[s + 1]
            c1 = total - c0
            if c0 <= 0.0 or c1 <= 0.0:
                continue
            m0 = sx[s + 1] / c0
            m1 = (sx[n_bins] - sx[s + 1]) / c1
            diff = m0 - m1
            out.append((s, (c0 / total) * (c1 / total) * diff * diff / var_t))
        return out

    counts_per_tile = []
    tile_bmax = []
    for tile in tiles:
        counts = _counts_of(tile)
        counts_per_tile.append(counts)
        state = _state(counts)
        if state is None:
            tile_bmax.append(None)
            continue
        etas = _etas(state)
        if not etas:
            tile_bmax.append(None)
            continue
        best = etas[0][1]
        for _, eta in etas[1:]:
            if eta > best:
                best = eta
        tile_bmax.append(float(best))

    selected = []
    for idx in range(len(tile_bmax)):
        b = tile_bmax[idx]
        if b is not None and b > cutoff:
            selected.append(idx)

    pooled = [0.0] * n_bins
    for idx in selected:
        src = counts_per_tile[idx]
        for i in range(n_bins):
            pooled[i] += src[i]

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

    pstate = _state(pooled)
    if pstate is None:
        return no_result
    etas = _etas(pstate)
    if not etas:
        return no_result

    eta_max = etas[0][1]
    for _, eta in etas[1:]:
        if eta > eta_max:
            eta_max = eta

    chosen = etas[-1]
    for s, eta in etas:
        if eta >= eta_max - 1e-12:
            chosen = (s, eta)
            break

    split_index, criterion = chosen
    return {
        "status": "OK",
        "tile_bmax": tile_bmax,
        "selected_tiles": [int(s) for s in selected],
        "split_index": int(split_index),
        "threshold": float(edges[split_index + 1]),
        "criterion": float(criterion),
    }


# ---------------------------------------------------------------------------
# Helpers for the GEE driven main flow
# ---------------------------------------------------------------------------
def _plain_number(value):
    if value is None:
        return None
    if isinstance(value, bool):
        return int(value)
    item = getattr(value, "item", None)
    if callable(item):
        value = item()
    if isinstance(value, int):
        return int(value)
    value = float(value)
    if not math.isfinite(value):
        raise ValueError("non-finite number encountered")
    return value


def _plain_count(value):
    value = _plain_number(value)
    if isinstance(value, float) and value.is_integer():
        return int(value)
    return value


def _parse_histogram(value, n_bins):
    if value is None:
        return [0] * n_bins
    if not isinstance(value, (list, tuple)):
        raise ValueError("malformed histogram result")
    if len(value) == 0:
        return [0] * n_bins
    if len(value) != n_bins:
        raise ValueError("malformed histogram: unexpected number of bins")
    counts = []
    for row in value:
        if not isinstance(row, (list, tuple)) or len(row) < 2:
            raise ValueError("malformed histogram row")
        counts.append(_plain_count(row[1]))
    return counts


def _parse_count(value):
    if value is None:
        return 0
    if isinstance(value, dict):
        raise ValueError("malformed count result")
    if isinstance(value, (list, tuple)):
        if len(value) == 0:
            return 0
        raise ValueError("malformed count result")
    return int(_plain_number(value))


def _band_value(info):
    if not isinstance(info, dict):
        return None
    if "VV" in info:
        return info["VV"]
    if len(info) == 1:
        for key in info:
            return info[key]
    return None


def _get_info(obj, attempts=8):
    delay = 2.0
    last = None
    for attempt in range(attempts):
        try:
            return obj.getInfo()
        except Exception as exc:  # transient Earth Engine / HTTP errors
            last = exc
            if attempt == attempts - 1:
                break
            time.sleep(delay)
            delay = min(delay * 2.0, 30.0)
    raise last


def _receipt_ok(receipt):
    if receipt is None:
        return False
    if isinstance(receipt, dict):
        status = receipt.get("status")
        if isinstance(status, str):
            s = status.strip().upper()
            if s in ("FAILED", "FAILURE", "ERROR", "CANCELLED", "CANCELED", "INCOMPLETE"):
                return False
    return True


def _masked_constant():
    return ee.Image.constant(0).toByte().updateMask(ee.Image.constant(0).toByte())


def _run():
    with open("task.json", "r", encoding="utf-8") as handle:
        task = json.load(handle)

    inputs = runner_io_main.get_inputs()
    if isinstance(inputs, dict):
        county_mask = inputs["county_mask"]
        jrc_waterclass = inputs["jrc_waterclass"]
        jrc_valid_obs = inputs["jrc_valid_obs"]
    else:
        county_mask = inputs[0]
        jrc_waterclass = inputs[1]
        jrc_valid_obs = inputs[2]

    crs = str(task["crs"])
    transform = [float(v) for v in task["window_transform"]]
    width = int(task["width"])
    height = int(task["height"])
    tile_size = int(task.get("tile_size", 512))

    hist_cfg = task["histogram"]
    h_min = hist_cfg["min"]
    h_max = hist_cfg["max"]
    n_bins = int(hist_cfg["bins"])

    max_pixels = int(task["max_pixels"])
    tile_scale = int(task["tile_scale"])
    threshold_range = [task["threshold_range"][0], task["threshold_range"][1]]
    bmax_cutoff = float(task["bmax_cutoff"])

    bin_edges = [h_min + i * ((h_max - h_min) / float(n_bins)) for i in range(n_bins + 1)]

    n_cols = width // tile_size
    n_rows = height // tile_size
    tile_pixels = tile_size * tile_size

    a, b, c, d, e, f = transform
    projection = ee.Projection(crs)

    def tile_rect(row, col):
        x0 = a * col + b * row + c
        y0 = d * col + e * row + f
        x1 = a * (col + tile_size) + b * (row + tile_size) + c
        y1 = d * (col + tile_size) + e * (row + tile_size) + f
        coords = [[min(x0, x1), min(y0, y1)], [max(x0, x1), max(y0, y1)]]
        return ee.Geometry.Rectangle(coords, proj=projection, geodesic=False)

    reduce_kwargs = dict(
        crs=crs,
        crsTransform=transform,
        maxPixels=max_pixels,
        tileScale=tile_scale,
        bestEffort=False,
    )

    hist_reducer = ee.Reducer.fixedHistogram(h_min, h_max, n_bins, False).unweighted()
    count_reducer = ee.Reducer.count()

    tile_order = []
    for i in range(n_rows):
        for j in range(n_cols):
            tile_order.append((i, j))

    n_tiles = n_rows * n_cols
    batch_size = 4

    def date_tiles(image_id):
        image = ee.Image(image_id).select("VV").updateMask(county_mask)
        rects = {}
        for (i, j) in tile_order:
            rects[i * n_cols + j] = tile_rect(i, j)

        counts_by_tile = {}
        valid_by_tile = {}

        start = 0
        while start < n_tiles:
            chunk = list(range(start, min(start + batch_size, n_tiles)))
            hist_dict = {}
            count_dict = {}
            for tid in chunk:
                hist_dict[str(tid)] = image.reduceRegion(
                    hist_reducer, rects[tid], **reduce_kwargs)
            for tid in chunk:
                count_dict[str(tid)] = image.reduceRegion(
                    count_reducer, rects[tid], **reduce_kwargs)
            hist_info = _get_info(ee.Dictionary(hist_dict)) or {}
            count_info = _get_info(ee.Dictionary(count_dict)) or {}
            for tid in chunk:
                key = str(tid)
                counts_by_tile[tid] = _parse_histogram(
                    _band_value(hist_info.get(key)), n_bins)
                valid_by_tile[tid] = _parse_count(_band_value(count_info.get(key)))
            start += batch_size

        tiles = []
        for (i, j) in tile_order:
            tid = i * n_cols + j
            valid = valid_by_tile.get(tid, 0)
            if valid < 0:
                valid = 0
            if valid > tile_pixels:
                valid = tile_pixels
            tiles.append({
                "counts": counts_by_tile.get(tid, [0] * n_bins),
                "valid_pixels": int(valid),
                "tile_pixels": int(tile_pixels),
            })
        return tiles

    pre_tiles = date_tiles(task["pre_id"])
    post_tiles = date_tiles(task["post_id"])

    pre_result = bmax_otsu({
        "bin_edges": bin_edges,
        "tiles": pre_tiles,
        "bmax_cutoff": bmax_cutoff,
        "threshold_range": threshold_range,
    })
    post_result = bmax_otsu({
        "bin_edges": bin_edges,
        "tiles": post_tiles,
        "bmax_cutoff": bmax_cutoff,
        "threshold_range": threshold_range,
    })

    def make_entry(tiles, result):
        selected = [int(s) for s in result["selected_tiles"]]
        pooled = [0.0] * n_bins
        for idx in selected:
            src = tiles[idx]["counts"]
            for k in range(n_bins):
                pooled[k] += float(src[k])
        return {
            "status": result["status"],
            "tile_valid_pixels": [int(t["valid_pixels"]) for t in tiles],
            "tile_bmax": [None if v is None else float(v) for v in result["tile_bmax"]],
            "selected_tiles": selected,
            "split_index": None if result["split_index"] is None else int(result["split_index"]),
            "threshold": None if result["threshold"] is None else float(result["threshold"]),
            "criterion": None if result["criterion"] is None else float(result["criterion"]),
            "pooled_histogram_counts": [_plain_count(v) for v in pooled],
        }

    pre_entry = make_entry(pre_tiles, pre_result)
    post_entry = make_entry(post_tiles, post_result)

    pre_ok = pre_entry["status"] == "OK"
    post_ok = post_entry["status"] == "OK"

    def water_image(ok, image_id, threshold):
        if not ok or threshold is None:
            return _masked_constant()
        vv = ee.Image(image_id).select("VV")
        return vv.updateMask(county_mask).lt(float(threshold)).toByte()

    pre_water = water_image(pre_ok, task["pre_id"], pre_entry["threshold"])
    post_water = water_image(post_ok, task["post_id"], post_entry["threshold"])

    wc = jrc_waterclass
    obs = jrc_valid_obs
    known_explicit = wc.gte(1).And(wc.lte(3)).unmask(0)
    known_from_obs = wc.mask().Not().And(obs.gt(0).unmask(0))
    known = known_explicit.Or(known_from_obs)
    permanent = wc.eq(3).unmask(0)

    if pre_ok and post_ok:
        flood_domain = (post_water.mask()
                        .And(pre_water.mask())
                        .And(county_mask.mask())
                        .And(known)
                        .And(permanent.Not()))
        flood = (post_water.And(pre_water.Not())
                 .And(permanent.Not())
                 .updateMask(flood_domain)
                 .toByte())
    else:
        flood = _masked_constant()

    outputs = {}
    outputs["pre_water"] = runner_io_main.save_raster(
        pre_water.rename("pre_water"), "pre_water")
    outputs["post_water"] = runner_io_main.save_raster(
        post_water.rename("post_water"), "post_water")
    outputs["flood"] = runner_io_main.save_raster(
        flood.rename("flood"), "flood")

    all_exported = all(_receipt_ok(outputs[name])
                       for name in ("pre_water", "post_water", "flood"))
    top_status = "OK" if (pre_ok and post_ok and all_exported) else "NO_BIMODAL_TILE"

    result = {
        "status": top_status,
        "pre": pre_entry,
        "post": post_entry,
        "outputs": outputs,
    }

    with open("result.json", "w", encoding="utf-8") as handle:
        json.dump(result, handle, allow_nan=False)


if __name__ == "__main__":
    _run()
