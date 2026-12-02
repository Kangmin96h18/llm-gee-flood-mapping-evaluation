"""Tile-based Bmax-Otsu pre/post flood workflow (task L2_harvey_w0_bo).

Module import is side-effect free: no Earth Engine initialisation, no file or
network I/O.  The pure contract function ``bmax_otsu`` lives at module top
level and is used by the ``__main__`` flow with real GEE reduction results.
"""

import json
import math
from pathlib import Path

import numpy as np

ETA_TOL = 1e-12
DATE_KEYS = ("pre", "post")
OUTPUT_NAMES = ("pre_water", "post_water", "flood")
TILE_CHUNK = 8
VV_BAND = "VV"


# ---------------------------------------------------------------------------
# pure function (no GEE, no I/O)
# ---------------------------------------------------------------------------

def _etas_for_histogram(counts, centres, candidates):
    """Return {split_index: eta} for the defined candidate splits."""
    total = float(np.sum(counts))
    if not math.isfinite(total) or total <= 0.0:
        return {}
    if int(np.count_nonzero(counts > 0.0)) < 2:
        return {}
    weighted = counts * centres
    total_weighted = float(np.sum(weighted))
    mean = total_weighted / total
    variance = float(np.sum(counts * (centres - mean) ** 2)) / total
    if not math.isfinite(variance) or variance <= 0.0:
        return {}
    cum_counts = np.concatenate((np.zeros(1, dtype=float), np.cumsum(counts)))
    cum_weighted = np.concatenate((np.zeros(1, dtype=float), np.cumsum(weighted)))
    last_weighted = float(cum_weighted[-1])
    etas = {}
    for split in candidates:
        count0 = float(cum_counts[split + 1])
        count1 = total - count0
        if not (count0 > 0.0) or not (count1 > 0.0):
            continue
        mean0 = float(cum_weighted[split + 1]) / count0
        mean1 = (last_weighted - float(cum_weighted[split + 1])) / count1
        share0 = count0 / total
        share1 = count1 / total
        eta = share0 * share1 * (mean0 - mean1) ** 2 / variance
        if math.isfinite(eta):
            etas[int(split)] = float(eta)
    return etas


def bmax_otsu(payload):
    """Bmax tile screening plus pooled Otsu split (pure).

    payload keys: bin_edges, tiles (row-major; each with counts, valid_pixels,
    tile_pixels), bmax_cutoff, threshold_range.
    Returns dict with exactly: status, tile_bmax, selected_tiles, split_index,
    threshold, criterion.
    """
    if not isinstance(payload, dict):
        raise TypeError("payload must be a dict")

    edges = [float(value) for value in payload["bin_edges"]]
    n_edges = len(edges)
    if n_edges < 2:
        raise ValueError("bin_edges needs at least two entries")
    n_bins = n_edges - 1
    for value in edges:
        if not math.isfinite(value):
            raise ValueError("bin_edges must be finite")
    for k in range(1, n_edges):
        if not edges[k] > edges[k - 1]:
            raise ValueError("bin_edges must be strictly increasing")

    cutoff = float(payload["bmax_cutoff"])
    if not math.isfinite(cutoff) or not (0.0 < cutoff < 1.0):
        raise ValueError("bmax_cutoff must be in (0, 1)")

    threshold_range = payload["threshold_range"]
    low = float(threshold_range[0])
    high = float(threshold_range[1])
    if not (math.isfinite(low) and math.isfinite(high)) or low > high:
        raise ValueError("threshold_range must be a finite inclusive [lo, hi]")

    tiles = payload["tiles"]
    if len(tiles) == 0:
        raise ValueError("tiles must be non-empty")

    centres = np.array(
        [0.5 * (edges[i] + edges[i + 1]) for i in range(n_bins)], dtype=float
    )
    candidates = [s for s in range(n_bins - 1) if low <= edges[s + 1] <= high]

    tile_bmax = []
    selected_tiles = []
    pooled = np.zeros(n_bins, dtype=float)

    for index, tile in enumerate(tiles):
        counts = np.asarray(tile["counts"], dtype=float)
        if counts.ndim != 1 or counts.shape[0] != n_bins:
            raise ValueError("tile %d: counts must have %d bins" % (index, n_bins))
        if not np.all(np.isfinite(counts)) or np.any(counts < 0.0):
            raise ValueError("tile %d: counts must be nonnegative and finite" % index)
        valid_pixels = int(tile["valid_pixels"])
        tile_pixels = int(tile["tile_pixels"])
        if tile_pixels <= 0 or valid_pixels < 0 or valid_pixels > tile_pixels:
            raise ValueError("tile %d: invalid pixel counts" % index)

        bmax = None
        if 2 * valid_pixels >= tile_pixels:
            etas = _etas_for_histogram(counts, centres, candidates)
            if etas:
                bmax = float(max(etas.values()))
        tile_bmax.append(bmax)

        if bmax is not None and bmax > cutoff:
            selected_tiles.append(int(index))
            pooled = pooled + counts

    result = {
        "status": "NO_BIMODAL_TILE",
        "tile_bmax": tile_bmax,
        "selected_tiles": [],
        "split_index": None,
        "threshold": None,
        "criterion": None,
    }
    if not selected_tiles:
        return result

    pooled_etas = _etas_for_histogram(pooled, centres, candidates)
    if not pooled_etas:
        return result

    best_eta = max(pooled_etas.values())
    best_split = min(s for s in sorted(pooled_etas) if pooled_etas[s] >= best_eta - ETA_TOL)

    result["status"] = "OK"
    result["selected_tiles"] = selected_tiles
    result["split_index"] = int(best_split)
    result["threshold"] = float(edges[best_split + 1])
    result["criterion"] = float(pooled_etas[best_split])
    return result


# ---------------------------------------------------------------------------
# GEE helpers (only used from the __main__ flow)
# ---------------------------------------------------------------------------

def _load_config(path="task.json"):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _tile_rectangles(ee, cfg, tile_size, n_rows, n_cols):
    a, b, c, d, e, f = [float(value) for value in cfg["window_transform"]]
    crs = cfg["crs"]
    rects = []
    for row in range(n_rows):
        for col in range(n_cols):
            col0 = col * tile_size
            row0 = row * tile_size
            x0 = c + a * col0 + b * row0
            y0 = f + d * col0 + e * row0
            x1 = c + a * (col0 + tile_size) + b * (row0 + tile_size)
            y1 = f + d * (col0 + tile_size) + e * (row0 + tile_size)
            coords = [min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1)]
            rects.append(
                ee.Geometry.Rectangle(coords, proj=ee.Projection(crs), geodesic=False)
            )
    return rects


def _reduction_kwargs(cfg, geometry):
    return {
        "geometry": geometry,
        "crs": cfg["crs"],
        "crsTransform": cfg["window_transform"],
        "maxPixels": cfg["max_pixels"],
        "tileScale": cfg["tile_scale"],
        "bestEffort": False,
    }


def _band_value(result, band):
    if result is None:
        return None
    if isinstance(result, dict):
        if band in result:
            return result[band]
        keys = sorted(result.keys())
        if not keys:
            return None
        if len(keys) == 1:
            return result[keys[0]]
        raise ValueError("unexpected reducer result keys: %s" % (keys,))
    raise ValueError("unexpected reducer result type: %s" % type(result).__name__)


def _parse_histogram(raw, low, high, n_bins):
    counts = [0.0] * n_bins
    if raw is None:
        return counts
    if not isinstance(raw, (list, tuple)):
        raise ValueError("malformed histogram payload: %r" % (type(raw).__name__,))
    if len(raw) == 0:
        return counts
    span = float(high) - float(low)
    for entry in raw:
        if not isinstance(entry, (list, tuple)) or len(entry) != 2:
            raise ValueError("malformed histogram entry: %r" % (entry,))
        left = entry[0]
        value = entry[1]
        if left is None or value is None:
            raise ValueError("malformed histogram entry: %r" % (entry,))
        left = float(left)
        value = float(value)
        if not (math.isfinite(left) and math.isfinite(value)):
            raise ValueError("non-finite histogram entry: %r" % (entry,))
        if value < 0.0:
            raise ValueError("negative histogram count: %r" % (entry,))
        index = int(round((left - float(low)) * n_bins / span))
        if 0 <= index < n_bins:
            counts[index] = value
    return counts


def _count_value(raw):
    if raw is None:
        return 0
    value = float(raw)
    if not math.isfinite(value):
        raise ValueError("non-finite valid pixel count")
    return int(round(value))


def _collect_tile_stats(ee, image, rects, cfg, low, high, n_bins):
    """Per-tile fixed histogram and unmasked-pixel count (row-major)."""
    hist_reducer = ee.Reducer.fixedHistogram(low, high, n_bins, False).unweighted()
    count_reducer = ee.Reducer.count()
    n_tiles = len(rects)
    histograms = [None] * n_tiles
    valid_pixels = [None] * n_tiles
    for start in range(0, n_tiles, TILE_CHUNK):
        group = list(range(start, min(start + TILE_CHUNK, n_tiles)))
        batch = {}
        for index in group:
            kwargs = _reduction_kwargs(cfg, rects[index])
            batch["h%d" % index] = image.reduceRegion(reducer=hist_reducer, **kwargs)
            batch["c%d" % index] = image.reduceRegion(reducer=count_reducer, **kwargs)
        payload = None
        try:
            payload = ee.Dictionary(batch).getInfo()
        except Exception:
            payload = None
        if isinstance(payload, dict):
            for index in group:
                histograms[index] = _parse_histogram(
                    _band_value(payload.get("h%d" % index), VV_BAND), low, high, n_bins
                )
                valid_pixels[index] = _count_value(
                    _band_value(payload.get("c%d" % index), VV_BAND)
                )
        else:
            for index in group:
                kwargs = _reduction_kwargs(cfg, rects[index])
                hist_raw = image.reduceRegion(reducer=hist_reducer, **kwargs).getInfo()
                count_raw = image.reduceRegion(reducer=count_reducer, **kwargs).getInfo()
                histograms[index] = _parse_histogram(
                    _band_value(hist_raw, VV_BAND), low, high, n_bins
                )
                valid_pixels[index] = _count_value(_band_value(count_raw, VV_BAND))
    return histograms, valid_pixels


def _pooled_counts(histograms, selected_tiles, n_bins):
    pooled = [0] * n_bins
    for index in selected_tiles:
        counts = histograms[index]
        for k in range(n_bins):
            pooled[k] += int(round(float(counts[k])))
    return pooled


def _fully_masked(ee):
    return ee.Image.constant(0).updateMask(ee.Image.constant(0))


def _jsonable(value):
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if value is None:
        return None
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        number = float(value)
        if not math.isfinite(number):
            raise ValueError("non-finite value in result")
        return number
    if isinstance(value, bool):
        return value
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError("non-finite value in result")
        return value
    if isinstance(value, str):
        return value
    return str(value)


def _receipt_complete(receipt):
    if not isinstance(receipt, dict):
        return bool(receipt)
    if "status" in receipt:
        return str(receipt["status"]).strip().lower() == "completed"
    return True


def main():
    import ee
    import runner_io_main as rio

    cfg = _load_config()
    inputs = rio.get_inputs()
    county = inputs["county_mask"]
    jrc_waterclass = inputs["jrc_waterclass"]
    jrc_valid_obs = inputs["jrc_valid_obs"]

    hist_cfg = cfg["histogram"]
    hist_min = hist_cfg["min"]
    hist_max = hist_cfg["max"]
    n_bins = int(hist_cfg["bins"])

    tile_size = int(cfg["tile_size"])
    width = int(cfg["width"])
    height = int(cfg["height"])
    n_cols = width // tile_size
    n_rows = height // tile_size
    tile_pixels = tile_size * tile_size

    edges = [
        float(hist_min) + i * (float(hist_max) - float(hist_min)) / n_bins
        for i in range(n_bins + 1)
    ]

    rects = _tile_rectangles(ee, cfg, tile_size, n_rows, n_cols)

    scenes = {"pre": cfg["pre_id"], "post": cfg["post_id"]}
    vv = {
        key: ee.Image(scenes[key]).select(VV_BAND).updateMask(county)
        for key in DATE_KEYS
    }

    dates = {}
    histograms = {}
    for key in DATE_KEYS:
        hists, valid_pixels = _collect_tile_stats(
            ee, vv[key], rects, cfg, hist_min, hist_max, n_bins
        )
        histograms[key] = hists
        tiles_payload = [
            {
                "counts": [float(value) for value in hists[index]],
                "valid_pixels": int(valid_pixels[index]),
                "tile_pixels": int(tile_pixels),
            }
            for index in range(n_rows * n_cols)
        ]
        payload = {
            "bin_edges": edges,
            "tiles": tiles_payload,
            "bmax_cutoff": float(cfg["bmax_cutoff"]),
            "threshold_range": [float(cfg["threshold_range"][0]), float(cfg["threshold_range"][1])],
        }
        outcome = bmax_otsu(payload)
        selected_tiles = [int(index) for index in outcome["selected_tiles"]]
        dates[key] = {
            "status": outcome["status"],
            "tile_valid_pixels": [int(value) for value in valid_pixels],
            "tile_bmax": outcome["tile_bmax"],
            "selected_tiles": selected_tiles,
            "split_index": outcome["split_index"],
            "threshold": outcome["threshold"],
            "criterion": outcome["criterion"],
            "pooled_histogram_counts": _pooled_counts(hists, selected_tiles, n_bins),
        }

    # ---- classification images -------------------------------------------
    water = {}
    for key in DATE_KEYS:
        if dates[key]["status"] == "OK":
            water[key] = vv[key].lt(dates[key]["threshold"])
        else:
            water[key] = _fully_masked(ee)

    known = (
        jrc_waterclass.eq(1)
        .Or(jrc_waterclass.eq(2))
        .Or(jrc_waterclass.eq(3))
        .unmask(0)
        .Or(jrc_waterclass.mask().Not().And(jrc_valid_obs.gt(0).unmask(0)).unmask(0))
    )
    permanent = jrc_waterclass.eq(3).unmask(0)

    both_ok = all(dates[key]["status"] == "OK" for key in DATE_KEYS)
    if both_ok:
        flood = (
            water["post"]
            .And(water["pre"].Not())
            .And(permanent.Not())
            .updateMask(known)
        )
    else:
        flood = _fully_masked(ee)

    images = {"pre_water": water["pre"], "post_water": water["post"], "flood": flood}

    outputs = {}
    for name in OUTPUT_NAMES:
        outputs[name] = rio.save_raster(images[name], name)

    exports_complete = all(_receipt_complete(outputs[name]) for name in OUTPUT_NAMES)
    status = "OK" if (both_ok and exports_complete) else "NO_BIMODAL_TILE"

    result = {
        "status": status,
        "pre": dates["pre"],
        "post": dates["post"],
        "outputs": outputs,
    }
    Path("result.json").write_text(
        json.dumps(_jsonable(result), allow_nan=False, indent=2), encoding="utf-8"
    )
    print("DONE", status, dates["pre"]["threshold"], dates["post"]["threshold"])


if __name__ == "__main__":
    main()
