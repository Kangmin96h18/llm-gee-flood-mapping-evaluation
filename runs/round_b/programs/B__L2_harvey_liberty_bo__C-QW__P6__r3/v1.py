"""Task L2 solution: tile-based Bmax-Otsu pre/post flood workflow (contract: bmax_otsu).

Importing this module is inert: no GEE initialisation and no main flow.
The required pure function bmax_otsu() performs no GEE calls and no file/network I/O.
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path

import ee

import runner_io_s24 as rio


# ---------------------------------------------------------------------------
# Required pure function
# ---------------------------------------------------------------------------
def bmax_otsu(payload):
    """Per-tile Bmax screening plus pooled Otsu split (pure, no GEE / no I/O).

    payload keys:
      bin_edges      : B+1 strictly increasing finite edges (B >= 1)
      tiles          : non-empty row-major list of dicts with
                       counts (B nonnegative finite numbers, fractions allowed),
                       valid_pixels (int, 0 <= vp <= tile_pixels),
                       tile_pixels (int > 0)
      bmax_cutoff    : float in (0, 1)
      threshold_range: inclusive [lo, hi], lo <= hi

    Returns dict with exactly: status, tile_bmax, selected_tiles,
    split_index, threshold, criterion (plain Python int/float/None).
    """
    edges = [float(e) for e in payload["bin_edges"]]
    n_bins = len(edges) - 1
    if n_bins < 1:
        raise ValueError("bin_edges must contain at least two edges")
    lo, hi = payload["threshold_range"]
    lo = float(lo)
    hi = float(hi)
    cutoff = float(payload["bmax_cutoff"])
    centers = [0.5 * (edges[i] + edges[i + 1]) for i in range(n_bins)]

    def defined_candidates(counts):
        """List of (s, eta) for defined candidate splits, or None if the whole
        histogram has undefined eta (total count 0 or fewer than two positive bins)."""
        c = [float(v) for v in counts]
        total = math.fsum(c)
        if not (total > 0.0):
            return None
        positive = 0
        for v in c:
            if v > 0.0:
                positive += 1
        if positive < 2:
            return None
        mean_t = math.fsum(ci * xi for ci, xi in zip(c, centers)) / total
        var_t = math.fsum(ci * (xi - mean_t) * (xi - mean_t) for ci, xi in zip(c, centers)) / total
        if not (var_t > 0.0):
            return None
        cx = [ci * xi for ci, xi in zip(c, centers)]
        total_cx = math.fsum(cx)
        out = []
        c0 = 0.0
        s0 = 0.0
        for s in range(n_bins - 1):
            c0 += c[s]
            s0 += cx[s]
            e = edges[s + 1]
            if e < lo or e > hi:
                continue
            c1 = total - c0
            s1 = total_cx - s0
            if c0 <= 0.0 or c1 <= 0.0:
                continue  # undefined candidate: one class has zero total count
            m0 = s0 / c0
            m1 = s1 / c1
            p0 = c0 / total
            p1 = c1 / total
            d = m0 - m1
            out.append((s, p0 * p1 * d * d / var_t))
        return out

    tiles = list(payload["tiles"])
    tile_bmax = []
    for tile in tiles:
        valid_pixels = int(tile["valid_pixels"])
        tile_pixels = int(tile["tile_pixels"])
        if 2 * valid_pixels < tile_pixels:
            tile_bmax.append(None)  # ineligible: fewer than half the pixels valid
            continue
        cand = defined_candidates(tile["counts"])
        if not cand:
            # eta undefined for the whole tile histogram, or no defined candidate
            tile_bmax.append(None)
            continue
        tile_bmax.append(float(max(eta for _, eta in cand)))

    selected = [idx for idx, b in enumerate(tile_bmax) if b is not None and b > cutoff]

    if not selected:
        return {"status": "NO_BIMODAL_TILE", "tile_bmax": tile_bmax, "selected_tiles": [],
                "split_index": None, "threshold": None, "criterion": None}

    pooled = [0.0] * n_bins
    for idx in selected:
        counts = tiles[idx]["counts"]
        for b in range(n_bins):
            pooled[b] += float(counts[b])

    cand = defined_candidates(pooled)
    if not cand:
        # Defensive only: cannot occur when a selected tile had a defined candidate.
        return {"status": "NO_BIMODAL_TILE", "tile_bmax": tile_bmax, "selected_tiles": [],
                "split_index": None, "threshold": None, "criterion": None}

    eta_max = max(eta for _, eta in cand)
    best_s = None
    best_eta = None
    for s, eta in cand:  # ascending s: first match is the smallest qualifying split
        if eta >= eta_max - 1e-12:
            best_s, best_eta = s, eta
            break

    return {"status": "OK",
            "tile_bmax": tile_bmax,
            "selected_tiles": [int(i) for i in selected],
            "split_index": int(best_s),
            "threshold": float(edges[best_s + 1]),
            "criterion": float(best_eta)}


# ---------------------------------------------------------------------------
# GEE helpers (main flow only)
# ---------------------------------------------------------------------------
def _tile_rect(transform, crs, row, col, tile_size):
    """Axis-aligned tile rectangle built from the frozen affine grid."""
    c0 = col * tile_size
    c1 = (col + 1) * tile_size
    r0 = row * tile_size
    r1 = (row + 1) * tile_size
    xs = [transform[2] + transform[0] * c + transform[1] * r for c in (c0, c1) for r in (r0, r1)]
    ys = [transform[5] + transform[3] * c + transform[4] * r for c in (c0, c1) for r in (r0, r1)]
    return ee.Geometry.Rectangle([min(xs), min(ys), max(xs), max(ys)],
                                 proj=ee.Projection(crs), geodesic=False)


def _single_value(raw_dict, preferred_key):
    if not isinstance(raw_dict, dict):
        return None
    if preferred_key in raw_dict:
        return raw_dict[preferred_key]
    if len(raw_dict) == 1:
        return next(iter(raw_dict.values()))
    return None


def _parse_histogram(raw, n_bins, h_min, h_max):
    """Missing/null/empty reduction result -> all-zero counts; malformed -> error."""
    counts = [0] * n_bins
    if raw is None:
        return counts
    if not isinstance(raw, (list, tuple)):
        raise ValueError("malformed histogram reduction result")
    if len(raw) == 0:
        return counts
    width = (h_max - h_min) / n_bins
    seen = set()
    for entry in raw:
        if not isinstance(entry, (list, tuple)) or len(entry) != 2:
            raise ValueError("malformed histogram entry")
        left, count = entry
        if left is None or count is None:
            raise ValueError("malformed histogram entry")
        idx = int(round((float(left) - h_min) / width))
        if idx < 0 or idx >= n_bins or idx in seen:
            raise ValueError("malformed histogram bin index")
        seen.add(idx)
        value = float(count)
        if not math.isfinite(value) or value < 0.0:
            raise ValueError("malformed histogram count")
        counts[idx] = int(round(value))
    return counts


def _get_info_retry(obj, attempts=5, base_delay=3.0):
    """getInfo with bounded retries for transient EE errors (e.g. HTTP 429)."""
    last = None
    for attempt in range(attempts):
        try:
            return obj.getInfo()
        except ee.ee_exception.EEException as exc:
            last = exc
            if attempt < attempts - 1:
                time.sleep(base_delay * (2 ** attempt))
    raise last


def main():
    cfg = json.loads(Path("task.json").read_text(encoding="utf-8"))
    inputs = rio.get_inputs()  # must precede any other Earth Engine call
    county = inputs["county_mask"]
    waterclass = inputs["jrc_waterclass"]
    valid_obs = inputs["jrc_valid_obs"]

    crs = cfg["crs"]
    transform = cfg["window_transform"]
    tile_size = int(cfg["tile_size"])
    n_rows = int(cfg["height"]) // tile_size
    n_cols = int(cfg["width"]) // tile_size
    tile_pixels = tile_size * tile_size

    hist_cfg = cfg["histogram"]
    h_min = float(hist_cfg["min"])
    h_max = float(hist_cfg["max"])
    n_bins = int(hist_cfg["bins"])
    bin_edges = [h_min + i * (h_max - h_min) / n_bins for i in range(n_bins + 1)]

    # Row-major tiles: id = n_cols * i + j; one request per date via reduceRegions.
    tile_fc = ee.FeatureCollection([
        ee.Feature(_tile_rect(transform, crs, i, j, tile_size), {"tile_id": n_cols * i + j})
        for i in range(n_rows) for j in range(n_cols)
    ])
    reduction_kwargs = {"crs": crs,
                        "crsTransform": transform,
                        "maxPixels": int(cfg["max_pixels"]),
                        "tileScale": int(cfg["tile_scale"]),
                        "bestEffort": False}

    hist_reducer = ee.Reducer.fixedHistogram(h_min, h_max, n_bins, False).unweighted()
    count_reducer = ee.Reducer.sum().unweighted()

    # JRC distinctions: known = waterClass in {1,2,3} OR (masked waterClass AND valid_obs > 0)
    known = (waterclass.eq(1).Or(waterclass.eq(2)).Or(waterclass.eq(3)).unmask(0)
             .Or(waterclass.mask().Not().And(valid_obs.gt(0)).unmask(0)))
    permanent = waterclass.eq(3).unmask(0)  # explicit class 3 only

    dates = {}
    waters = {}
    for date in ("pre", "post"):
        vv = ee.Image(cfg[date + "_id"]).select("VV")  # already dB; observation mask preserved
        vv_county = vv.updateMask(county)
        ones = vv_county.multiply(0).add(1).rename("valid")

        hist_fc = _get_info_retry(vv_county.reduceRegions(collection=tile_fc,
                                                          reducer=hist_reducer,
                                                          **reduction_kwargs))
        cnt_fc = _get_info_retry(ones.reduceRegions(collection=tile_fc,
                                                    reducer=count_reducer,
                                                    **reduction_kwargs))

        hist_props = [None] * (n_rows * n_cols)
        for feature in hist_fc.get("features", []):
            props = feature.get("properties", {}) or {}
            hist_props[int(props.get("tile_id"))] = props
        cnt_props = [None] * (n_rows * n_cols)
        for feature in cnt_fc.get("features", []):
            props = feature.get("properties", {}) or {}
            cnt_props[int(props.get("tile_id"))] = props

        tiles = []
        tile_counts = []
        valid_list = []
        for k in range(n_rows * n_cols):
            hp = hist_props[k] if hist_props[k] is not None else {}
            cp = cnt_props[k] if cnt_props[k] is not None else {}
            counts = _parse_histogram(_single_value(hp, "VV"), n_bins, h_min, h_max)
            raw_n = _single_value(cp, "valid")
            valid_pixels = int(round(float(raw_n))) if raw_n is not None else 0
            tiles.append({"counts": [float(c) for c in counts],
                          "valid_pixels": valid_pixels,
                          "tile_pixels": tile_pixels})
            tile_counts.append(counts)
            valid_list.append(valid_pixels)

        payload = {"bin_edges": bin_edges,
                   "tiles": tiles,
                   "bmax_cutoff": float(cfg["bmax_cutoff"]),
                   "threshold_range": [float(v) for v in cfg["threshold_range"]]}
        ret = bmax_otsu(payload)

        pooled = [0] * n_bins
        for idx in ret["selected_tiles"]:
            for b in range(n_bins):
                pooled[b] += tile_counts[idx][b]

        dates[date] = {
            "status": ret["status"],
            "tile_valid_pixels": [int(v) for v in valid_list],
            "tile_bmax": [None if v is None else float(v) for v in ret["tile_bmax"]],
            "selected_tiles": [int(i) for i in ret["selected_tiles"]],
            "split_index": None if ret["split_index"] is None else int(ret["split_index"]),
            "threshold": None if ret["threshold"] is None else float(ret["threshold"]),
            "criterion": None if ret["criterion"] is None else float(ret["criterion"]),
            "pooled_histogram_counts": [int(c) for c in pooled],
        }

        if ret["status"] == "OK":
            waters[date] = vv_county.lt(ret["threshold"])  # strict less-than
        else:
            waters[date] = vv_county.multiply(0).updateMask(ee.Image(0))  # entirely masked

    if dates["pre"]["status"] == "OK" and dates["post"]["status"] == "OK":
        flood = (waters["post"]
                 .And(waters["pre"].Not())
                 .And(permanent.Not())
                 .updateMask(known))
    else:
        flood = ee.Image(0).updateMask(ee.Image(0))  # entirely masked

    outputs = {
        "pre_water": rio.save_raster(waters["pre"], "pre_water"),
        "post_water": rio.save_raster(waters["post"], "post_water"),
        "flood": rio.save_raster(flood, "flood"),
    }

    exports_complete = all(isinstance(outputs[n], dict) and outputs[n].get("status") == "completed"
                           for n in ("pre_water", "post_water", "flood"))
    top_ok = (dates["pre"]["status"] == "OK" and dates["post"]["status"] == "OK"
              and exports_complete)
    result = {"status": "OK" if top_ok else "NO_BIMODAL_TILE",
              "pre": dates["pre"],
              "post": dates["post"],
              "outputs": outputs}
    Path("result.json").write_text(json.dumps(result, allow_nan=False), encoding="utf-8")
    print("SOLUTION_DONE", result["status"],
          "pre:", dates["pre"]["status"], dates["pre"]["threshold"],
          "post:", dates["post"]["status"], dates["post"]["threshold"])


if __name__ == "__main__":
    main()