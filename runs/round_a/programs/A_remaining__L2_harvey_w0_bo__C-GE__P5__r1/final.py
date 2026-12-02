import json
import math
import time
from pathlib import Path
import numpy as np
import ee
import runner_io_main as rio


def _is_bool(val):
    return isinstance(val, (bool, np.bool_))


def _to_finite_float(val, name="value"):
    if _is_bool(val) or not isinstance(val, (int, float, np.integer, np.floating)):
        raise ValueError(f"Invalid numeric type for {name}")
    f = float(val)
    if not math.isfinite(f):
        raise ValueError(f"Non-finite {name}")
    return f


def _to_int(val, name="value"):
    if _is_bool(val) or not isinstance(val, (int, np.integer)):
        raise ValueError(f"Invalid integer type for {name}")
    return int(val)


def _compute_etas(counts, centres, candidate_splits):
    b_len = len(counts)
    pos_bins = sum(1 for c in counts if c > 0.0)
    total = float(sum(counts))
    if total <= 0.0 or pos_bins < 2 or not candidate_splits:
        return {}
    mean_t = sum(counts[i] * centres[i] for i in range(b_len)) / total
    var_t = sum(counts[i] * ((centres[i] - mean_t) ** 2) for i in range(b_len)) / total
    if var_t <= 0.0:
        return {}
    etas = {}
    for s in candidate_splits:
        w0 = float(sum(counts[: s + 1]))
        w1 = float(sum(counts[s + 1 :]))
        if w0 <= 0.0 or w1 <= 0.0:
            continue
        p0 = w0 / total
        p1 = w1 / total
        m0 = sum(counts[i] * centres[i] for i in range(s + 1)) / w0
        m1 = sum(counts[i] * centres[i] for i in range(s + 1, b_len)) / w1
        eta = float(p0 * p1 * ((m0 - m1) ** 2) / var_t)
        if math.isfinite(eta):
            etas[int(s)] = eta
    return etas


def bmax_otsu(payload):
    if not isinstance(payload, dict):
        raise ValueError("payload must be a dict")

    raw_edges = payload.get("bin_edges")
    if not isinstance(raw_edges, (list, tuple, np.ndarray)) or len(raw_edges) < 2:
        raise ValueError("bin_edges must have at least 2 elements")
    bin_edges = [_to_finite_float(e, "bin_edges") for e in raw_edges]
    for i in range(len(bin_edges) - 1):
        if not (bin_edges[i] < bin_edges[i + 1]):
            raise ValueError("bin_edges must be strictly increasing")
    b_len = len(bin_edges) - 1

    raw_tiles = payload.get("tiles")
    if not isinstance(raw_tiles, (list, tuple)) or len(raw_tiles) == 0:
        raise ValueError("tiles must be a non-empty sequence")

    bmax_cutoff = _to_finite_float(payload.get("bmax_cutoff"), "bmax_cutoff")
    if not (0.0 < bmax_cutoff < 1.0):
        raise ValueError("bmax_cutoff must be in (0, 1)")

    raw_range = payload.get("threshold_range")
    if not isinstance(raw_range, (list, tuple, np.ndarray)) or len(raw_range) != 2:
        raise ValueError("threshold_range must have 2 elements")
    lo = _to_finite_float(raw_range[0], "threshold_range[0]")
    hi = _to_finite_float(raw_range[1], "threshold_range[1]")
    if lo > hi:
        raise ValueError("threshold_range must satisfy lo <= hi")

    centres = [(bin_edges[i] + bin_edges[i + 1]) / 2.0 for i in range(b_len)]
    candidate_splits = [
        s for s in range(b_len - 1) if lo <= bin_edges[s + 1] <= hi
    ]

    parsed_counts = []
    tile_bmax = []
    selected_tiles = []

    for idx, tile in enumerate(raw_tiles):
        if not isinstance(tile, dict):
            raise ValueError("Each tile must be a dict")
        raw_counts = tile.get("counts")
        if not isinstance(raw_counts, (list, tuple, np.ndarray)) or len(raw_counts) != b_len:
            raise ValueError("Tile counts length must equal B")
        counts = [_to_finite_float(c, "count") for c in raw_counts]
        if any(c < 0.0 for c in counts):
            raise ValueError("Tile counts must be nonnegative")

        valid_pixels = _to_int(tile.get("valid_pixels"), "valid_pixels")
        tile_pixels = _to_int(tile.get("tile_pixels"), "tile_pixels")
        if tile_pixels <= 0 or valid_pixels < 0 or valid_pixels > tile_pixels:
            raise ValueError("Invalid valid_pixels or tile_pixels")

        parsed_counts.append(counts)

        if 2 * valid_pixels >= tile_pixels:
            etas = _compute_etas(counts, centres, candidate_splits)
            bmax = float(max(etas.values())) if etas else None
        else:
            bmax = None

        tile_bmax.append(bmax)
        if bmax is not None and bmax > bmax_cutoff:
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

    pooled_counts = [
        float(sum(parsed_counts[idx][b] for idx in selected_tiles))
        for b in range(b_len)
    ]
    pooled_etas = _compute_etas(pooled_counts, centres, candidate_splits)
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
    best_s = min(
        s for s in candidate_splits if s in pooled_etas and pooled_etas[s] >= eta_max - 1e-12
    )
    return {
        "status": "OK",
        "tile_bmax": tile_bmax,
        "selected_tiles": [int(i) for i in selected_tiles],
        "split_index": int(best_s),
        "threshold": float(bin_edges[best_s + 1]),
        "criterion": float(pooled_etas[best_s]),
    }


def _tile_region(cfg, row, col, size):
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


def _reduction_args(cfg, geometry):
    return {
        "geometry": geometry,
        "crs": cfg["crs"],
        "crsTransform": cfg["window_transform"],
        "maxPixels": int(cfg.get("max_pixels", 100000000)),
        "tileScale": int(cfg.get("tile_scale", 4)),
        "bestEffort": False,
    }


def _parse_histogram(raw, hmin=-40.0, hmax=10.0, bins=256):
    if raw is None or raw == []:
        return [0] * bins
    if not isinstance(raw, list) or len(raw) > bins:
        raise ValueError("Malformed histogram result")
    counts = [0] * bins
    step = (hmax - hmin) / bins
    seen = set()
    for item in raw:
        if not isinstance(item, (list, tuple)) or len(item) != 2:
            raise ValueError("Malformed histogram bin entry")
        left, cnt = item[0], item[1]
        left_f = _to_finite_float(left, "bin_left")
        cnt_f = _to_finite_float(cnt, "bin_count")
        if cnt_f < 0.0 or abs(cnt_f - round(cnt_f)) > 1e-6:
            raise ValueError("Malformed histogram count")
        idx = int(round((left_f - hmin) / step))
        expected_left = hmin + idx * step
        if idx < 0 or idx >= bins or abs(left_f - expected_left) > 1e-5 or idx in seen:
            raise ValueError("Malformed histogram bin edge")
        seen.add(idx)
        counts[idx] = int(round(cnt_f))
    return counts


def _get_info_with_retry(ee_obj, retries=4):
    for attempt in range(retries):
        try:
            return ee_obj.getInfo()
        except Exception:
            if attempt + 1 == retries:
                raise
            time.sleep(1.5 * (attempt + 1))


def _analyse_date(image, cfg):
    hist_cfg = cfg["histogram"]
    hmin = float(hist_cfg["min"])
    hmax = float(hist_cfg["max"])
    bins = int(hist_cfg["bins"])
    tile_size = int(cfg.get("tile_size", 512))
    tile_pixels = tile_size * tile_size
    n_rows = int(cfg["height"]) // tile_size
    n_cols = int(cfg["width"]) // tile_size

    bin_edges = [hmin + i * ((hmax - hmin) / bins) for i in range(bins + 1)]
    r_hist = ee.Reducer.fixedHistogram(-40, 10, 256, False).unweighted()
    r_cnt = ee.Reducer.count().unweighted()

    tiles = []
    for i in range(n_rows):
        for j in range(n_cols):
            geom = _tile_region(cfg, i * tile_size, j * tile_size, tile_size)
            args = _reduction_args(cfg, geom)
            raw_hist = _get_info_with_retry(
                image.reduceRegion(reducer=r_hist, **args)
            ).get("VV")
            raw_cnt = _get_info_with_retry(
                image.reduceRegion(reducer=r_cnt, **args)
            ).get("VV")
            counts = _parse_histogram(raw_hist, hmin, hmax, bins)
            valid_pixels = 0 if raw_cnt is None else int(round(float(raw_cnt)))
            tiles.append(
                {
                    "counts": counts,
                    "valid_pixels": valid_pixels,
                    "tile_pixels": tile_pixels,
                }
            )

    payload = {
        "bin_edges": bin_edges,
        "tiles": tiles,
        "bmax_cutoff": float(cfg["bmax_cutoff"]),
        "threshold_range": [
            float(cfg["threshold_range"][0]),
            float(cfg["threshold_range"][1]),
        ],
    }
    bo = bmax_otsu(payload)

    selected = bo["selected_tiles"]
    if selected:
        pooled_counts = [
            int(sum(tiles[idx]["counts"][b] for idx in selected))
            for b in range(bins)
        ]
    else:
        pooled_counts = [0] * bins

    threshold = bo["threshold"]
    if bo["status"] == "OK" and threshold is not None:
        water = image.lt(threshold)
    else:
        water = image.multiply(0).updateMask(ee.Image(0))

    date_result = {
        "status": str(bo["status"]),
        "tile_valid_pixels": [int(t["valid_pixels"]) for t in tiles],
        "tile_bmax": [None if v is None else float(v) for v in bo["tile_bmax"]],
        "selected_tiles": [int(idx) for idx in selected],
        "split_index": None if bo["split_index"] is None else int(bo["split_index"]),
        "threshold": None if threshold is None else float(threshold),
        "criterion": None if bo["criterion"] is None else float(bo["criterion"]),
        "pooled_histogram_counts": pooled_counts,
    }
    return date_result, water


def _sanitize_json(obj):
    if obj is None:
        return None
    if isinstance(obj, (bool, np.bool_)):
        return bool(obj)
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        f = float(obj)
        if not math.isfinite(f):
            raise ValueError("Non-finite float in output JSON")
        return f
    if isinstance(obj, str):
        return obj
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json(x) for x in obj]
    if isinstance(obj, dict):
        return {str(k): _sanitize_json(v) for k, v in obj.items()}
    raise TypeError(f"Unsupported JSON type: {type(obj)}")


def main():
    cfg = json.loads(Path("task.json").read_text(encoding="utf-8"))
    inputs = rio.get_inputs()
    county = inputs["county_mask"]

    images = {
        date: ee.Image(cfg[date + "_id"]).select("VV").toDouble().updateMask(county)
        for date in ("pre", "post")
    }

    dates = {}
    water = {}
    for date in ("pre", "post"):
        dates[date], water[date] = _analyse_date(images[date], cfg)

    wc = inputs["jrc_waterclass"]
    obs = inputs["jrc_valid_obs"]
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
        )
    else:
        flood = images["post"].multiply(0).updateMask(ee.Image(0))

    outputs = {
        "pre_water": rio.save_raster(water["pre"], "pre_water"),
        "post_water": rio.save_raster(water["post"], "post_water"),
        "flood": rio.save_raster(flood, "flood"),
    }

    for name, receipt in outputs.items():
        if not isinstance(receipt, dict) or receipt.get("status") != "completed":
            raise RuntimeError(f"Export failed for {name}: {receipt}")

    both_ok = dates["pre"]["status"] == "OK" and dates["post"]["status"] == "OK"
    result = {
        "status": "OK" if both_ok else "NO_BIMODAL_TILE",
        "pre": dates["pre"],
        "post": dates["post"],
        "outputs": outputs,
    }
    clean_result = _sanitize_json(result)
    Path("result.json").write_text(
        json.dumps(clean_result, allow_nan=False, indent=2), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
