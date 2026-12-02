from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any


def _validate_and_parse_payload(payload: dict[str, Any]) -> tuple[list[float], list[dict[str, Any]], float, float, float]:
    if not isinstance(payload, dict):
        raise ValueError("payload must be a dict")
    for k in ("bin_edges", "tiles", "bmax_cutoff", "threshold_range"):
        if k not in payload:
            raise ValueError(f"missing key {k}")

    raw_edges = payload["bin_edges"]
    if not isinstance(raw_edges, (list, tuple)) or len(raw_edges) < 2:
        raise ValueError("bin_edges must have at least 2 elements")
    edges: list[float] = []
    for e in raw_edges:
        if isinstance(e, bool) or not isinstance(e, (int, float)):
            raise ValueError("bin_edges elements must be finite numbers")
        fe = float(e)
        if not math.isfinite(fe):
            raise ValueError("bin_edges elements must be finite")
        edges.append(fe)
    for i in range(len(edges) - 1):
        if not (edges[i] < edges[i + 1]):
            raise ValueError("bin_edges must be strictly increasing")

    B = len(edges) - 1

    bmax_cutoff = payload["bmax_cutoff"]
    if isinstance(bmax_cutoff, bool) or not isinstance(bmax_cutoff, (int, float)):
        raise ValueError("bmax_cutoff must be a finite number")
    bmax_cutoff_f = float(bmax_cutoff)
    if not math.isfinite(bmax_cutoff_f) or not (0.0 < bmax_cutoff_f < 1.0):
        raise ValueError("bmax_cutoff must satisfy 0 < bmax_cutoff < 1")

    tr = payload["threshold_range"]
    if not isinstance(tr, (list, tuple)) or len(tr) != 2:
        raise ValueError("threshold_range must be [lo, hi]")
    if isinstance(tr[0], bool) or isinstance(tr[1], bool) or not isinstance(tr[0], (int, float)) or not isinstance(tr[1], (int, float)):
        raise ValueError("threshold_range elements must be numbers")
    lo, hi = float(tr[0]), float(tr[1])
    if not (math.isfinite(lo) and math.isfinite(hi)) or lo > hi:
        raise ValueError("threshold_range must be finite with lo <= hi")

    raw_tiles = payload["tiles"]
    if not isinstance(raw_tiles, (list, tuple)) or len(raw_tiles) == 0:
        raise ValueError("tiles must be a non-empty list")

    tiles: list[dict[str, Any]] = []
    for t in raw_tiles:
        if not isinstance(t, dict):
            raise ValueError("each tile must be a dict")
        for tk in ("counts", "valid_pixels", "tile_pixels"):
            if tk not in t:
                raise ValueError(f"tile missing {tk}")
        vp = t["valid_pixels"]
        tp = t["tile_pixels"]
        if isinstance(vp, bool) or isinstance(tp, bool) or not isinstance(vp, int) or not isinstance(tp, int):
            raise ValueError("valid_pixels and tile_pixels must be integers")
        if tp <= 0 or vp < 0 or vp > tp:
            raise ValueError("must satisfy 0 <= valid_pixels <= tile_pixels and tile_pixels > 0")
        raw_counts = t["counts"]
        if not isinstance(raw_counts, (list, tuple)) or len(raw_counts) != B:
            raise ValueError("tile counts length must equal B")
        counts: list[float] = []
        for c in raw_counts:
            if isinstance(c, bool) or not isinstance(c, (int, float)):
                raise ValueError("counts must be finite numbers")
            fc = float(c)
            if not math.isfinite(fc) or fc < 0.0:
                raise ValueError("counts must be nonnegative finite numbers")
            counts.append(fc)
        tiles.append({"counts": counts, "valid_pixels": int(vp), "tile_pixels": int(tp)})

    return edges, tiles, bmax_cutoff_f, lo, hi


def _compute_etas(counts: list[float], centres: list[float], candidate_splits: list[int]) -> list[tuple[int, float]]:
    B = len(counts)
    total = math.fsum(counts)
    pos_bins = sum(1 for c in counts if c > 0.0)
    if total <= 0.0 or pos_bins < 2 or not candidate_splits:
        return []

    mean_total = math.fsum(c * x for c, x in zip(counts, centres)) / total
    var_total = math.fsum(c * (x - mean_total) * (x - mean_total) for c, x in zip(counts, centres)) / total
    if var_total <= 0.0:
        return []

    # Prefix sums of counts and weighted centres
    pref_c = [0.0] * B
    pref_wx = [0.0] * B
    running_c = 0.0
    running_wx = 0.0
    for i in range(B):
        running_c += counts[i]
        running_wx += counts[i] * centres[i]
        pref_c[i] = running_c
        pref_wx[i] = running_wx

    total_wx = pref_wx[-1]
    defined: list[tuple[int, float]] = []
    for s in candidate_splits:
        w0 = pref_c[s]
        w1 = total - w0
        if w0 <= 0.0 or w1 <= 0.0:
            continue
        m0 = pref_wx[s] / w0
        m1 = (total_wx - pref_wx[s]) / w1
        p0 = w0 / total
        p1 = w1 / total
        diff = m0 - m1
        eta = (p0 * p1 * diff * diff) / var_total
        defined.append((int(s), float(eta)))
    return defined


def bmax_otsu(payload: dict[str, Any]) -> dict[str, Any]:
    edges, tiles, bmax_cutoff, lo, hi = _validate_and_parse_payload(payload)
    B = len(edges) - 1
    centres = [(edges[i] + edges[i + 1]) * 0.5 for i in range(B)]
    candidate_splits = [s for s in range(B - 1) if lo <= edges[s + 1] <= hi]

    tile_bmax: list[float | None] = []
    selected_tiles: list[int] = []

    for idx, tile in enumerate(tiles):
        if 2 * tile["valid_pixels"] < tile["tile_pixels"]:
            tile_bmax.append(None)
            continue
        defined = _compute_etas(tile["counts"], centres, candidate_splits)
        if not defined:
            tile_bmax.append(None)
            continue
        bmax_val = float(max(eta for _, eta in defined))
        tile_bmax.append(bmax_val)
        if bmax_val > bmax_cutoff:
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

    pooled_counts = [0.0] * B
    for idx in selected_tiles:
        t_counts = tiles[idx]["counts"]
        for b in range(B):
            pooled_counts[b] += t_counts[b]

    pooled_defined = _compute_etas(pooled_counts, centres, candidate_splits)
    if not pooled_defined:
        return {
            "status": "NO_BIMODAL_TILE",
            "tile_bmax": tile_bmax,
            "selected_tiles": [],
            "split_index": None,
            "threshold": None,
            "criterion": None,
        }

    eta_max = max(eta for _, eta in pooled_defined)
    chosen_s: int | None = None
    chosen_eta: float | None = None
    for s, eta in pooled_defined:
        if eta >= eta_max - 1e-12:
            chosen_s = int(s)
            chosen_eta = float(eta)
            break

    assert chosen_s is not None and chosen_eta is not None
    return {
        "status": "OK",
        "tile_bmax": tile_bmax,
        "selected_tiles": selected_tiles,
        "split_index": int(chosen_s),
        "threshold": float(edges[chosen_s + 1]),
        "criterion": float(chosen_eta),
    }


def _region(cfg: dict[str, Any], row: int = 0, col: int = 0, size: int | None = None):
    import ee

    size = int(cfg["width"]) if size is None else int(size)
    tr = cfg["window_transform"]
    left = tr[2] + col * tr[0]
    top = tr[5] + row * tr[4]
    right = left + size * tr[0]
    bottom = top + size * tr[4]
    return ee.Geometry.Rectangle(
        [min(left, right), min(bottom, top), max(left, right), max(bottom, top)],
        proj=ee.Projection(cfg["crs"]),
        geodesic=False,
    )


def _reduction_args(cfg: dict[str, Any], geometry) -> dict[str, Any]:
    return {
        "geometry": geometry,
        "crs": cfg["crs"],
        "crsTransform": cfg["window_transform"],
        "maxPixels": int(cfg.get("max_pixels", 100000000)),
        "tileScale": int(cfg.get("tile_scale", 4)),
        "bestEffort": False,
    }


def _parse_fixed_histogram(raw_hist: Any, h_min: float, h_max: float, n_bins: int) -> list[int]:
    if raw_hist is None:
        return [0] * n_bins
    if not isinstance(raw_hist, list):
        raise ValueError("malformed histogram reduction output: not a list")
    if len(raw_hist) == 0:
        return [0] * n_bins
    counts = [0] * n_bins
    seen: set[int] = set()
    span = h_max - h_min
    for entry in raw_hist:
        if not isinstance(entry, (list, tuple)) or len(entry) != 2:
            raise ValueError("malformed histogram bin entry")
        left, cnt = entry[0], entry[1]
        if isinstance(left, bool) or isinstance(cnt, bool) or not isinstance(left, (int, float)) or not isinstance(cnt, (int, float)):
            raise ValueError("malformed histogram bin values")
        if not (math.isfinite(float(left)) and math.isfinite(float(cnt))) or float(cnt) < 0.0:
            raise ValueError("non-finite or negative histogram bin values")
        pos = (float(left) - h_min) * n_bins / span
        idx = int(round(pos))
        if abs(pos - idx) > 1e-6 or idx < 0 or idx >= n_bins:
            raise ValueError(f"histogram bin edge {left} does not align with fixed bins")
        if idx in seen:
            raise ValueError(f"duplicate histogram bin index {idx}")
        seen.add(idx)
        icnt = int(round(float(cnt)))
        if abs(float(cnt) - icnt) > 1e-6:
            raise ValueError(f"non-integer count {cnt} in unweighted histogram")
        counts[idx] = icnt
    return counts


def _analyse_date(image, cfg: dict[str, Any]):
    import ee

    hist_cfg = cfg.get("histogram", {"min": -40, "max": 10, "bins": 256})
    h_min = float(hist_cfg.get("min", -40))
    h_max = float(hist_cfg.get("max", 10))
    n_bins = int(hist_cfg.get("bins", 256))
    tile_size = int(cfg.get("tile_size", 512))
    tile_pixels = tile_size * tile_size
    bmax_cutoff = float(cfg.get("bmax_cutoff", 0.65))
    tr_range = [float(cfg["threshold_range"][0]), float(cfg["threshold_range"][1])]

    edges = [h_min + i * ((h_max - h_min) / n_bins) for i in range(n_bins + 1)]
    valid_band = image.multiply(0).add(1).rename("valid")

    tiles_payload: list[dict[str, Any]] = []
    tile_valid_pixels: list[int] = []
    tile_counts_list: list[list[int]] = []

    height = int(cfg["height"])
    width = int(cfg["width"])

    for row in range(0, height, tile_size):
        for col in range(0, width, tile_size):
            geom = _region(cfg, row, col, tile_size)
            r_args = _reduction_args(cfg, geom)

            raw_valid = valid_band.reduceRegion(
                reducer=ee.Reducer.sum().unweighted(),
                **r_args,
            ).getInfo()
            vp = int(round(float(raw_valid.get("valid") or 0)))

            if vp == 0:
                counts = [0] * n_bins
            else:
                raw_hist_dict = image.reduceRegion(
                    reducer=ee.Reducer.fixedHistogram(h_min, h_max, n_bins, False).unweighted(),
                    **r_args,
                ).getInfo()
                raw_hist = raw_hist_dict.get("VV") if isinstance(raw_hist_dict, dict) else None
                counts = _parse_fixed_histogram(raw_hist, h_min, h_max, n_bins)

            tile_valid_pixels.append(int(vp))
            tile_counts_list.append(counts)
            tiles_payload.append({
                "counts": counts,
                "valid_pixels": int(vp),
                "tile_pixels": int(tile_pixels),
            })

    pure_out = bmax_otsu({
        "bin_edges": edges,
        "tiles": tiles_payload,
        "bmax_cutoff": bmax_cutoff,
        "threshold_range": tr_range,
    })

    selected_tiles = [int(i) for i in pure_out["selected_tiles"]]
    pooled_counts = [0] * n_bins
    for idx in selected_tiles:
        c_list = tile_counts_list[idx]
        for b in range(n_bins):
            pooled_counts[b] += int(c_list[b])

    status = str(pure_out["status"])
    threshold = pure_out["threshold"]
    if status == "OK" and threshold is not None:
        water = image.lt(float(threshold))
    else:
        water = image.multiply(0).updateMask(ee.Image(0))

    date_result = {
        "status": status,
        "tile_valid_pixels": [int(v) for v in tile_valid_pixels],
        "tile_bmax": [None if v is None else float(v) for v in pure_out["tile_bmax"]],
        "selected_tiles": selected_tiles,
        "split_index": None if pure_out["split_index"] is None else int(pure_out["split_index"]),
        "threshold": None if threshold is None else float(threshold),
        "criterion": None if pure_out["criterion"] is None else float(pure_out["criterion"]),
        "pooled_histogram_counts": [int(c) for c in pooled_counts],
    }
    return date_result, water


def main() -> None:
    import ee
    import runner_io_s24 as rio

    cfg = json.loads(Path("task.json").read_text(encoding="utf-8"))
    inputs = rio.get_inputs()
    county = inputs["county_mask"]

    images = {
        date: ee.Image(cfg[date + "_id"]).select("VV").toDouble().updateMask(county)
        for date in ("pre", "post")
    }

    dates: dict[str, dict[str, Any]] = {}
    water: dict[str, Any] = {}
    for date in ("pre", "post"):
        dates[date], water[date] = _analyse_date(images[date], cfg)

    wc, obs = inputs["jrc_waterclass"], inputs["jrc_valid_obs"]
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

    all_exports_ok = all(
        isinstance(r, dict) and r.get("status") == "completed"
        for r in outputs.values()
    )
    top_status = (
        "OK"
        if (dates["pre"]["status"] == "OK" and dates["post"]["status"] == "OK" and all_exports_ok)
        else "NO_BIMODAL_TILE"
    )

    result = {
        "status": top_status,
        "pre": dates["pre"],
        "post": dates["post"],
        "outputs": outputs,
    }
    Path("result.json").write_text(json.dumps(result, allow_nan=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
