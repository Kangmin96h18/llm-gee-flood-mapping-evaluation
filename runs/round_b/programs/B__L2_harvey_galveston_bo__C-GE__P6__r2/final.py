import json
import math
from pathlib import Path
import ee
import runner_io_s24 as rio


def _compute_etas(counts, centers, candidate_splits):
    B = len(counts)
    pos_bins = sum(1 for c in counts if c > 0)
    total = float(sum(counts))
    if total <= 0.0 or pos_bins < 2:
        return None

    mean_total = sum(c * x for c, x in zip(counts, centers)) / total
    var_total = sum(c * ((x - mean_total) ** 2) for c, x in zip(counts, centers)) / total
    if var_total <= 0.0:
        return None

    etas = {}
    cum_count = 0.0
    cum_wx = 0.0
    total_wx = sum(c * x for c, x in zip(counts, centers))
    candidate_set = set(candidate_splits)

    for s in range(B - 1):
        c = counts[s]
        cum_count += c
        cum_wx += c * centers[s]
        if s in candidate_set:
            c0 = cum_count
            c1 = total - c0
            if c0 > 0.0 and c1 > 0.0:
                p0 = c0 / total
                p1 = c1 / total
                m0 = cum_wx / c0
                m1 = (total_wx - cum_wx) / c1
                eta = (p0 * p1 * ((m0 - m1) ** 2)) / var_total
                etas[s] = float(eta)
    return etas


def bmax_otsu(payload: dict) -> dict:
    if not isinstance(payload, dict):
        raise ValueError("payload must be a dict")

    bin_edges = payload.get("bin_edges")
    tiles = payload.get("tiles")
    bmax_cutoff = payload.get("bmax_cutoff")
    threshold_range = payload.get("threshold_range")

    if not isinstance(bin_edges, (list, tuple)) or len(bin_edges) < 2:
        raise ValueError("bin_edges must have length >= 2")
    edges = [float(e) for e in bin_edges]
    for e in edges:
        if not math.isfinite(e):
            raise ValueError("bin_edges must be finite")
    for i in range(len(edges) - 1):
        if not (edges[i] < edges[i + 1]):
            raise ValueError("bin_edges must be strictly increasing")

    B = len(edges) - 1
    if not isinstance(tiles, (list, tuple)) or len(tiles) == 0:
        raise ValueError("tiles must be a non-empty list")

    if bmax_cutoff is None or not math.isfinite(float(bmax_cutoff)):
        raise ValueError("bmax_cutoff must be finite")
    cutoff = float(bmax_cutoff)
    if not (0.0 < cutoff < 1.0):
        raise ValueError("bmax_cutoff must be in (0, 1)")

    if not isinstance(threshold_range, (list, tuple)) or len(threshold_range) != 2:
        raise ValueError("threshold_range must be [lo, hi]")
    lo, hi = float(threshold_range[0]), float(threshold_range[1])
    if not (math.isfinite(lo) and math.isfinite(hi)) or lo > hi:
        raise ValueError("invalid threshold_range")

    centers = [(edges[i] + edges[i + 1]) / 2.0 for i in range(B)]
    candidate_splits = [s for s in range(B - 1) if lo <= edges[s + 1] <= hi]

    tile_bmax = []
    selected_tiles = []
    parsed_tile_counts = []

    for idx, tile in enumerate(tiles):
        if not isinstance(tile, dict):
            raise ValueError("each tile must be a dict")
        raw_counts = tile.get("counts")
        valid_pixels = tile.get("valid_pixels")
        tile_pixels = tile.get("tile_pixels")

        if isinstance(valid_pixels, bool) or not isinstance(valid_pixels, int):
            if hasattr(valid_pixels, "__int__") and not isinstance(valid_pixels, (float, bool)):
                valid_pixels = int(valid_pixels)
            else:
                raise ValueError("valid_pixels must be an integer")
        if isinstance(tile_pixels, bool) or not isinstance(tile_pixels, int):
            if hasattr(tile_pixels, "__int__") and not isinstance(tile_pixels, (float, bool)):
                tile_pixels = int(tile_pixels)
            else:
                raise ValueError("tile_pixels must be an integer")

        if tile_pixels <= 0 or valid_pixels < 0 or valid_pixels > tile_pixels:
            raise ValueError("invalid valid_pixels or tile_pixels")

        if not isinstance(raw_counts, (list, tuple)) or len(raw_counts) != B:
            raise ValueError("tile counts length must match B")
        counts = [float(c) for c in raw_counts]
        for c in counts:
            if not math.isfinite(c) or c < 0.0:
                raise ValueError("counts must be nonnegative finite numbers")
        parsed_tile_counts.append(counts)

        if 2 * valid_pixels < tile_pixels:
            tile_bmax.append(None)
            continue

        etas = _compute_etas(counts, centers, candidate_splits)
        if not etas:
            tile_bmax.append(None)
            continue

        bmax_val = float(max(etas.values()))
        tile_bmax.append(bmax_val)
        if bmax_val > cutoff:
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

    pooled = [0.0] * B
    for idx in selected_tiles:
        c_list = parsed_tile_counts[idx]
        for b in range(B):
            pooled[b] += c_list[b]

    pooled_etas = _compute_etas(pooled, centers, candidate_splits)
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
    chosen_s = None
    for s in sorted(pooled_etas.keys()):
        if pooled_etas[s] >= eta_max - 1e-12:
            chosen_s = int(s)
            break

    return {
        "status": "OK",
        "tile_bmax": tile_bmax,
        "selected_tiles": [int(i) for i in selected_tiles],
        "split_index": int(chosen_s),
        "threshold": float(edges[chosen_s + 1]),
        "criterion": float(pooled_etas[chosen_s]),
    }


def region(cfg, row=0, col=0, size=None):
    size = cfg["width"] if size is None else size
    tr = cfg["window_transform"]
    left, top = tr[2] + col * 10, tr[5] - row * 10
    return ee.Geometry.Rectangle(
        [left, top - size * 10, left + size * 10, top],
        proj=ee.Projection(cfg["crs"]),
        geodesic=False,
    )


def reduction_args(cfg, geometry):
    return {
        "geometry": geometry,
        "crs": cfg["crs"],
        "crsTransform": cfg["window_transform"],
        "maxPixels": int(cfg.get("max_pixels", 100000000)),
        "tileScale": int(cfg.get("tile_scale", 4)),
        "bestEffort": False,
    }


def _parse_histogram(raw, hist_min=-40.0, hist_max=10.0, bins=256):
    counts = [0] * bins
    if raw is None:
        return counts
    if not isinstance(raw, list):
        raise ValueError("Malformed histogram result: expected list")
    if len(raw) == 0:
        return counts
    span = float(hist_max - hist_min)
    for entry in raw:
        if not isinstance(entry, (list, tuple)) or len(entry) != 2:
            raise ValueError("Malformed histogram bucket entry")
        left, count = entry[0], entry[1]
        if left is None or count is None:
            raise ValueError("Malformed histogram bucket values")
        idx_f = (float(left) - float(hist_min)) * bins / span
        idx = int(round(idx_f))
        if abs(idx_f - idx) > 1e-4 or idx < 0 or idx >= bins:
            raise ValueError(f"Malformed histogram bin edge: {left}")
        counts[idx] = int(round(float(count)))
    return counts


def analyse_date(image, cfg):
    hist_cfg = cfg.get("histogram", {"min": -40, "max": 10, "bins": 256})
    h_min = float(hist_cfg.get("min", -40))
    h_max = float(hist_cfg.get("max", 10))
    h_bins = int(hist_cfg.get("bins", 256))
    tile_size = int(cfg.get("tile_size", 512))
    tile_pixels = tile_size * tile_size

    edges = [h_min + i * (h_max - h_min) / h_bins for i in range(h_bins + 1)]
    valid_img = image.multiply(0).add(1).rename("valid")

    tiles_payload = []
    tile_valid_pixels = []

    for row in range(0, cfg["height"], tile_size):
        for col in range(0, cfg["width"], tile_size):
            geom = region(cfg, row, col, tile_size)
            r_args = reduction_args(cfg, geom)

            raw_hist_dict = image.reduceRegion(
                reducer=ee.Reducer.fixedHistogram(-40, 10, 256, False).unweighted(),
                **r_args,
            ).getInfo()
            raw_hist = raw_hist_dict.get("VV") if raw_hist_dict else None
            counts = _parse_histogram(raw_hist, h_min, h_max, h_bins)

            raw_valid_dict = valid_img.reduceRegion(
                reducer=ee.Reducer.count().unweighted(),
                **r_args,
            ).getInfo()
            v_pix = int((raw_valid_dict.get("valid") if raw_valid_dict else 0) or 0)

            tile_valid_pixels.append(int(v_pix))
            tiles_payload.append(
                {
                    "counts": counts,
                    "valid_pixels": int(v_pix),
                    "tile_pixels": int(tile_pixels),
                }
            )

    bo_res = bmax_otsu(
        {
            "bin_edges": edges,
            "tiles": tiles_payload,
            "bmax_cutoff": float(cfg.get("bmax_cutoff", 0.65)),
            "threshold_range": [
                float(cfg["threshold_range"][0]),
                float(cfg["threshold_range"][1]),
            ],
        }
    )

    pooled_counts = [0] * h_bins
    for idx in bo_res["selected_tiles"]:
        t_counts = tiles_payload[idx]["counts"]
        for b in range(h_bins):
            pooled_counts[b] += int(t_counts[b])

    if bo_res["status"] == "OK" and bo_res["threshold"] is not None:
        water = image.lt(float(bo_res["threshold"]))
    else:
        water = image.multiply(0).updateMask(ee.Image(0))

    date_result = {
        "status": str(bo_res["status"]),
        "tile_valid_pixels": [int(v) for v in tile_valid_pixels],
        "tile_bmax": [
            float(x) if x is not None else None for x in bo_res["tile_bmax"]
        ],
        "selected_tiles": [int(i) for i in bo_res["selected_tiles"]],
        "split_index": (
            int(bo_res["split_index"]) if bo_res["split_index"] is not None else None
        ),
        "threshold": (
            float(bo_res["threshold"]) if bo_res["threshold"] is not None else None
        ),
        "criterion": (
            float(bo_res["criterion"]) if bo_res["criterion"] is not None else None
        ),
        "pooled_histogram_counts": [int(c) for c in pooled_counts],
    }
    return date_result, water


def main():
    cfg = json.loads(Path("task.json").read_text(encoding="utf-8"))
    inputs = rio.get_inputs()
    county = inputs["county_mask"]

    images = {
        date: ee.Image(cfg[date + "_id"]).select("VV").toDouble().updateMask(county)
        for date in ("pre", "post")
    }

    dates, water = {}, {}
    for date in ("pre", "post"):
        dates[date], water[date] = analyse_date(images[date], cfg)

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

    all_ok = (
        dates["pre"]["status"] == "OK"
        and dates["post"]["status"] == "OK"
        and all(r.get("status") == "completed" for r in outputs.values())
    )

    result = {
        "status": "OK" if all_ok else "NO_BIMODAL_TILE",
        "pre": dates["pre"],
        "post": dates["post"],
        "outputs": outputs,
    }
    Path("result.json").write_text(
        json.dumps(result, allow_nan=False), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
