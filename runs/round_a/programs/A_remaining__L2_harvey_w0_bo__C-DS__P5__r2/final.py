"""Tile-based Bmax-Otsu pre/post flood workflow for task L2."""

import json
import math
from pathlib import Path

import ee

# ---------------------------------------------------------------------------
# Pure calculation (no GEE, no file / network I/O)
# ---------------------------------------------------------------------------


def bmax_otsu(payload):
    """Bmax tile selection + pooled Otsu split.

    payload keys: bin_edges, tiles (list of dicts with counts, valid_pixels,
    tile_pixels), bmax_cutoff, threshold_range.
    """
    edges = []
    for value in payload["bin_edges"]:
        fvalue = float(value)
        if not math.isfinite(fvalue):
            raise ValueError("bin_edges must be finite")
        edges.append(fvalue)

    n_bins = len(edges) - 1
    if n_bins < 1:
        raise ValueError("bin_edges must contain at least two edges")
    for k in range(n_bins):
        if not edges[k] < edges[k + 1]:
            raise ValueError("bin_edges must be strictly increasing")

    tiles = list(payload["tiles"])
    if not tiles:
        raise ValueError("tile list must be non-empty")

    cutoff = float(payload["bmax_cutoff"])
    if not (0.0 < cutoff < 1.0):
        raise ValueError("bmax_cutoff must lie strictly between 0 and 1")

    lo = float(payload["threshold_range"][0])
    hi = float(payload["threshold_range"][1])
    if not (lo <= hi):
        raise ValueError("threshold_range must satisfy lo <= hi")

    centers = [(edges[k] + edges[k + 1]) * 0.5 for k in range(n_bins)]
    split_ids = [s for s in range(n_bins - 1) if lo <= edges[s + 1] <= hi]

    def histogram_scores(counts):
        """Return [(s, eta(s))] for defined candidate splits, or None."""
        vals = [float(c) for c in counts]
        if len(vals) != n_bins:
            raise ValueError("tile counts length must match the bin count")
        total = 0.0
        positive = 0
        for c in vals:
            if not math.isfinite(c) or c < 0.0:
                raise ValueError("counts must be nonnegative and finite")
            total += c
            if c > 0.0:
                positive += 1
        if total <= 0.0 or positive < 2:
            return None

        cum_n = [0.0] * n_bins
        cum_x = [0.0] * n_bins
        acc_n = 0.0
        acc_x = 0.0
        for k in range(n_bins):
            acc_n += vals[k]
            acc_x += vals[k] * centers[k]
            cum_n[k] = acc_n
            cum_x[k] = acc_x

        mean = acc_x / total
        var = 0.0
        for k in range(n_bins):
            delta = centers[k] - mean
            var += vals[k] * delta * delta
        var /= total
        if not (var > 0.0):
            return None

        scores = []
        for s in split_ids:
            n0 = cum_n[s]
            n1 = total - n0
            if n0 <= 0.0 or n1 <= 0.0:
                continue
            m0 = cum_x[s] / n0
            m1 = (acc_x - cum_x[s]) / n1
            p0 = n0 / total
            p1 = n1 / total
            diff = m0 - m1
            scores.append((s, p0 * p1 * diff * diff / var))
        return scores

    tile_bmax = []
    for tile in tiles:
        valid_pixels = int(tile["valid_pixels"])
        tile_pixels = int(tile["tile_pixels"])
        bmax = None
        if tile_pixels > 0 and 2 * valid_pixels >= tile_pixels:
            scores = histogram_scores(tile["counts"])
            if scores:
                bmax = max(score for _, score in scores)
        tile_bmax.append(None if bmax is None else float(bmax))

    selected = [i for i, bmax in enumerate(tile_bmax) if bmax is not None and bmax > cutoff]

    if not selected:
        return {
            "status": "NO_BIMODAL_TILE",
            "tile_bmax": tile_bmax,
            "selected_tiles": [],
            "split_index": None,
            "threshold": None,
            "criterion": None,
        }

    pooled = [
        math.fsum(float(tiles[i]["counts"][b]) for i in selected) for b in range(n_bins)
    ]
    scores = histogram_scores(pooled)
    if not scores:
        return {
            "status": "NO_BIMODAL_TILE",
            "tile_bmax": tile_bmax,
            "selected_tiles": [],
            "split_index": None,
            "threshold": None,
            "criterion": None,
        }

    eta_max = max(score for _, score in scores)
    chosen_s = None
    chosen_e = None
    for s, score in scores:
        if score >= eta_max - 1e-12:
            chosen_s = s
            chosen_e = score
            break

    return {
        "status": "OK",
        "tile_bmax": tile_bmax,
        "selected_tiles": [int(i) for i in selected],
        "split_index": int(chosen_s),
        "threshold": float(edges[chosen_s + 1]),
        "criterion": float(chosen_e),
    }


# ---------------------------------------------------------------------------
# Earth Engine helpers
# ---------------------------------------------------------------------------


def _tile_rect(cfg, row, col):
    a, b, c, d, e, f = [float(v) for v in cfg["window_transform"]]
    tile_size = int(cfg.get("tile_size", 512))
    xs = []
    ys = []
    for grid_row in (row * tile_size, (row + 1) * tile_size):
        for grid_col in (col * tile_size, (col + 1) * tile_size):
            xs.append(c + a * grid_col + b * grid_row)
            ys.append(f + d * grid_col + e * grid_row)
    return ee.Geometry.Rectangle(
        [min(xs), min(ys), max(xs), max(ys)],
        proj=ee.Projection(cfg["crs"]),
        geodesic=False,
    )


def _reduce_kwargs(cfg, rect):
    return {
        "geometry": rect,
        "crs": cfg["crs"],
        "crsTransform": [float(v) for v in cfg["window_transform"]],
        "maxPixels": int(cfg.get("max_pixels", 100000000)),
        "tileScale": cfg.get("tile_scale", 4),
        "bestEffort": False,
    }


def _parse_histogram(raw, hmin, hmax, nbins):
    step = (hmax - hmin) / nbins
    counts = [0.0] * nbins
    if raw is None:
        return counts
    if not isinstance(raw, (list, tuple)):
        raise ValueError("malformed histogram")
    for entry in raw:
        if not isinstance(entry, (list, tuple)) or len(entry) != 2:
            raise ValueError("malformed histogram entry")
        left = float(entry[0])
        count = float(entry[1])
        if not math.isfinite(left) or not math.isfinite(count) or count < 0.0:
            raise ValueError("malformed histogram entry values")
        index = int(round((left - hmin) / step))
        if index < 0 or index >= nbins:
            raise ValueError("histogram edge outside the bin range")
        if abs((hmin + index * step) - left) > 1e-6:
            raise ValueError("histogram edge does not lie on the bin grid")
        counts[index] += count
    return counts


def _json_number(value):
    fvalue = float(value)
    if fvalue.is_integer():
        return int(fvalue)
    return fvalue


def _all_masked(image):
    return image.multiply(0).updateMask(ee.Image.constant(0))


def main():
    import runner_io_main as rio

    cfg = json.loads(Path("task.json").read_text(encoding="utf-8"))
    inputs = rio.get_inputs()
    county = inputs["county_mask"]

    hmin = float(cfg["histogram"]["min"])
    hmax = float(cfg["histogram"]["max"])
    nbins = int(cfg["histogram"]["bins"])
    step = (hmax - hmin) / nbins
    edges = [hmin + k * step for k in range(nbins + 1)]

    cutoff = float(cfg["bmax_cutoff"])
    threshold_range = [float(v) for v in cfg["threshold_range"]]

    tile_size = int(cfg.get("tile_size", 512))
    n_rows = int(cfg["height"]) // tile_size
    n_cols = int(cfg["width"]) // tile_size
    tile_pixels = tile_size * tile_size

    reducer = (
        ee.Reducer.fixedHistogram(hmin, hmax, nbins, False)
        .unweighted()
        .combine(ee.Reducer.count().unweighted(), sharedInputs=True)
    )

    dates = ("pre", "post")
    images = {}
    tiles_by_date = {}
    results = {}

    for date in dates:
        image = (
            ee.Image(cfg[date + "_id"])
            .select("VV")
            .toDouble()
            .updateMask(county)
        )
        images[date] = image

        tiles = []
        for row in range(n_rows):
            for col in range(n_cols):
                rect = _tile_rect(cfg, row, col)
                info = image.reduceRegion(
                    reducer=reducer, **_reduce_kwargs(cfg, rect)
                ).getInfo()
                if not isinstance(info, dict):
                    info = {}

                raw_hist = None
                valid_pixels = 0
                have_valid = False
                for key in sorted(info.keys()):
                    value = info[key]
                    if isinstance(value, (list, tuple)) and raw_hist is None:
                        raw_hist = value
                    elif isinstance(value, bool):
                        continue
                    elif isinstance(value, (int, float)) and not have_valid:
                        valid_pixels = int(value)
                        have_valid = True

                counts = _parse_histogram(raw_hist, hmin, hmax, nbins)
                tiles.append(
                    {
                        "counts": counts,
                        "valid_pixels": int(valid_pixels),
                        "tile_pixels": int(tile_pixels),
                    }
                )

        payload = {
            "bin_edges": edges,
            "tiles": tiles,
            "bmax_cutoff": cutoff,
            "threshold_range": threshold_range,
        }
        results[date] = bmax_otsu(payload)
        tiles_by_date[date] = tiles

    water = {}
    for date in dates:
        result = results[date]
        if result["status"] == "OK":
            water[date] = images[date].lt(float(result["threshold"]))
        else:
            water[date] = _all_masked(images[date])

    wc = inputs["jrc_waterclass"]
    obs = inputs["jrc_valid_obs"]
    in_water_class = wc.eq(1).Or(wc.eq(2)).Or(wc.eq(3)).unmask(0)
    wc_masked_with_obs = wc.mask().Not().And(obs.gt(0)).unmask(0)
    known = in_water_class.Or(wc_masked_with_obs).unmask(0)
    permanent = wc.eq(3).unmask(0)

    flood = (
        water["post"]
        .And(water["pre"].Not())
        .And(permanent.Not())
        .updateMask(known)
    )

    outputs = {}
    outputs["pre_water"] = rio.save_raster(water["pre"], "pre_water")
    outputs["post_water"] = rio.save_raster(water["post"], "post_water")
    outputs["flood"] = rio.save_raster(flood, "flood")

    def pooled_counts(date):
        selected = results[date]["selected_tiles"]
        if not selected:
            return [0] * nbins
        tiles = tiles_by_date[date]
        return [
            _json_number(
                math.fsum(float(tiles[i]["counts"][b]) for i in selected)
            )
            for b in range(nbins)
        ]

    date_entries = {}
    for date in dates:
        result = results[date]
        date_entries[date] = {
            "status": result["status"],
            "tile_valid_pixels": [
                int(tile["valid_pixels"]) for tile in tiles_by_date[date]
            ],
            "tile_bmax": [
                None if value is None else float(value)
                for value in result["tile_bmax"]
            ],
            "selected_tiles": [int(i) for i in result["selected_tiles"]],
            "split_index": (
                None if result["split_index"] is None else int(result["split_index"])
            ),
            "threshold": (
                None if result["threshold"] is None else float(result["threshold"])
            ),
            "criterion": (
                None if result["criterion"] is None else float(result["criterion"])
            ),
            "pooled_histogram_counts": pooled_counts(date),
        }

    exports_ok = all(
        isinstance(receipt, dict) and receipt.get("status") == "completed"
        for receipt in outputs.values()
    )
    dates_ok = all(date_entries[d]["status"] == "OK" for d in dates)
    status = "OK" if (dates_ok and exports_ok) else "NO_BIMODAL_TILE"

    result_json = {
        "status": status,
        "pre": date_entries["pre"],
        "post": date_entries["post"],
        "outputs": outputs,
    }
    Path("result.json").write_text(
        json.dumps(result_json, allow_nan=False), encoding="utf-8"
    )
    print("DONE", status)


if __name__ == "__main__":
    main()
