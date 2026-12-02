import json
import math
from pathlib import Path

import ee
import runner_io_main as rio


def _parse_fixed_histogram(raw, hmin, hmax, nbins):
    """Parse EE fixedHistogram output into a dense list of nbins counts."""
    counts = [0.0] * nbins
    if raw is None:
        return counts
    if not isinstance(raw, list):
        raise ValueError("non-list fixedHistogram result")
    if len(raw) == 0:
        return counts

    span = float(hmax) - float(hmin)
    if span <= 0.0 or nbins <= 0:
        raise ValueError("invalid histogram bounds")
    step = span / float(nbins)

    seen = set()
    for entry in raw:
        if not isinstance(entry, (list, tuple)) or len(entry) != 2:
            raise ValueError("malformed fixedHistogram entry")
        left = float(entry[0])
        count = float(entry[1])
        if not math.isfinite(left) or not math.isfinite(count) or count < 0.0:
            raise ValueError("invalid fixedHistogram entry")
        idx = int(round((left - float(hmin)) / step))
        if idx < 0 or idx >= nbins:
            raise ValueError("fixedHistogram bucket outside configured range")
        if idx in seen:
            raise ValueError("duplicate fixedHistogram bucket")
        seen.add(idx)
        counts[idx] = count
    return counts


def bmax_otsu(payload):
    """
    Pure Bmax/Otsu calculation.

    Expected payload keys:
      bin_edges: B+1 increasing finite edges
      tiles: non-empty list of dicts with counts, valid_pixels, tile_pixels
      bmax_cutoff: float in (0, 1)
      threshold_range: [lo, hi]
    """
    edges = [float(x) for x in payload["bin_edges"]]
    B = len(edges) - 1
    if B < 1:
        raise ValueError("B must be at least 1")
    for i, edge in enumerate(edges):
        if not math.isfinite(edge):
            raise ValueError("non-finite bin edge")
        if i > 0 and not (edges[i] > edges[i - 1]):
            raise ValueError("bin edges are not strictly increasing")

    tiles = payload["tiles"]
    if len(tiles) == 0:
        raise ValueError("empty tile list")

    cutoff = float(payload["bmax_cutoff"])
    lo, hi = [float(x) for x in payload["threshold_range"]]

    centers = [(edges[i] + edges[i + 1]) * 0.5 for i in range(B)]
    candidate = [False] * max(0, B - 1)
    for s in range(B - 1):
        edge = edges[s + 1]
        candidate[s] = (lo <= edge <= hi)

    tile_bmax = []
    selected_tiles = []
    pooled = [0.0] * B

    for idx, tile in enumerate(tiles):
        counts = [float(c) for c in tile["counts"]]
        if len(counts) != B:
            raise ValueError("tile counts length does not match bin edges")
        for c in counts:
            if not math.isfinite(c) or c < 0.0:
                raise ValueError("invalid tile count")

        valid_pixels = int(tile["valid_pixels"])
        tile_pixels = int(tile["tile_pixels"])
        if tile_pixels <= 0 or valid_pixels < 0 or valid_pixels > tile_pixels:
            raise ValueError("invalid tile pixel counts")

        bmax = None

        if 2 * valid_pixels >= tile_pixels:
            total = sum(counts)
            positive_bins = sum(1 for c in counts if c > 0.0)

            if total > 0.0 and positive_bins >= 2:
                mean = sum(c * x for c, x in zip(counts, centers)) / total
                variance = sum(
                    c * ((x - mean) ** 2) for c, x in zip(counts, centers)
                ) / total
                total_weighted = sum(c * x for c, x in zip(counts, centers))

                c0 = 0.0
                weighted0 = 0.0
                best = None

                for s in range(B - 1):
                    c0 += counts[s]
                    weighted0 += counts[s] * centers[s]

                    if not candidate[s]:
                        continue

                    c1 = total - c0
                    if c0 <= 0.0 or c1 <= 0.0:
                        continue

                    mean0 = weighted0 / c0
                    mean1 = (total_weighted - weighted0) / c1
                    eta = (
                        (c0 / total)
                        * (c1 / total)
                        * ((mean0 - mean1) ** 2)
                        / variance
                    )

                    if math.isfinite(eta) and (best is None or eta > best):
                        best = eta

                bmax = best

        tile_bmax.append(None if bmax is None else float(bmax))

        if bmax is not None and bmax > cutoff:
            selected_tiles.append(int(idx))
            for k in range(B):
                pooled[k] += counts[k]

    if len(selected_tiles) == 0:
        return {
            "status": "NO_BIMODAL_TILE",
            "tile_bmax": tile_bmax,
            "selected_tiles": [],
            "split_index": None,
            "threshold": None,
            "criterion": None,
        }

    total = sum(pooled)
    positive_bins = sum(1 for c in pooled if c > 0.0)

    if total <= 0.0 or positive_bins < 2:
        return {
            "status": "NO_BIMODAL_TILE",
            "tile_bmax": tile_bmax,
            "selected_tiles": [],
            "split_index": None,
            "threshold": None,
            "criterion": None,
        }

    mean = sum(c * x for c, x in zip(pooled, centers)) / total
    variance = sum(c * ((x - mean) ** 2) for c, x in zip(pooled, centers)) / total
    total_weighted = sum(c * x for c, x in zip(pooled, centers))

    etas = []
    c0 = 0.0
    weighted0 = 0.0

    for s in range(B - 1):
        c0 += pooled[s]
        weighted0 += pooled[s] * centers[s]

        if not candidate[s]:
            continue

        c1 = total - c0
        if c0 <= 0.0 or c1 <= 0.0:
            continue

        mean0 = weighted0 / c0
        mean1 = (total_weighted - weighted0) / c1
        eta = (
            (c0 / total)
            * (c1 / total)
            * ((mean0 - mean1) ** 2)
            / variance
        )

        if math.isfinite(eta):
            etas.append((s, eta))

    if len(etas) == 0:
        return {
            "status": "NO_BIMODAL_TILE",
            "tile_bmax": tile_bmax,
            "selected_tiles": [],
            "split_index": None,
            "threshold": None,
            "criterion": None,
        }

    eta_max = max(e for _, e in etas)
    best_s = None
    best_eta = None

    for s, eta in etas:
        if eta >= eta_max - 1e-12:
            best_s = s
            best_eta = eta
            break

    if best_s is None:
        return {
            "status": "NO_BIMODAL_TILE",
            "tile_bmax": tile_bmax,
            "selected_tiles": [],
            "split_index": None,
            "threshold": None,
            "criterion": None,
        }

    return {
        "status": "OK",
        "tile_bmax": tile_bmax,
        "selected_tiles": [int(i) for i in selected_tiles],
        "split_index": int(best_s),
        "threshold": float(edges[best_s + 1]),
        "criterion": float(best_eta),
    }


def _tile_rectangle(cfg, row, col, size):
    tr = [float(x) for x in cfg["window_transform"]]
    a, b, c, d, e, f = tr

    x0 = a * col + b * row + c
    x1 = a * (col + size) + b * (row + size) + c
    y0 = d * col + e * row + f
    y1 = d * (col + size) + e * (row + size) + f

    xmin, xmax = (x0, x1) if x0 <= x1 else (x1, x0)
    ymin, ymax = (y0, y1) if y0 <= y1 else (y1, y0)

    return ee.Geometry.Rectangle(
        [xmin, ymin, xmax, ymax],
        proj=ee.Projection(cfg["crs"]),
        geodesic=False,
    )


def _reduce_tile_histogram_and_valid(
    image, cfg, geometry, hmin, hmax, nbins, valid_value
):
    valid_band = image.multiply(0).add(float(valid_value)).rename("valid")
    paired = image.addBands(valid_band)

    reducer = ee.Reducer.fixedHistogram(
        float(hmin), float(hmax), int(nbins), False
    ).unweighted()

    info = paired.reduceRegion(
        reducer=reducer,
        geometry=geometry,
        crs=cfg["crs"],
        crsTransform=cfg["window_transform"],
        maxPixels=int(cfg.get("max_pixels", 100000000)),
        tileScale=cfg.get("tile_scale", 4),
        bestEffort=False,
    ).getInfo()

    if info is None:
        info = {}

    raw_vv = info.get("VV") if isinstance(info, dict) else None
    raw_valid = info.get("valid") if isinstance(info, dict) else None

    counts = _parse_fixed_histogram(raw_vv, hmin, hmax, nbins)
    valid_counts = _parse_fixed_histogram(raw_valid, hmin, hmax, nbins)
    valid_pixels = int(round(sum(valid_counts)))

    return counts, valid_pixels


def main():
    cfg = json.loads(Path("task.json").read_text(encoding="utf-8"))

    inputs = rio.get_inputs()
    county = inputs["county_mask"]
    wc = inputs["jrc_waterclass"]
    obs = inputs["jrc_valid_obs"]

    images = {}
    for date in ("pre", "post"):
        img = ee.Image(cfg[date + "_id"]).select("VV").toDouble()
        images[date] = img.updateMask(county)

    wc_known = wc.eq(1).Or(wc.eq(2)).Or(wc.eq(3))
    masked_with_obs = wc.mask().Not().And(obs.gt(0))
    known = wc_known.unmask(0).Or(masked_with_obs.unmask(0))
    permanent = wc.eq(3).unmask(0)

    hist_cfg = cfg["histogram"]
    hmin = float(hist_cfg["min"])
    hmax = float(hist_cfg["max"])
    nbins = int(hist_cfg["bins"])
    bin_edges = [hmin + i * (hmax - hmin) / nbins for i in range(nbins + 1)]
    valid_value = (hmin + hmax) * 0.5

    tile_size = int(cfg.get("tile_size", 512))
    width = int(cfg["width"])
    height = int(cfg["height"])
    n_rows = height // tile_size
    n_cols = width // tile_size
    tile_pixels = tile_size * tile_size
    cutoff = float(cfg["bmax_cutoff"])
    threshold_range = [float(x) for x in cfg["threshold_range"]]

    date_results = {}
    date_water = {}

    for date in ("pre", "post"):
        img = images[date]
        tiles = []
        all_counts = []
        all_valid = []

        for i in range(n_rows):
            for j in range(n_cols):
                row = i * tile_size
                col = j * tile_size
                geom = _tile_rectangle(cfg, row, col, tile_size)

                counts, valid_pixels = _reduce_tile_histogram_and_valid(
                    img, cfg, geom, hmin, hmax, nbins, valid_value
                )

                all_counts.append(counts)
                all_valid.append(valid_pixels)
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
            "bmax_cutoff": cutoff,
            "threshold_range": threshold_range,
        }

        res = bmax_otsu(payload)

        pooled = [0.0] * nbins
        for selected_idx in res["selected_tiles"]:
            selected_counts = all_counts[int(selected_idx)]
            for k in range(nbins):
                pooled[k] += selected_counts[k]

        pooled_counts = [int(round(c)) for c in pooled]

        if res["status"] == "OK":
            water = img.lt(float(res["threshold"]))
        else:
            water = img.multiply(0).updateMask(ee.Image(0))

        date_water[date] = water

        date_results[date] = {
            "status": res["status"],
            "tile_valid_pixels": [int(v) for v in all_valid],
            "tile_bmax": [
                None if b is None else float(b) for b in res["tile_bmax"]
            ],
            "selected_tiles": [int(i) for i in res["selected_tiles"]],
            "split_index": (
                int(res["split_index"]) if res["split_index"] is not None else None
            ),
            "threshold": (
                float(res["threshold"]) if res["threshold"] is not None else None
            ),
            "criterion": (
                float(res["criterion"]) if res["criterion"] is not None else None
            ),
            "pooled_histogram_counts": pooled_counts,
        }

    if (
        date_results["pre"]["status"] == "OK"
        and date_results["post"]["status"] == "OK"
    ):
        flood = (
            date_water["post"]
            .And(date_water["pre"].Not())
            .And(permanent.Not())
            .updateMask(known)
        )
    else:
        flood = images["pre"].multiply(0).updateMask(ee.Image(0))

    outputs = {
        "pre_water": rio.save_raster(date_water["pre"], "pre_water"),
        "post_water": rio.save_raster(date_water["post"], "post_water"),
        "flood": rio.save_raster(flood, "flood"),
    }

    dates_ok = (
        date_results["pre"]["status"] == "OK"
        and date_results["post"]["status"] == "OK"
    )
    exports_ok = all(
        isinstance(receipt, dict) and receipt.get("status") == "completed"
        for receipt in outputs.values()
    )

    top_status = "OK" if dates_ok and exports_ok else "NO_BIMODAL_TILE"

    result = {
        "status": top_status,
        "pre": date_results["pre"],
        "post": date_results["post"],
        "outputs": outputs,
    }

    Path("result.json").write_text(
        json.dumps(result, ensure_ascii=False, allow_nan=False),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
