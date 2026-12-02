import json
import math
from pathlib import Path

import numpy as np
import ee
import runner_io_main as rio


def bmax_otsu(payload):
    """Compute tile Bmax selection and pooled Otsu, without external I/O."""
    edges = np.asarray(payload["bin_edges"], dtype=np.float64)
    centres = edges[:-1] / 2.0 + edges[1:] / 2.0
    lo, hi = payload["threshold_range"]
    candidates = [
        s for s in range(len(centres) - 1)
        if lo <= edges[s + 1] <= hi
    ]
    cutoff = float(payload["bmax_cutoff"])
    tiles = payload["tiles"]

    def split_scores(counts):
        counts = np.asarray(counts, dtype=np.float64)
        if np.count_nonzero(counts > 0) < 2 or not candidates:
            return []

        # Scaling before normalisation also accommodates fractional counts.
        weights = counts / np.max(counts)
        weights = weights / np.sum(weights)
        mean = float(np.sum(weights * centres))
        variance = float(np.sum(weights * (centres - mean) ** 2))

        left_mass = np.cumsum(weights)
        right_mass = np.cumsum(weights[::-1])[::-1]
        left_moment = np.cumsum(weights * centres)
        right_moment = np.cumsum((weights * centres)[::-1])[::-1]

        scores = []
        for s in candidates:
            p0 = float(left_mass[s])
            p1 = float(right_mass[s + 1])
            if p0 > 0.0 and p1 > 0.0:
                m0 = float(left_moment[s]) / p0
                m1 = float(right_moment[s + 1]) / p1
                eta = p0 * p1 * (m0 - m1) ** 2 / variance
                scores.append((int(s), float(eta)))
        return scores

    tile_bmax = []
    selected = []
    for index, tile in enumerate(tiles):
        value = None
        if 2 * tile["valid_pixels"] >= tile["tile_pixels"]:
            scores = split_scores(tile["counts"])
            if scores:
                value = float(max(score for _, score in scores))
        tile_bmax.append(value)
        if value is not None and value > cutoff:
            selected.append(int(index))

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
        sum(tiles[index]["counts"][b] for index in selected)
        for b in range(len(centres))
    ]
    scores = split_scores(pooled)
    maximum = max(score for _, score in scores)
    split, criterion = next(
        (s, score) for s, score in scores
        if score >= maximum - 1e-12
    )
    return {
        "status": "OK",
        "tile_bmax": tile_bmax,
        "selected_tiles": selected,
        "split_index": int(split),
        "threshold": float(edges[split + 1]),
        "criterion": float(criterion),
    }


def rectangle(cfg, row, col, height, width):
    a, b, c, d, e, f = cfg["window_transform"]
    corners = [
        (a * cc + b * rr + c, d * cc + e * rr + f)
        for rr in (row, row + height)
        for cc in (col, col + width)
    ]
    xs, ys = zip(*corners)
    return ee.Geometry.Rectangle(
        [min(xs), min(ys), max(xs), max(ys)],
        proj=ee.Projection(cfg["crs"]),
        geodesic=False,
    )


def reduction_args(cfg, geometry):
    return {
        "geometry": geometry,
        "crs": cfg["crs"],
        "crsTransform": cfg["window_transform"],
        "maxPixels": cfg["max_pixels"],
        "tileScale": cfg["tile_scale"],
        "bestEffort": False,
    }


def parse_histogram(raw, edges):
    bins = len(edges) - 1
    if raw is None or raw == []:
        return [0] * bins
    if not isinstance(raw, list) or len(raw) != bins:
        raise ValueError("Malformed fixedHistogram result")

    counts = []
    for index, entry in enumerate(raw):
        if not isinstance(entry, (list, tuple)) or len(entry) != 2:
            raise ValueError("Malformed fixedHistogram row")
        left, count = entry
        if isinstance(left, bool) or isinstance(count, bool):
            raise ValueError("Boolean histogram entry")
        left = float(left)
        count = float(count)
        if (
            not math.isfinite(left)
            or not math.isfinite(count)
            or abs(left - edges[index]) > 1e-10
            or count < 0
            or not count.is_integer()
        ):
            raise ValueError("Invalid fixedHistogram entry")
        counts.append(int(count))
    return counts


def parse_valid_count(value, tile_pixels):
    if value is None:
        return 0
    if isinstance(value, bool):
        raise ValueError("Boolean valid-pixel count")
    number = float(value)
    if (
        not math.isfinite(number)
        or not number.is_integer()
        or number < 0
        or number > tile_pixels
    ):
        raise ValueError("Invalid valid-pixel count")
    return int(number)


def analyse(image, cfg):
    histogram = cfg["histogram"]
    hmin = histogram["min"]
    hmax = histogram["max"]
    bins = histogram["bins"]
    if (hmin, hmax, bins) != (-40, 10, 256):
        raise ValueError("Task requires fixedHistogram(-40, 10, 256, False)")
    edges = [hmin + index * (hmax - hmin) / bins
             for index in range(bins + 1)]

    tile_size = int(cfg["tile_size"])
    if cfg["height"] % tile_size or cfg["width"] % tile_size:
        raise ValueError("Window dimensions must be divisible by tile_size")
    rows = cfg["height"] // tile_size
    cols = cfg["width"] // tile_size
    tile_pixels = tile_size * tile_size

    reducer = ee.Reducer.fixedHistogram(
        -40, 10, 256, False
    ).unweighted().combine(
        reducer2=ee.Reducer.count().unweighted(),
        sharedInputs=True,
    )

    reductions = []
    for row in range(rows):
        for col in range(cols):
            geometry = rectangle(
                cfg, row * tile_size, col * tile_size,
                tile_size, tile_size,
            )
            reductions.append(
                image.reduceRegion(
                    reducer=reducer,
                    **reduction_args(cfg, geometry)
                )
            )

    # Small batches limit the number of concurrent statistical aggregations.
    raw_tiles = []
    for start in range(0, len(reductions), 4):
        batch = ee.List(reductions[start:start + 4]).getInfo()
        if not isinstance(batch, list) or len(batch) != len(
            reductions[start:start + 4]
        ):
            raise ValueError("Missing tile reductions")
        raw_tiles.extend(batch)

    tiles = []
    for raw in raw_tiles:
        if raw is None:
            raw = {}
        if not isinstance(raw, dict):
            raise ValueError("Malformed tile reduction")
        tiles.append({
            "counts": parse_histogram(raw.get("VV_histogram"), edges),
            "valid_pixels": parse_valid_count(
                raw.get("VV_count"), tile_pixels
            ),
            "tile_pixels": tile_pixels,
        })

    result = bmax_otsu({
        "bin_edges": edges,
        "tiles": tiles,
        "bmax_cutoff": cfg["bmax_cutoff"],
        "threshold_range": cfg["threshold_range"],
    })

    pooled = [
        int(sum(tiles[index]["counts"][b]
                for index in result["selected_tiles"]))
        for b in range(bins)
    ]
    date_result = {
        "status": result["status"],
        "tile_valid_pixels": [tile["valid_pixels"] for tile in tiles],
        "tile_bmax": result["tile_bmax"],
        "selected_tiles": result["selected_tiles"],
        "split_index": result["split_index"],
        "threshold": result["threshold"],
        "criterion": result["criterion"],
        "pooled_histogram_counts": pooled,
    }

    if result["status"] == "OK":
        water = image.lt(result["threshold"])
    else:
        water = image.multiply(0).updateMask(ee.Image.constant(0))
    return date_result, water.rename("water")


def main():
    cfg = json.loads(Path("task.json").read_text(encoding="utf-8"))

    # This helper must precede every Earth Engine operation.
    inputs = rio.get_inputs()

    county = inputs["county_mask"]
    images = {
        date: ee.Image(cfg[date + "_id"]).select("VV").updateMask(county)
        for date in ("pre", "post")
    }

    dates = {}
    water = {}
    for date in ("pre", "post"):
        dates[date], water[date] = analyse(images[date], cfg)

    wc = inputs["jrc_waterclass"]
    obs = inputs["jrc_valid_obs"]

    explicit_known = (
        wc.eq(1).Or(wc.eq(2)).Or(wc.eq(3)).unmask(0, False)
    )
    wc_missing = wc.mask().unmask(0, False).Not()
    observed_without_class = wc_missing.And(
        obs.unmask(0, False).gt(0)
    )
    known = explicit_known.Or(observed_without_class)
    permanent = wc.eq(3).unmask(0, False)

    flood = (
        water["post"]
        .And(water["pre"].Not())
        .And(permanent.Not())
        .updateMask(known)
        .updateMask(county)
        .rename("flood")
    )

    outputs = {}
    export_images = {
        "pre_water": water["pre"],
        "post_water": water["post"],
        "flood": flood,
    }
    for name in ("pre_water", "post_water", "flood"):
        receipt = rio.save_raster(export_images[name].toUint8(), name)
        outputs[name] = receipt
        if not isinstance(receipt, dict) or receipt.get("status") != "completed":
            raise RuntimeError("Export did not complete: " + name)

    status = (
        "OK" if all(dates[date]["status"] == "OK" for date in ("pre", "post"))
        else "NO_BIMODAL_TILE"
    )
    result = {
        "status": status,
        "pre": dates["pre"],
        "post": dates["post"],
        "outputs": outputs,
    }
    Path("result.json").write_text(
        json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
