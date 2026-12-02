import json
import math
from pathlib import Path

import numpy as np


def bmax_otsu(payload):
    """Calculate tile Bmax values and the pooled Otsu split without any I/O."""
    edges = np.asarray(payload["bin_edges"], dtype=np.float64)
    if (
        edges.ndim != 1
        or len(edges) < 2
        or not np.all(np.isfinite(edges))
        or not np.all(edges[1:] > edges[:-1])
    ):
        raise ValueError("Invalid bin edges")

    bins = len(edges) - 1
    centres = edges[:-1] / 2.0 + edges[1:] / 2.0
    lo, hi = map(float, payload["threshold_range"])
    cutoff = float(payload["bmax_cutoff"])
    if not (math.isfinite(lo) and math.isfinite(hi) and lo <= hi):
        raise ValueError("Invalid threshold range")
    if not 0.0 < cutoff < 1.0:
        raise ValueError("Invalid Bmax cutoff")

    candidates = [
        s for s in range(bins - 1) if lo <= float(edges[s + 1]) <= hi
    ]
    tiles = payload["tiles"]
    if not tiles:
        raise ValueError("At least one tile is required")

    histograms = []
    for tile in tiles:
        counts = np.asarray(tile["counts"], dtype=np.float64)
        if (
            counts.shape != (bins,)
            or not np.all(np.isfinite(counts))
            or np.any(counts < 0)
        ):
            raise ValueError("Invalid tile counts")
        valid = tile["valid_pixels"]
        pixels = tile["tile_pixels"]
        if (
            isinstance(valid, (bool, np.bool_))
            or isinstance(pixels, (bool, np.bool_))
            or not isinstance(valid, (int, np.integer))
            or not isinstance(pixels, (int, np.integer))
            or not 0 <= valid <= pixels
            or pixels <= 0
        ):
            raise ValueError("Invalid tile pixel counts")
        histograms.append(counts)

    def criteria(counts):
        if not candidates or np.count_nonzero(counts > 0) < 2:
            return []

        # Normalising first also avoids dependence on the histogram's units.
        weights = counts / float(np.max(counts))
        probabilities = weights / float(np.sum(weights))
        mean = float(np.sum(probabilities * centres))
        variance = float(np.sum(probabilities * (centres - mean) ** 2))

        p_left = np.cumsum(probabilities)
        p_right = np.cumsum(probabilities[::-1])[::-1]
        moment_left = np.cumsum(probabilities * centres)
        moment_right = np.cumsum((probabilities * centres)[::-1])[::-1]

        values = []
        for s in candidates:
            p0 = float(p_left[s])
            p1 = float(p_right[s + 1])
            if p0 <= 0.0 or p1 <= 0.0:
                continue
            m0 = float(moment_left[s]) / p0
            m1 = float(moment_right[s + 1]) / p1
            eta = p0 * p1 * (m0 - m1) ** 2 / variance
            if not math.isfinite(eta):
                raise ValueError("Non-finite between-class variance")
            values.append((int(s), float(eta)))
        return values

    tile_bmax = []
    selected = []
    for index, (tile, counts) in enumerate(zip(tiles, histograms)):
        maximum = None
        if 2 * int(tile["valid_pixels"]) >= int(tile["tile_pixels"]):
            values = criteria(counts)
            if values:
                maximum = float(max(value for _, value in values))
        tile_bmax.append(maximum)
        if maximum is not None and maximum > cutoff:
            selected.append(int(index))

    result = {
        "status": "NO_BIMODAL_TILE",
        "tile_bmax": tile_bmax,
        "selected_tiles": selected,
        "split_index": None,
        "threshold": None,
        "criterion": None,
    }
    if not selected:
        return result

    pooled = np.zeros(bins, dtype=np.float64)
    for index in selected:
        pooled += histograms[index]

    values = criteria(pooled)
    if not values:
        raise ValueError("Selected tiles produced no defined pooled split")
    maximum = max(value for _, value in values)
    split, criterion = next(
        (s, value) for s, value in values if value >= maximum - 1e-12
    )
    result.update(
        status="OK",
        split_index=int(split),
        threshold=float(edges[split + 1]),
        criterion=float(criterion),
    )
    return result


def tile_rectangle(ee, cfg, row, col, size):
    a, b, c, d, e, f = cfg["window_transform"]
    corners = [
        (a * x + b * y + c, d * x + e * y + f)
        for y in (row, row + size)
        for x in (col, col + size)
    ]
    xs = [point[0] for point in corners]
    ys = [point[1] for point in corners]
    return ee.Geometry.Rectangle(
        [min(xs), min(ys), max(xs), max(ys)],
        proj=ee.Projection(cfg["crs"]),
        geodesic=False,
    )


def reduction_arguments(cfg, geometry):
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
        raise ValueError("Malformed non-empty fixed histogram")

    counts = []
    for index, pair in enumerate(raw):
        if not isinstance(pair, (list, tuple)) or len(pair) != 2:
            raise ValueError("Malformed histogram row")
        left, count = pair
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
            raise ValueError("Invalid fixed histogram entry")
        counts.append(int(count))
    return counts


def analyse_date(ee, image, cfg, edges):
    size = int(cfg["tile_size"])
    if cfg["width"] % size or cfg["height"] % size:
        raise ValueError("Window is not divisible into complete tiles")

    histogram_cfg = cfg["histogram"]
    reducer = (
        ee.Reducer.fixedHistogram(
            histogram_cfg["min"],
            histogram_cfg["max"],
            histogram_cfg["bins"],
            False,
        )
        .unweighted()
        .combine(reducer2=ee.Reducer.count().unweighted(), sharedInputs=True)
    )

    locations = [
        (row, col)
        for row in range(0, cfg["height"], size)
        for col in range(0, cfg["width"], size)
    ]
    tiles = []
    # Small batches keep the number of concurrently evaluated aggregations bounded.
    for start in range(0, len(locations), 4):
        reductions = []
        for row, col in locations[start:start + 4]:
            reductions.append(
                image.reduceRegion(
                    reducer=reducer,
                    **reduction_arguments(
                        cfg, tile_rectangle(ee, cfg, row, col, size)
                    ),
                )
            )
        records = ee.List(reductions).getInfo()
        if not isinstance(records, list) or len(records) != len(reductions):
            raise ValueError("Malformed tile reduction response")

        for record in records:
            if record is None:
                record = {}
            if not isinstance(record, dict):
                raise ValueError("Malformed tile reduction dictionary")

            raw_valid = record.get("VV_count")
            valid_number = 0.0 if raw_valid is None else float(raw_valid)
            if (
                not math.isfinite(valid_number)
                or not valid_number.is_integer()
                or not 0 <= valid_number <= size * size
            ):
                raise ValueError("Invalid VV valid-pixel count")

            tiles.append(
                {
                    "counts": parse_histogram(record.get("VV_histogram"), edges),
                    "valid_pixels": int(valid_number),
                    "tile_pixels": int(size * size),
                }
            )

    calculated = bmax_otsu(
        {
            "bin_edges": edges,
            "tiles": tiles,
            "bmax_cutoff": cfg["bmax_cutoff"],
            "threshold_range": cfg["threshold_range"],
        }
    )

    pooled = [0] * (len(edges) - 1)
    for index in calculated["selected_tiles"]:
        pooled = [
            total + count
            for total, count in zip(pooled, tiles[index]["counts"])
        ]

    date_result = {
        "status": calculated["status"],
        "tile_valid_pixels": [tile["valid_pixels"] for tile in tiles],
        "tile_bmax": calculated["tile_bmax"],
        "selected_tiles": calculated["selected_tiles"],
        "split_index": calculated["split_index"],
        "threshold": calculated["threshold"],
        "criterion": calculated["criterion"],
        "pooled_histogram_counts": pooled,
    }

    if calculated["status"] == "OK":
        water = image.lt(calculated["threshold"])
    else:
        water = image.lt(0).updateMask(ee.Image.constant(0))
    return date_result, water.rename("water")


def main():
    import ee
    import runner_io_s24 as rio

    cfg = json.loads(Path("task.json").read_text(encoding="utf-8"))
    inputs = rio.get_inputs()  # Must precede all Earth Engine calls here.

    histogram_cfg = cfg["histogram"]
    hmin = histogram_cfg["min"]
    hmax = histogram_cfg["max"]
    bins = int(histogram_cfg["bins"])
    edges = [float(hmin + i * (hmax - hmin) / bins) for i in range(bins + 1)]

    county = inputs["county_mask"]
    dates = {}
    water = {}
    for date in ("pre", "post"):
        vv = ee.Image(cfg[date + "_id"]).select("VV").updateMask(county)
        dates[date], water[date] = analyse_date(ee, vv, cfg, edges)

    wc = inputs["jrc_waterclass"]
    obs = inputs["jrc_valid_obs"]

    explicit_known = wc.eq(1).Or(wc.eq(2)).Or(wc.eq(3)).unmask(0, False)
    wc_missing = wc.mask().unmask(0, False).eq(0)
    observed = obs.gt(0).unmask(0, False)
    known = explicit_known.Or(wc_missing.And(observed))
    permanent = wc.eq(3).unmask(0, False)

    both_ok = all(dates[date]["status"] == "OK" for date in ("pre", "post"))
    flood = (
        water["post"]
        .And(water["pre"].Not())
        .And(permanent.Not())
        .updateMask(county)
        .updateMask(known)
        .rename("flood")
    )
    if not both_ok:
        flood = flood.updateMask(ee.Image.constant(0))

    outputs = {}
    outputs["pre_water"] = rio.save_raster(water["pre"], "pre_water")
    outputs["post_water"] = rio.save_raster(water["post"], "post_water")
    outputs["flood"] = rio.save_raster(flood, "flood")

    if any(receipt.get("status") != "completed" for receipt in outputs.values()):
        raise RuntimeError("An export did not complete")

    result = {
        "status": "OK" if both_ok else "NO_BIMODAL_TILE",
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
