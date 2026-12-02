import json
import math
from pathlib import Path

import numpy as np


def bmax_otsu(payload):
    """Calculate tile Bmax values and the Otsu split of selected pooled tiles."""
    edges = np.asarray(payload["bin_edges"], dtype=np.float64)
    tiles = payload["tiles"]
    cutoff = float(payload["bmax_cutoff"])
    lo, hi = (float(v) for v in payload["threshold_range"])

    if (
        edges.ndim != 1
        or len(edges) < 2
        or not np.all(np.isfinite(edges))
        or not np.all(edges[1:] > edges[:-1])
    ):
        raise ValueError("Invalid bin edges")
    if not tiles or not 0 < cutoff < 1 or not lo <= hi:
        raise ValueError("Invalid Bmax parameters")

    bins = len(edges) - 1
    centres = edges[:-1] / 2.0 + edges[1:] / 2.0
    candidates = [
        s for s in range(bins - 1) if lo <= float(edges[s + 1]) <= hi
    ]

    # A common affine transformation of the centres leaves eta unchanged.
    centre_scale = float(np.max(np.abs(centres)))
    scaled = centres / centre_scale if centre_scale > 0 else centres.copy()
    coordinates = scaled - scaled[0]

    def criteria(counts):
        if np.count_nonzero(counts > 0) < 2 or not candidates:
            return []
        weights = counts / float(np.max(counts))
        weights = weights / float(np.sum(weights))
        mean = float(np.sum(weights * coordinates))
        variance = float(np.sum(weights * (coordinates - mean) ** 2))

        left_weights = np.cumsum(weights)
        right_weights = np.cumsum(weights[::-1])[::-1]
        left_moments = np.cumsum(weights * coordinates)
        right_moments = np.cumsum((weights * coordinates)[::-1])[::-1]

        values = []
        for s in candidates:
            p0 = float(left_weights[s])
            p1 = float(right_weights[s + 1])
            if p0 <= 0 or p1 <= 0:
                continue
            m0 = float(left_moments[s]) / p0
            m1 = float(right_moments[s + 1]) / p1
            eta = p0 * p1 * (m0 - m1) ** 2 / variance
            if not math.isfinite(eta):
                raise ValueError("Non-finite variance criterion")
            values.append((s, float(eta)))
        return values

    all_counts = []
    tile_bmax = []
    selected = []

    for index, tile in enumerate(tiles):
        counts = np.asarray(tile["counts"], dtype=np.float64)
        if (
            counts.ndim != 1
            or len(counts) != bins
            or not np.all(np.isfinite(counts))
            or np.any(counts < 0)
        ):
            raise ValueError("Invalid tile histogram")
        valid = tile["valid_pixels"]
        pixels = tile["tile_pixels"]
        if (
            isinstance(valid, (bool, np.bool_))
            or isinstance(pixels, (bool, np.bool_))
            or not isinstance(valid, (int, np.integer))
            or not isinstance(pixels, (int, np.integer))
            or pixels <= 0
            or not 0 <= valid <= pixels
        ):
            raise ValueError("Invalid tile pixel counts")

        all_counts.append(counts)
        values = criteria(counts) if 2 * valid >= pixels else []
        maximum = max((value for _, value in values), default=None)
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

    pooled = np.sum(np.stack([all_counts[i] for i in selected]), axis=0)
    values = criteria(pooled)
    if not values:
        raise ValueError("Selected pooled histogram has no defined split")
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


def tile_rectangle(ee, cfg, row, col, rows, cols):
    a, b, c, d, e, f = cfg["window_transform"]
    points = [
        (a * cc + b * rr + c, d * cc + e * rr + f)
        for rr in (row, row + rows)
        for cc in (col, col + cols)
    ]
    return ee.Geometry.Rectangle(
        [
            min(x for x, _ in points),
            min(y for _, y in points),
            max(x for x, _ in points),
            max(y for _, y in points),
        ],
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


def decode_histogram(raw, edges):
    bins = len(edges) - 1
    if raw is None or raw == []:
        return [0] * bins
    if not isinstance(raw, list) or len(raw) != bins:
        raise ValueError("Malformed non-empty fixed histogram")

    counts = []
    for index, pair in enumerate(raw):
        if not isinstance(pair, (list, tuple)) or len(pair) != 2:
            raise ValueError("Malformed histogram bin")
        left, count = pair
        if isinstance(left, bool) or isinstance(count, bool):
            raise ValueError("Malformed histogram number")
        left, count = float(left), float(count)
        if (
            not math.isfinite(left)
            or not math.isfinite(count)
            or abs(left - edges[index]) > 1e-9
            or count < 0
            or not count.is_integer()
        ):
            raise ValueError("Invalid histogram edge or count")
        counts.append(int(count))
    return counts


def analyse_date(ee, image, cfg, edges):
    tile_size = int(cfg["tile_size"])
    width, height = int(cfg["width"]), int(cfg["height"])
    if width % tile_size or height % tile_size:
        raise ValueError("Window is not a whole number of tiles")

    hist_cfg = cfg["histogram"]
    histogram_reducer = ee.Reducer.fixedHistogram(
        hist_cfg["min"], hist_cfg["max"], hist_cfg["bins"], False
    ).unweighted()
    count_reducer = ee.Reducer.count().unweighted()

    tiles = []
    for row in range(0, height, tile_size):
        # One request per tile row bounds the size of each server computation.
        row_reductions = {}
        for col in range(0, width, tile_size):
            geometry = tile_rectangle(
                ee, cfg, row, col, tile_size, tile_size
            )
            args = reduction_args(cfg, geometry)
            row_reductions[str(col)] = ee.Dictionary(
                {
                    "histogram": image.reduceRegion(
                        reducer=histogram_reducer, **args
                    ).get("VV"),
                    "valid_pixels": image.reduceRegion(
                        reducer=count_reducer, **args
                    ).get("VV"),
                }
            )

        actual = ee.Dictionary(row_reductions).getInfo()
        for col in range(0, width, tile_size):
            entry = actual[str(col)]
            counts = decode_histogram(entry.get("histogram"), edges)
            raw_valid = entry.get("valid_pixels")
            valid_number = 0.0 if raw_valid is None else float(raw_valid)
            if (
                not math.isfinite(valid_number)
                or not valid_number.is_integer()
                or not 0 <= valid_number <= tile_size * tile_size
            ):
                raise ValueError("Invalid unweighted valid-pixel count")
            tiles.append(
                {
                    "counts": counts,
                    "valid_pixels": int(valid_number),
                    "tile_pixels": tile_size * tile_size,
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
    pooled = [
        sum(tiles[index]["counts"][b] for index in calculated["selected_tiles"])
        for b in range(len(edges) - 1)
    ]
    result = {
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
        water = image.multiply(0).updateMask(ee.Image.constant(0))
    return result, water


def main():
    import ee
    import runner_io_s24 as rio

    cfg = json.loads(Path("task.json").read_text(encoding="utf-8"))
    inputs = rio.get_inputs()  # Must precede every other Earth Engine call.

    county = inputs["county_mask"]
    histogram = cfg["histogram"]
    bins = int(histogram["bins"])
    edges = [
        float(histogram["min"])
        + i * (float(histogram["max"]) - float(histogram["min"])) / bins
        for i in range(bins + 1)
    ]

    dates = {}
    waters = {}
    for date in ("pre", "post"):
        vv = ee.Image(cfg[date + "_id"]).select("VV").updateMask(county)
        dates[date], waters[date] = analyse_date(ee, vv, cfg, edges)

    wc = inputs["jrc_waterclass"]
    obs = inputs["jrc_valid_obs"]
    explicit_known = wc.eq(1).Or(wc.eq(2)).Or(wc.eq(3)).unmask(0, False)
    wc_missing = wc.mask().unmask(0, False).eq(0)
    observed = obs.gt(0).unmask(0, False)
    known = explicit_known.Or(wc_missing.And(observed))
    permanent = wc.eq(3).unmask(0, False)

    if all(dates[date]["status"] == "OK" for date in ("pre", "post")):
        flood = (
            waters["post"]
            .And(waters["pre"].Not())
            .And(permanent.Not())
            .updateMask(known)
            .updateMask(county)
        )
    else:
        flood = ee.Image.constant(0).updateMask(ee.Image.constant(0))

    outputs = {}
    for name, image in (
        ("pre_water", waters["pre"]),
        ("post_water", waters["post"]),
        ("flood", flood),
    ):
        receipt = rio.save_raster(image, name)
        if receipt.get("status") != "completed":
            raise RuntimeError("Export did not complete: " + name)
        outputs[name] = receipt

    result = {
        "status": (
            "OK"
            if all(dates[date]["status"] == "OK" for date in ("pre", "post"))
            else "NO_BIMODAL_TILE"
        ),
        "pre": dates["pre"],
        "post": dates["post"],
        "outputs": outputs,
    }
    Path("result.json").write_text(
        json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2) + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
