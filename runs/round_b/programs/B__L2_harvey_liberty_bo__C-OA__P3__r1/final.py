import json
import math
from pathlib import Path

import numpy as np


def bmax_otsu(payload):
    """Calculate tile Bmax selection and pooled Otsu using only the payload."""
    edges = np.asarray(payload["bin_edges"], dtype=np.longdouble)
    if (
        edges.ndim != 1
        or len(edges) < 2
        or not np.all(np.isfinite(edges))
        or not np.all(edges[1:] > edges[:-1])
    ):
        raise ValueError("Invalid bin edges")

    bins = len(edges) - 1
    tiles = payload["tiles"]
    if not tiles:
        raise ValueError("Tiles must be non-empty")

    cutoff = np.longdouble(payload["bmax_cutoff"])
    lo, hi = map(np.longdouble, payload["threshold_range"])
    if not (0 < cutoff < 1 and np.isfinite(lo) and np.isfinite(hi) and lo <= hi):
        raise ValueError("Invalid selection parameters")

    candidates = [
        s for s in range(bins - 1) if lo <= edges[s + 1] <= hi
    ]

    # Affine normalization of centres does not change normalized variance.
    centres = edges[:-1] / 2 + edges[1:] / 2
    centre_scale = np.max(np.abs(centres))
    if centre_scale > 0:
        centres = centres / centre_scale
    centres = centres - centres[0]

    def criteria(counts):
        if np.count_nonzero(counts > 0) < 2 or not candidates:
            return []
        weights = counts / np.max(counts)
        weights = weights / np.sum(weights, dtype=np.longdouble)
        mean = np.sum(weights * centres, dtype=np.longdouble)
        variance = np.sum(
            weights * (centres - mean) ** 2, dtype=np.longdouble
        )

        prefix_mass = np.cumsum(weights, dtype=np.longdouble)
        suffix_mass = np.cumsum(weights[::-1], dtype=np.longdouble)[::-1]
        prefix_moment = np.cumsum(weights * centres, dtype=np.longdouble)
        suffix_moment = np.cumsum(
            (weights * centres)[::-1], dtype=np.longdouble
        )[::-1]

        values = []
        for s in candidates:
            p0 = prefix_mass[s]
            p1 = suffix_mass[s + 1]
            if p0 > 0 and p1 > 0:
                m0 = prefix_moment[s] / p0
                m1 = suffix_moment[s + 1] / p1
                eta = p0 * p1 * (m0 - m1) ** 2 / variance
                values.append((s, eta))
        return values

    histograms = []
    bmax_values = []
    selected = []

    for index, tile in enumerate(tiles):
        counts = np.asarray(tile["counts"], dtype=np.longdouble)
        if (
            counts.shape != (bins,)
            or not np.all(np.isfinite(counts))
            or np.any(counts < 0)
        ):
            raise ValueError("Invalid histogram counts")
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
            raise ValueError("Invalid pixel counts")

        histograms.append(counts)
        maximum = None
        if 2 * int(valid) >= int(pixels):
            values = criteria(counts)
            if values:
                maximum = max(value for _, value in values)

        bmax_values.append(None if maximum is None else float(maximum))
        if maximum is not None and maximum > cutoff:
            selected.append(int(index))

    result = {
        "status": "NO_BIMODAL_TILE",
        "tile_bmax": bmax_values,
        "selected_tiles": selected,
        "split_index": None,
        "threshold": None,
        "criterion": None,
    }
    if not selected:
        return result

    pooled = np.zeros(bins, dtype=np.longdouble)
    for index in selected:
        pooled += histograms[index]

    values = criteria(pooled)
    if not values:
        raise ValueError("Selected histograms have no pooled candidate")
    maximum = max(value for _, value in values)
    tolerance = np.longdouble("1e-12")
    split, criterion = next(
        (s, value) for s, value in values if value >= maximum - tolerance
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
        (a * cc + b * rr + c, d * cc + e * rr + f)
        for rr in (row, row + size)
        for cc in (col, col + size)
    ]
    xs, ys = zip(*corners)
    return ee.Geometry.Rectangle(
        [min(xs), min(ys), max(xs), max(ys)],
        proj=ee.Projection(cfg["crs"]),
        geodesic=False,
    )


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
        if (
            not isinstance(left, (int, float))
            or not math.isfinite(left)
            or not math.isclose(left, edges[index], rel_tol=0, abs_tol=1e-10)
            or not isinstance(count, (int, float))
            or not math.isfinite(count)
            or count < 0
            or count != int(count)
        ):
            raise ValueError("Malformed histogram bin")
        counts.append(int(count))
    return counts


def analyse_date(ee, image, cfg, rectangles, edges):
    hist_cfg = cfg["histogram"]
    reducer = ee.Reducer.fixedHistogram(
        hist_cfg["min"], hist_cfg["max"], hist_cfg["bins"], False
    ).unweighted().combine(
        reducer2=ee.Reducer.count().unweighted(),
        sharedInputs=True,
    )

    reductions = []
    for rectangle in rectangles:
        reductions.append(
            image.reduceRegion(
                reducer=reducer,
                geometry=rectangle,
                crs=cfg["crs"],
                crsTransform=cfg["window_transform"],
                maxPixels=cfg["max_pixels"],
                tileScale=cfg["tile_scale"],
                bestEffort=False,
            )
        )

    # Keep each server request below the concurrent aggregation limit.
    actual = []
    for start in range(0, len(reductions), 8):
        actual.extend(ee.List(reductions[start:start + 8]).getInfo())

    tiles = []
    tile_pixels = cfg["tile_size"] ** 2
    for reduction in actual:
        reduction = reduction or {}
        counts = parse_histogram(reduction.get("VV_histogram"), edges)
        valid = reduction.get("VV_count")
        if valid is None:
            valid = 0
        if (
            not isinstance(valid, (int, float))
            or not math.isfinite(valid)
            or valid != int(valid)
            or not 0 <= valid <= tile_pixels
        ):
            raise ValueError("Malformed valid-pixel count")
        tiles.append(
            {
                "counts": counts,
                "valid_pixels": int(valid),
                "tile_pixels": int(tile_pixels),
            }
        )

    calculation = bmax_otsu(
        {
            "bin_edges": edges,
            "tiles": tiles,
            "bmax_cutoff": cfg["bmax_cutoff"],
            "threshold_range": cfg["threshold_range"],
        }
    )

    pooled = [0] * (len(edges) - 1)
    for index in calculation["selected_tiles"]:
        pooled = [
            total + count
            for total, count in zip(pooled, tiles[index]["counts"])
        ]

    date_result = {
        "status": calculation["status"],
        "tile_valid_pixels": [tile["valid_pixels"] for tile in tiles],
        "tile_bmax": calculation["tile_bmax"],
        "selected_tiles": calculation["selected_tiles"],
        "split_index": calculation["split_index"],
        "threshold": calculation["threshold"],
        "criterion": calculation["criterion"],
        "pooled_histogram_counts": pooled,
    }

    if calculation["status"] == "OK":
        water = image.lt(calculation["threshold"])
    else:
        water = image.lt(0).updateMask(ee.Image.constant(0))
    return date_result, water.rename("water")


def main():
    import runner_io_s24 as rio

    cfg = json.loads(Path("task.json").read_text(encoding="utf-8"))
    inputs = rio.get_inputs()

    import ee

    county = inputs["county_mask"]
    size = cfg["tile_size"]
    if cfg["width"] % size or cfg["height"] % size:
        raise ValueError("Window must be partitionable into fixed tiles")

    rectangles = [
        tile_rectangle(ee, cfg, row, col, size)
        for row in range(0, cfg["height"], size)
        for col in range(0, cfg["width"], size)
    ]
    hist_cfg = cfg["histogram"]
    edges = [
        hist_cfg["min"]
        + index * (hist_cfg["max"] - hist_cfg["min"]) / hist_cfg["bins"]
        for index in range(hist_cfg["bins"] + 1)
    ]

    dates = {}
    water = {}
    for date in ("pre", "post"):
        image = ee.Image(cfg[date + "_id"]).select("VV").updateMask(county)
        dates[date], water[date] = analyse_date(
            ee, image, cfg, rectangles, edges
        )

    wc = inputs["jrc_waterclass"]
    obs = inputs["jrc_valid_obs"]
    explicit_known = (
        wc.eq(1).Or(wc.eq(2)).Or(wc.eq(3)).unmask(0, False)
    )
    wc_missing = wc.mask().unmask(0, False).eq(0)
    observed = obs.gt(0).unmask(0, False)
    known = explicit_known.Or(wc_missing.And(observed))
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
    for name, image in (
        ("pre_water", water["pre"]),
        ("post_water", water["post"]),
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
        json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
