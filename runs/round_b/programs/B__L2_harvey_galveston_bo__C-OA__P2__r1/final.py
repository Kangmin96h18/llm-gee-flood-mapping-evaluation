import json
import math
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np


def bmax_otsu(payload):
    """Compute tile Bmax selection and pooled Otsu without I/O or GEE."""
    edges = np.asarray(payload["bin_edges"], dtype=np.float64)
    centres = edges[:-1] / 2.0 + edges[1:] / 2.0
    lo, hi = payload["threshold_range"]
    candidates = [
        s for s in range(len(centres) - 1)
        if lo <= edges[s + 1] <= hi
    ]

    def criteria(counts):
        counts = np.asarray(counts, dtype=np.float64)
        if np.count_nonzero(counts > 0) < 2 or not candidates:
            return []

        # Rescaling counts does not change any shares or moments.
        weights = counts / np.max(counts)
        weights = weights / np.sum(weights)
        mean = np.sum(weights * centres)
        variance = np.sum(weights * (centres - mean) ** 2)

        left_mass = np.cumsum(weights)
        right_mass = np.cumsum(weights[::-1])[::-1]
        left_moment = np.cumsum(weights * centres)
        right_moment = np.cumsum((weights * centres)[::-1])[::-1]

        values = []
        for s in candidates:
            p0 = left_mass[s]
            p1 = right_mass[s + 1]
            if p0 > 0 and p1 > 0:
                m0 = left_moment[s] / p0
                m1 = right_moment[s + 1] / p1
                eta = float(p0 * p1 * (m0 - m1) ** 2 / variance)
                values.append((s, eta))
        return values

    tile_bmax = []
    selected = []
    for i, tile in enumerate(payload["tiles"]):
        best = None
        if 2 * tile["valid_pixels"] >= tile["tile_pixels"]:
            values = criteria(tile["counts"])
            if values:
                best = float(max(value for _, value in values))
        tile_bmax.append(best)
        if best is not None and best > payload["bmax_cutoff"]:
            selected.append(int(i))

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

    pooled = [
        math.fsum(float(payload["tiles"][i]["counts"][b]) for i in selected)
        for b in range(len(centres))
    ]
    values = criteria(pooled)
    maximum = max(value for _, value in values)
    split, criterion = next(
        (s, value) for s, value in values if value >= maximum - 1e-12
    )
    result.update({
        "status": "OK",
        "split_index": int(split),
        "threshold": float(edges[split + 1]),
        "criterion": float(criterion),
    })
    return result


def tile_rectangle(ee, cfg, row, col, rows, cols):
    a, b, c, d, e, f = cfg["window_transform"]
    corners = [
        (a * x + b * y + c, d * x + e * y + f)
        for x in (col, col + cols)
        for y in (row, row + rows)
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
    for i, entry in enumerate(raw):
        if not isinstance(entry, (list, tuple)) or len(entry) != 2:
            raise ValueError("Malformed histogram row")
        left, count = entry
        if isinstance(left, bool) or isinstance(count, bool):
            raise ValueError("Malformed histogram numbers")
        left = float(left)
        count = float(count)
        if (
            not math.isfinite(left)
            or not math.isclose(left, edges[i], rel_tol=0, abs_tol=1e-9)
            or not math.isfinite(count)
            or count < 0
            or not count.is_integer()
        ):
            raise ValueError("Invalid histogram edge or count")
        counts.append(int(count))
    return counts


def main():
    import ee
    import runner_io_s24 as rio

    cfg = json.loads(Path("task.json").read_text(encoding="utf-8"))
    inputs = rio.get_inputs()  # Must precede every Earth Engine call here.

    county = inputs["county_mask"]
    histogram_cfg = cfg["histogram"]
    lower = histogram_cfg["min"]
    upper = histogram_cfg["max"]
    bins = histogram_cfg["bins"]
    edges = [
        lower + i * (upper - lower) / bins
        for i in range(bins + 1)
    ]

    tile_size = cfg["tile_size"]
    width, height = cfg["width"], cfg["height"]
    if width % tile_size or height % tile_size:
        raise ValueError("Window dimensions must be divisible by tile_size")

    # The window transform already includes the parent-window offsets.
    # Applying window_offsets_in_parent a second time would shift the grid.
    offsets = cfg["window_offsets_in_parent"]
    if not all(isinstance(offsets[k], int) for k in ("row", "col")):
        raise ValueError("Invalid parent offsets")

    rectangles = []
    tile_pixels = []
    for row in range(0, height, tile_size):
        for col in range(0, width, tile_size):
            rectangles.append(
                tile_rectangle(ee, cfg, row, col, tile_size, tile_size)
            )
            tile_pixels.append(tile_size * tile_size)

    images = {
        date: ee.Image(cfg[date + "_id"]).select("VV").updateMask(county)
        for date in ("pre", "post")
    }
    reducer = (
        ee.Reducer.fixedHistogram(lower, upper, bins, False).unweighted()
        .combine(reducer2=ee.Reducer.count().unweighted(), sharedInputs=True)
    )

    def fetch_batch(job):
        date, start, end = job
        reductions = []
        for index in range(start, end):
            reduction = images[date].reduceRegion(
                reducer=reducer,
                geometry=rectangles[index],
                crs=cfg["crs"],
                crsTransform=cfg["window_transform"],
                maxPixels=cfg["max_pixels"],
                tileScale=cfg["tile_scale"],
                bestEffort=False,
            )
            reductions.append(ee.Dictionary({
                "histogram": reduction.get("VV_histogram"),
                "valid_pixels": reduction.get("VV_count"),
            }))
        return date, start, ee.List(reductions).getInfo()

    jobs = [
        (date, start, min(start + 8, len(rectangles)))
        for date in ("pre", "post")
        for start in range(0, len(rectangles), 8)
    ]
    transported = {
        date: [None] * len(rectangles) for date in ("pre", "post")
    }
    with ThreadPoolExecutor(max_workers=4) as executor:
        for date, start, rows in executor.map(fetch_batch, jobs):
            for offset, row in enumerate(rows):
                transported[date][start + offset] = row

    date_results = {}
    water = {}
    for date in ("pre", "post"):
        tiles = []
        for index, row in enumerate(transported[date]):
            counts = parse_histogram(row.get("histogram"), edges)
            valid = row.get("valid_pixels")
            if valid is None:
                valid = 0
            if (
                isinstance(valid, bool)
                or not math.isfinite(float(valid))
                or float(valid) != int(valid)
                or not 0 <= int(valid) <= tile_pixels[index]
            ):
                raise ValueError("Invalid VV valid-pixel count")
            tiles.append({
                "counts": counts,
                "valid_pixels": int(valid),
                "tile_pixels": int(tile_pixels[index]),
            })

        computed = bmax_otsu({
            "bin_edges": edges,
            "tiles": tiles,
            "bmax_cutoff": cfg["bmax_cutoff"],
            "threshold_range": cfg["threshold_range"],
        })
        pooled = [
            sum(tiles[i]["counts"][b] for i in computed["selected_tiles"])
            for b in range(bins)
        ]
        date_results[date] = {
            "status": computed["status"],
            "tile_valid_pixels": [tile["valid_pixels"] for tile in tiles],
            "tile_bmax": computed["tile_bmax"],
            "selected_tiles": computed["selected_tiles"],
            "split_index": computed["split_index"],
            "threshold": computed["threshold"],
            "criterion": computed["criterion"],
            "pooled_histogram_counts": pooled,
        }
        if computed["status"] == "OK":
            water[date] = images[date].lt(computed["threshold"]).rename("water")
        else:
            water[date] = (
                images[date].multiply(0)
                .updateMask(ee.Image.constant(0))
                .rename("water")
            )

    wc = inputs["jrc_waterclass"]
    obs = inputs["jrc_valid_obs"]
    wc_present = wc.mask().unmask(0, False).gt(0)
    explicit_known = (
        wc.eq(1).Or(wc.eq(2)).Or(wc.eq(3)).unmask(0, False)
    )
    observed_without_class = (
        wc_present.Not().And(obs.gt(0).unmask(0, False))
    )
    known = explicit_known.Or(observed_without_class)
    permanent = wc.eq(3).unmask(0, False)

    both_ok = all(date_results[d]["status"] == "OK" for d in ("pre", "post"))
    if both_ok:
        flood = (
            water["post"]
            .And(water["pre"].Not())
            .And(permanent.Not())
            .updateMask(known)
            .updateMask(county)
            .rename("flood")
        )
    else:
        flood = (
            ee.Image.constant(0)
            .updateMask(ee.Image.constant(0))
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
        "status": "OK" if both_ok else "NO_BIMODAL_TILE",
        "pre": date_results["pre"],
        "post": date_results["post"],
        "outputs": outputs,
    }
    Path("result.json").write_text(
        json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
