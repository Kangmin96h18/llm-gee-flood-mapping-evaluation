import json
import math
from pathlib import Path


def bmax_otsu(payload):
    """Compute tile Bmax selection and pooled Otsu without I/O or GEE calls."""
    edges = [float(value) for value in payload["bin_edges"]]
    bins = len(edges) - 1
    if bins < 1 or any(not math.isfinite(x) for x in edges):
        raise ValueError("Invalid bin edges")
    if any(edges[i] >= edges[i + 1] for i in range(bins)):
        raise ValueError("Bin edges must be strictly increasing")

    lo, hi = map(float, payload["threshold_range"])
    cutoff = float(payload["bmax_cutoff"])
    if not (lo <= hi and 0 < cutoff < 1):
        raise ValueError("Invalid threshold range or cutoff")

    centres = [edges[i] / 2.0 + edges[i + 1] / 2.0 for i in range(bins)]
    candidates = [
        s for s in range(bins - 1)
        if lo <= edges[s + 1] <= hi
    ]

    def criteria(counts):
        positive = sum(value > 0 for value in counts)
        if positive < 2:
            return []
        total = math.fsum(counts)
        probabilities = [value / total for value in counts]
        mean = math.fsum(p * x for p, x in zip(probabilities, centres))
        offsets = [x - mean for x in centres]
        variance = math.fsum(
            p * offset * offset
            for p, offset in zip(probabilities, offsets)
        )
        values = []
        for s in candidates:
            p0 = math.fsum(probabilities[:s + 1])
            p1 = math.fsum(probabilities[s + 1:])
            if p0 == 0 or p1 == 0:
                continue
            m0 = math.fsum(
                probabilities[i] * offsets[i] for i in range(s + 1)
            ) / p0
            m1 = math.fsum(
                probabilities[i] * offsets[i] for i in range(s + 1, bins)
            ) / p1
            eta = p0 * p1 * (m0 - m1) ** 2 / variance
            if not math.isfinite(eta):
                raise ValueError("Non-finite criterion")
            values.append((s, float(eta)))
        return values

    tiles = payload["tiles"]
    if not tiles:
        raise ValueError("At least one tile is required")

    tile_bmax = []
    selected = []
    histograms = []
    for index, tile in enumerate(tiles):
        counts = [float(value) for value in tile["counts"]]
        if len(counts) != bins:
            raise ValueError("Histogram length mismatch")
        if any(not math.isfinite(value) or value < 0 for value in counts):
            raise ValueError("Invalid histogram count")
        valid = tile["valid_pixels"]
        size = tile["tile_pixels"]
        if (
            isinstance(valid, bool) or isinstance(size, bool)
            or int(valid) != valid or int(size) != size
            or size <= 0 or valid < 0 or valid > size
        ):
            raise ValueError("Invalid tile pixel counts")
        histograms.append(counts)
        values = criteria(counts) if 2 * valid >= size else []
        maximum = max((eta for _, eta in values), default=None)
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

    pooled = [
        math.fsum(histograms[index][b] for index in selected)
        for b in range(bins)
    ]
    values = criteria(pooled)
    if not values:
        raise ValueError("Selected tiles produced no defined pooled split")
    maximum = max(eta for _, eta in values)
    split, criterion = next(
        (s, eta) for s, eta in values if eta >= maximum - 1e-12
    )
    result.update({
        "status": "OK",
        "split_index": int(split),
        "threshold": float(edges[split + 1]),
        "criterion": float(criterion),
    })
    return result


def parse_histogram(raw, edges):
    bins = len(edges) - 1
    if raw is None or raw == []:
        return [0] * bins
    if not isinstance(raw, list) or len(raw) != bins:
        raise ValueError("Malformed non-empty fixed histogram")
    counts = []
    for i, row in enumerate(raw):
        if not isinstance(row, (list, tuple)) or len(row) != 2:
            raise ValueError("Malformed histogram row")
        left, count = row
        if isinstance(left, bool) or isinstance(count, bool):
            raise ValueError("Invalid histogram value")
        left = float(left)
        count = float(count)
        if (
            not math.isfinite(left)
            or not math.isclose(left, edges[i], rel_tol=0, abs_tol=1e-10)
            or not math.isfinite(count)
            or count < 0
            or count != math.floor(count)
        ):
            raise ValueError("Invalid fixed histogram edge or count")
        counts.append(int(count))
    return counts


def parse_valid_count(raw, tile_pixels):
    if raw is None:
        return 0
    if isinstance(raw, bool):
        raise ValueError("Invalid valid-pixel count")
    value = float(raw)
    if (
        not math.isfinite(value)
        or value != math.floor(value)
        or not 0 <= value <= tile_pixels
    ):
        raise ValueError("Invalid valid-pixel count")
    return int(value)


def main():
    import ee
    import runner_io_s24 as rio

    cfg = json.loads(Path("task.json").read_text(encoding="utf-8"))
    inputs = rio.get_inputs()

    county = inputs["county_mask"]
    transform = cfg["window_transform"]
    width, height = int(cfg["width"]), int(cfg["height"])
    tile_size = int(cfg["tile_size"])
    if width % tile_size or height % tile_size:
        raise ValueError("Window dimensions are not multiples of tile_size")
    rows, cols = height // tile_size, width // tile_size
    tile_pixels = tile_size * tile_size

    histogram = cfg["histogram"]
    hist_min = histogram["min"]
    hist_max = histogram["max"]
    bins = int(histogram["bins"])
    if (hist_min, hist_max, bins) != (-40, 10, 256):
        raise ValueError("Unexpected histogram transport configuration")
    edges = [
        hist_min + i * (hist_max - hist_min) / bins
        for i in range(bins + 1)
    ]

    projection = ee.Projection(cfg["crs"])

    def rectangle(row, col):
        a, b, c, d, e, f = transform
        corners = [
            (a * x + b * y + c, d * x + e * y + f)
            for x, y in (
                (col, row),
                (col + tile_size, row),
                (col, row + tile_size),
                (col + tile_size, row + tile_size),
            )
        ]
        xs = [point[0] for point in corners]
        ys = [point[1] for point in corners]
        return ee.Geometry.Rectangle(
            [min(xs), min(ys), max(xs), max(ys)],
            proj=projection,
            geodesic=False,
        )

    regions = [
        rectangle(i * tile_size, j * tile_size)
        for i in range(rows)
        for j in range(cols)
    ]

    def reduction_arguments(geometry):
        return {
            "geometry": geometry,
            "crs": cfg["crs"],
            "crsTransform": transform,
            "maxPixels": int(cfg["max_pixels"]),
            "tileScale": cfg["tile_scale"],
            "bestEffort": False,
        }

    images = {
        date: ee.Image(cfg[date + "_id"]).select("VV").updateMask(county)
        for date in ("pre", "post")
    }
    dates = {}
    waters = {}
    for date in ("pre", "post"):
        image = images[date]
        tiles = []
        # Small batches bound both request size and concurrent aggregation load.
        for start in range(0, len(regions), 8):
            requests = []
            for geometry in regions[start:start + 8]:
                args = reduction_arguments(geometry)
                hist_result = image.reduceRegion(
                    reducer=ee.Reducer.fixedHistogram(
                        hist_min, hist_max, bins, False
                    ).unweighted(),
                    **args,
                )
                count_result = image.reduceRegion(
                    reducer=ee.Reducer.count().unweighted(),
                    **args,
                )
                requests.append(ee.Dictionary({
                    "histogram": hist_result.get("VV"),
                    "valid_pixels": count_result.get("VV"),
                }))
            actual_results = ee.List(requests).getInfo()
            if len(actual_results) != len(requests):
                raise ValueError("Incomplete tile reduction response")
            for actual in actual_results:
                tiles.append({
                    "counts": parse_histogram(actual.get("histogram"), edges),
                    "valid_pixels": parse_valid_count(
                        actual.get("valid_pixels"), tile_pixels
                    ),
                    "tile_pixels": tile_pixels,
                })

        calculated = bmax_otsu({
            "bin_edges": edges,
            "tiles": tiles,
            "bmax_cutoff": cfg["bmax_cutoff"],
            "threshold_range": cfg["threshold_range"],
        })
        selected = calculated["selected_tiles"]
        pooled = [
            sum(tiles[index]["counts"][b] for index in selected)
            for b in range(bins)
        ]
        dates[date] = {
            "status": calculated["status"],
            "tile_valid_pixels": [tile["valid_pixels"] for tile in tiles],
            "tile_bmax": calculated["tile_bmax"],
            "selected_tiles": selected,
            "split_index": calculated["split_index"],
            "threshold": calculated["threshold"],
            "criterion": calculated["criterion"],
            "pooled_histogram_counts": pooled,
        }
        if calculated["status"] == "OK":
            waters[date] = image.lt(calculated["threshold"]).rename(date + "_water")
        else:
            waters[date] = (
                image.multiply(0)
                .updateMask(ee.Image.constant(0))
                .rename(date + "_water")
            )

    wc = inputs["jrc_waterclass"]
    obs = inputs["jrc_valid_obs"]
    present = wc.mask().unmask(0, False).gt(0)
    classes = wc.unmask(0, False)
    known_class = classes.eq(1).Or(classes.eq(2)).Or(classes.eq(3))
    observed_without_class = present.Not().And(obs.unmask(0, False).gt(0))
    known = known_class.Or(observed_without_class)
    permanent = classes.eq(3)

    flood = (
        waters["post"]
        .And(waters["pre"].Not())
        .And(permanent.Not())
        .updateMask(known)
        .updateMask(county)
        .rename("flood")
    )

    outputs = {
        "pre_water": rio.save_raster(waters["pre"], "pre_water"),
        "post_water": rio.save_raster(waters["post"], "post_water"),
        "flood": rio.save_raster(flood, "flood"),
    }
    if any(receipt.get("status") != "completed" for receipt in outputs.values()):
        raise RuntimeError("An export did not complete")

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
