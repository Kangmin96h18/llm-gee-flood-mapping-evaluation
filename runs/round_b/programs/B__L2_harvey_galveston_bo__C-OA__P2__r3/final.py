import json
import math
from pathlib import Path


def bmax_otsu(payload):
    """Compute tile Bmax selection and pooled Otsu without I/O or GEE."""
    edges = [float(v) for v in payload["bin_edges"]]
    bins = len(edges) - 1
    tiles = payload["tiles"]
    cutoff = float(payload["bmax_cutoff"])
    lo, hi = map(float, payload["threshold_range"])

    if bins < 1 or any(not math.isfinite(v) for v in edges):
        raise ValueError("Invalid bin edges")
    if any(a >= b for a, b in zip(edges, edges[1:])):
        raise ValueError("Bin edges must be strictly increasing")
    if not tiles or not 0 < cutoff < 1 or not lo <= hi:
        raise ValueError("Invalid Bmax parameters")

    centres = [edges[i] / 2.0 + edges[i + 1] / 2.0
               for i in range(bins)]
    coordinate_scale = max(abs(x) for x in centres) or 1.0
    x = [v / coordinate_scale for v in centres]
    candidates = [s for s in range(bins - 1)
                  if lo <= edges[s + 1] <= hi]

    def criteria(counts):
        if sum(v > 0 for v in counts) < 2 or not candidates:
            return []
        # Scaling counts and coordinates leaves eta unchanged.
        largest = max(counts)
        weights = [v / largest for v in counts]
        total = math.fsum(weights)
        probabilities = [v / total for v in weights]
        mean = math.fsum(p * z for p, z in zip(probabilities, x))
        variance = math.fsum(
            p * (z - mean) ** 2 for p, z in zip(probabilities, x)
        )
        values = []
        for s in candidates:
            p0 = math.fsum(probabilities[:s + 1])
            p1 = math.fsum(probabilities[s + 1:])
            if p0 == 0 or p1 == 0:
                continue
            m0 = math.fsum(probabilities[i] * x[i]
                           for i in range(s + 1)) / p0
            m1 = math.fsum(probabilities[i] * x[i]
                           for i in range(s + 1, bins)) / p1
            eta = p0 * p1 * (m0 - m1) ** 2 / variance
            if not math.isfinite(eta):
                raise ValueError("Non-finite criterion")
            values.append((s, float(eta)))
        return values

    histograms = []
    tile_bmax = []
    selected = []
    for index, tile in enumerate(tiles):
        counts = [float(v) for v in tile["counts"]]
        if len(counts) != bins or any(
            not math.isfinite(v) or v < 0 for v in counts
        ):
            raise ValueError("Invalid tile counts")
        valid = tile["valid_pixels"]
        pixels = tile["tile_pixels"]
        if (isinstance(valid, bool) or isinstance(pixels, bool)
                or int(valid) != valid or int(pixels) != pixels
                or pixels <= 0 or not 0 <= valid <= pixels):
            raise ValueError("Invalid tile pixel counts")
        histograms.append(counts)
        values = criteria(counts) if 2 * valid >= pixels else []
        maximum = max((v for _, v in values), default=None)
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
        math.fsum(histograms[t][i] for t in selected)
        for i in range(bins)
    ]
    values = criteria(pooled)
    if not values:
        raise ValueError("Selected tiles produced no defined pooled split")
    maximum = max(v for _, v in values)
    split, criterion = next(
        (s, v) for s, v in values if v >= maximum - 1e-12
    )
    result.update({
        "status": "OK",
        "split_index": int(split),
        "threshold": float(edges[split + 1]),
        "criterion": float(criterion),
    })
    return result


def tile_rectangle(ee, cfg, row, col, tile_height, tile_width):
    a, b, c, d, e, f = cfg["window_transform"]
    corners = [
        (a * cc + b * rr + c, d * cc + e * rr + f)
        for rr in (row, row + tile_height)
        for cc in (col, col + tile_width)
    ]
    xs, ys = zip(*corners)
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
    for i, entry in enumerate(raw):
        if not isinstance(entry, (list, tuple)) or len(entry) != 2:
            raise ValueError("Malformed histogram row")
        left, count = entry
        if (not isinstance(left, (int, float))
                or not math.isfinite(left)
                or abs(left - edges[i]) > 1e-10):
            raise ValueError("Unexpected histogram bin boundary")
        if (not isinstance(count, (int, float))
                or not math.isfinite(count) or count < 0):
            raise ValueError("Invalid histogram count")
        counts.append(int(count) if int(count) == count else float(count))
    return counts


def parse_valid_count(value, tile_pixels):
    if value is None:
        return 0
    if (isinstance(value, bool) or not isinstance(value, (int, float))
            or not math.isfinite(value) or int(value) != value
            or not 0 <= value <= tile_pixels):
        raise ValueError("Invalid valid-pixel reduction")
    return int(value)


def analyse_date(ee, image, cfg, edges):
    tile_size = cfg["tile_size"]
    rows = cfg["height"] // tile_size
    cols = cfg["width"] // tile_size
    if rows * tile_size != cfg["height"] or cols * tile_size != cfg["width"]:
        raise ValueError("Window is not evenly partitioned into tiles")

    hcfg = cfg["histogram"]
    histogram_reducer = ee.Reducer.fixedHistogram(
        hcfg["min"], hcfg["max"], hcfg["bins"], False
    ).unweighted()
    count_reducer = ee.Reducer.count().unweighted()

    tiles = []
    # Small batches bound the number of simultaneous server aggregations.
    for start in range(0, rows * cols, 4):
        requests = []
        sizes = []
        for tile_id in range(start, min(start + 4, rows * cols)):
            i, j = divmod(tile_id, cols)
            rectangle = tile_rectangle(
                ee, cfg, i * tile_size, j * tile_size,
                tile_size, tile_size,
            )
            arguments = reduction_arguments(cfg, rectangle)
            histogram = image.reduceRegion(
                reducer=histogram_reducer, **arguments
            ).get("VV")
            valid = image.reduceRegion(
                reducer=count_reducer, **arguments
            ).get("VV")
            requests.append(ee.Dictionary({
                "histogram": histogram,
                "valid_pixels": valid,
            }))
            sizes.append(tile_size * tile_size)

        actual_results = ee.List(requests).getInfo()
        for actual, tile_pixels in zip(actual_results, sizes):
            tiles.append({
                "counts": parse_histogram(actual.get("histogram"), edges),
                "valid_pixels": parse_valid_count(
                    actual.get("valid_pixels"), tile_pixels
                ),
                "tile_pixels": tile_pixels,
            })

    result = bmax_otsu({
        "bin_edges": edges,
        "tiles": tiles,
        "bmax_cutoff": cfg["bmax_cutoff"],
        "threshold_range": cfg["threshold_range"],
    })
    selected = result["selected_tiles"]
    pooled = [
        sum(tiles[t]["counts"][b] for t in selected)
        for b in range(len(edges) - 1)
    ]
    date_result = {
        "status": result["status"],
        "tile_valid_pixels": [t["valid_pixels"] for t in tiles],
        "tile_bmax": result["tile_bmax"],
        "selected_tiles": selected,
        "split_index": result["split_index"],
        "threshold": result["threshold"],
        "criterion": result["criterion"],
        "pooled_histogram_counts": pooled,
    }
    if result["status"] == "OK":
        water = image.lt(result["threshold"]).rename("water")
    else:
        water = image.multiply(0).updateMask(ee.Image(0)).rename("water")
    return date_result, water


def main():
    import ee
    import runner_io_s24 as rio

    cfg = json.loads(Path("task.json").read_text(encoding="utf-8"))
    # This helper performs initialization and is the first Earth Engine call.
    inputs = rio.get_inputs()

    # window_transform already includes the parent-grid offsets; do not apply
    # window_offsets_in_parent a second time.
    county = inputs["county_mask"]
    hcfg = cfg["histogram"]
    edges = [
        hcfg["min"] + i * (hcfg["max"] - hcfg["min"]) / hcfg["bins"]
        for i in range(hcfg["bins"] + 1)
    ]

    dates = {}
    waters = {}
    for date in ("pre", "post"):
        vv = ee.Image(cfg[date + "_id"]).select("VV").updateMask(county)
        dates[date], waters[date] = analyse_date(ee, vv, cfg, edges)

    wc = inputs["jrc_waterclass"]
    obs = inputs["jrc_valid_obs"]
    wc_present = wc.mask().unmask(0, False).gt(0)
    explicit_known = (
        wc.eq(1).Or(wc.eq(2)).Or(wc.eq(3)).unmask(0, False)
    )
    observed = obs.gt(0).unmask(0, False)
    known = explicit_known.Or(wc_present.Not().And(observed))
    permanent = wc.eq(3).unmask(0, False)

    # The logical operations retain the intersection of the two VV masks.
    # A missing threshold supplies an entirely masked water image.
    flood = (
        waters["post"]
        .And(waters["pre"].Not())
        .And(permanent.Not())
        .updateMask(known)
        .updateMask(county)
        .rename("flood")
    )

    outputs = {}
    for name, image in (
        ("pre_water", waters["pre"]),
        ("post_water", waters["post"]),
        ("flood", flood),
    ):
        receipt = rio.save_raster(image, name)
        if receipt.get("status") != "completed":
            raise RuntimeError("Raster export did not complete: " + name)
        outputs[name] = receipt

    result = {
        "status": (
            "OK" if all(dates[d]["status"] == "OK" for d in ("pre", "post"))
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
