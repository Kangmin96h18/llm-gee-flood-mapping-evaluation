import json
import math
from collections.abc import Mapping


def bmax_otsu(payload):
    """Compute tile Bmax selection and pooled Otsu without external I/O."""
    edges = [float(value) for value in payload["bin_edges"]]
    if len(edges) < 2 or any(not math.isfinite(x) for x in edges):
        raise ValueError("Invalid bin edges")
    if any(a >= b for a, b in zip(edges, edges[1:])):
        raise ValueError("Bin edges must be strictly increasing")

    bins = len(edges) - 1
    centres = [a + (b - a) / 2.0 for a, b in zip(edges, edges[1:])]
    lo, hi = map(float, payload["threshold_range"])
    cutoff = float(payload["bmax_cutoff"])
    if not (lo <= hi and 0.0 < cutoff < 1.0):
        raise ValueError("Invalid threshold range or Bmax cutoff")

    candidates = [
        s for s in range(bins - 1) if lo <= edges[s + 1] <= hi
    ]
    tiles = payload["tiles"]
    if not tiles:
        raise ValueError("At least one tile is required")

    def criteria(counts):
        if sum(c > 0.0 for c in counts) < 2:
            return []

        total = math.fsum(counts)
        mean = math.fsum(c * x for c, x in zip(counts, centres)) / total
        variance = (
            math.fsum(c * (x - mean) ** 2 for c, x in zip(counts, centres))
            / total
        )

        # Separate prefix and suffix sums avoid subtracting a small class
        # from a much larger class.
        prefix_count = []
        prefix_moment = []
        count_sum = 0.0
        moment_sum = 0.0
        for count, centre in zip(counts, centres):
            count_sum += count
            moment_sum += count * centre
            prefix_count.append(count_sum)
            prefix_moment.append(moment_sum)

        suffix_count = [0.0] * bins
        suffix_moment = [0.0] * bins
        count_sum = 0.0
        moment_sum = 0.0
        for i in range(bins - 1, -1, -1):
            count_sum += counts[i]
            moment_sum += counts[i] * centres[i]
            suffix_count[i] = count_sum
            suffix_moment[i] = moment_sum

        result = []
        for s in candidates:
            n0 = prefix_count[s]
            n1 = suffix_count[s + 1]
            if n0 <= 0.0 or n1 <= 0.0:
                continue
            m0 = prefix_moment[s] / n0
            m1 = suffix_moment[s + 1] / n1
            eta = (n0 / total) * (n1 / total) * (m0 - m1) ** 2 / variance
            if not math.isfinite(eta):
                raise ValueError("Non-finite criterion")
            result.append((s, float(eta)))
        return result

    all_counts = []
    tile_bmax = []
    selected = []
    for index, tile in enumerate(tiles):
        counts = [float(value) for value in tile["counts"]]
        if len(counts) != bins or any(
            not math.isfinite(c) or c < 0.0 for c in counts
        ):
            raise ValueError("Invalid histogram counts")
        valid = tile["valid_pixels"]
        pixels = tile["tile_pixels"]
        if (
            isinstance(valid, bool)
            or isinstance(pixels, bool)
            or not isinstance(valid, int)
            or not isinstance(pixels, int)
            or pixels <= 0
            or not 0 <= valid <= pixels
        ):
            raise ValueError("Invalid tile pixel counts")
        all_counts.append(counts)

        values = criteria(counts) if 2 * valid >= pixels else []
        maximum = max((eta for _, eta in values), default=None)
        tile_bmax.append(maximum)
        if maximum is not None and maximum > cutoff:
            selected.append(index)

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
        math.fsum(all_counts[t][b] for t in selected)
        for b in range(bins)
    ]
    values = criteria(pooled)
    if not values:
        raise ValueError("Selected tiles produced no pooled candidate")
    maximum = max(eta for _, eta in values)
    split, eta = next(
        (s, value) for s, value in values if value >= maximum - 1e-12
    )
    result.update(
        status="OK",
        split_index=int(split),
        threshold=float(edges[split + 1]),
        criterion=float(eta),
    )
    return result


def main():
    import ee
    import runner_io_main

    with open("task.json", "r", encoding="utf-8") as stream:
        task = json.load(stream)

    # This must precede every Earth Engine call.
    inputs = runner_io_main.get_inputs()
    if isinstance(inputs, Mapping):
        county_mask = inputs["county_mask"]
        waterclass = inputs["jrc_waterclass"]
        valid_obs = inputs["jrc_valid_obs"]
    elif all(
        hasattr(inputs, name)
        for name in ("county_mask", "jrc_waterclass", "jrc_valid_obs")
    ):
        county_mask = inputs.county_mask
        waterclass = inputs.jrc_waterclass
        valid_obs = inputs.jrc_valid_obs
    else:
        county_mask, waterclass, valid_obs = inputs

    crs = task["crs"]
    transform = task["window_transform"]
    width = int(task["width"])
    height = int(task["height"])
    tile_size = int(task["tile_size"])
    if width % tile_size or height % tile_size:
        raise ValueError("Window dimensions must be divisible by tile size")

    histogram = task["histogram"]
    hmin = float(histogram["min"])
    hmax = float(histogram["max"])
    nbins = int(histogram["bins"])
    edges = [
        hmin + (hmax - hmin) * i / nbins for i in range(nbins + 1)
    ]

    projection = ee.Projection(crs)

    def on_grid(image):
        return ee.Image(image).reproject(crs=crs, crsTransform=transform)

    county = on_grid(county_mask).unmask(0, False).eq(1)
    wc = on_grid(waterclass)
    observations = on_grid(valid_obs).unmask(0, False)
    wc_filled = wc.unmask(0, False)
    wc_present = wc.mask().unmask(0, False).gt(0)
    known = (
        wc_filled.eq(1)
        .Or(wc_filled.eq(2))
        .Or(wc_filled.eq(3))
        .Or(wc_present.Not().And(observations.gt(0)))
    )
    permanent = wc_filled.eq(3)

    def rectangle(row, col, rows, cols):
        a, b, c, d, e, f = transform
        points = [
            (a * x + b * y + c, d * x + e * y + f)
            for x, y in (
                (col, row),
                (col + cols, row),
                (col, row + rows),
                (col + cols, row + rows),
            )
        ]
        xs, ys = zip(*points)
        return ee.Geometry.Rectangle(
            [min(xs), min(ys), max(xs), max(ys)],
            proj=projection,
            geodesic=False,
        )

    regions = [
        rectangle(row, col, tile_size, tile_size)
        for row in range(0, height, tile_size)
        for col in range(0, width, tile_size)
    ]
    reducer = (
        ee.Reducer.fixedHistogram(hmin, hmax, nbins, False)
        .unweighted()
        .combine(
            reducer2=ee.Reducer.count().unweighted(),
            sharedInputs=True,
        )
        .setOutputs(["histogram", "valid_pixels"])
    )

    def parse_histogram(raw):
        if raw is None or raw == []:
            return [0] * nbins
        if not isinstance(raw, list) or len(raw) != nbins:
            raise ValueError("Malformed nonempty histogram")
        counts = []
        for i, row in enumerate(raw):
            if not isinstance(row, (list, tuple)) or len(row) != 2:
                raise ValueError("Malformed histogram row")
            left, count = row
            left = float(left)
            count = float(count)
            if (
                not math.isfinite(left)
                or abs(left - edges[i]) > 1e-10
                or not math.isfinite(count)
                or count < 0.0
            ):
                raise ValueError("Invalid histogram edge or count")
            counts.append(int(count) if count.is_integer() else count)
        return counts

    def read_date(scene_id):
        vv = on_grid(ee.Image(scene_id).select("VV")).rename("vv")
        vv = vv.updateMask(county)
        reductions = []
        for region in regions:
            reductions.append(
                vv.reduceRegion(
                    reducer=reducer,
                    geometry=region,
                    crs=crs,
                    crsTransform=transform,
                    maxPixels=int(task["max_pixels"]),
                    tileScale=task["tile_scale"],
                    bestEffort=False,
                )
            )

        # Small batches limit simultaneous server-side aggregations.
        raw_tiles = []
        for start in range(0, len(reductions), 8):
            raw_tiles.extend(ee.List(reductions[start:start + 8]).getInfo())

        tiles = []
        for raw in raw_tiles:
            if not isinstance(raw, dict):
                raise ValueError("Invalid reduction result")
            if "vv_histogram" not in raw or "vv_valid_pixels" not in raw:
                raise ValueError("Missing reduction outputs")
            raw_valid = raw["vv_valid_pixels"]
            if raw_valid is None:
                valid = 0
            else:
                numeric = float(raw_valid)
                if not math.isfinite(numeric) or not numeric.is_integer():
                    raise ValueError("Invalid unweighted valid-pixel count")
                valid = int(numeric)
            tiles.append(
                {
                    "counts": parse_histogram(raw["vv_histogram"]),
                    "valid_pixels": valid,
                    "tile_pixels": tile_size * tile_size,
                }
            )

        outcome = bmax_otsu(
            {
                "bin_edges": edges,
                "tiles": tiles,
                "bmax_cutoff": task["bmax_cutoff"],
                "threshold_range": task["threshold_range"],
            }
        )
        pooled = [
            sum(tiles[t]["counts"][b] for t in outcome["selected_tiles"])
            for b in range(nbins)
        ]
        date_result = {
            "status": outcome["status"],
            "tile_valid_pixels": [tile["valid_pixels"] for tile in tiles],
            "tile_bmax": outcome["tile_bmax"],
            "selected_tiles": outcome["selected_tiles"],
            "split_index": outcome["split_index"],
            "threshold": outcome["threshold"],
            "criterion": outcome["criterion"],
            "pooled_histogram_counts": pooled,
        }

        if outcome["status"] == "OK":
            water = vv.lt(outcome["threshold"]).rename("water")
        else:
            water = (
                on_grid(ee.Image.constant(0))
                .updateMask(ee.Image.constant(0))
                .rename("water")
            )
        return date_result, water

    pre_result, pre_water = read_date(task["pre_id"])
    post_result, post_water = read_date(task["post_id"])

    both_ok = pre_result["status"] == "OK" and post_result["status"] == "OK"
    if both_ok:
        flood = (
            post_water.And(pre_water.Not())
            .And(permanent.Not())
            .updateMask(known)
            .updateMask(county)
            .rename("flood")
        )
    else:
        flood = (
            on_grid(ee.Image.constant(0))
            .updateMask(ee.Image.constant(0))
            .rename("flood")
        )

    outputs = {}
    for name, image in (
        ("pre_water", pre_water),
        ("post_water", post_water),
        ("flood", flood),
    ):
        outputs[name] = runner_io_main.save_raster(image, name)

    result = {
        "status": "OK" if both_ok else "NO_BIMODAL_TILE",
        "pre": pre_result,
        "post": post_result,
        "outputs": outputs,
    }
    with open("result.json", "w", encoding="utf-8") as stream:
        json.dump(result, stream, ensure_ascii=False, allow_nan=False, indent=2)
        stream.write("\n")


if __name__ == "__main__":
    main()
