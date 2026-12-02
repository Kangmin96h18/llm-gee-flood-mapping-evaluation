import json
import math
from collections.abc import Mapping


def bmax_otsu(payload):
    """Compute tile selection and pooled Bmax–Otsu without external I/O."""
    edges = [float(x) for x in payload["bin_edges"]]
    if len(edges) < 2 or any(not math.isfinite(x) for x in edges):
        raise ValueError("Invalid bin edges")
    if any(a >= b for a, b in zip(edges, edges[1:])):
        raise ValueError("Bin edges must be strictly increasing")

    bins = len(edges) - 1
    centres = [a * 0.5 + b * 0.5 for a, b in zip(edges, edges[1:])]
    lo, hi = map(float, payload["threshold_range"])
    cutoff = float(payload["bmax_cutoff"])
    if not (math.isfinite(lo) and math.isfinite(hi) and lo <= hi):
        raise ValueError("Invalid threshold range")
    if not 0.0 < cutoff < 1.0:
        raise ValueError("Invalid Bmax cutoff")

    candidates = [
        s for s in range(bins - 1) if lo <= edges[s + 1] <= hi
    ]
    tiles = payload["tiles"]
    if not tiles:
        raise ValueError("The tile list must not be empty")

    def split_scores(counts):
        if sum(c > 0.0 for c in counts) < 2 or not candidates:
            return []

        # Scaling counts leaves all probabilities and scores unchanged.
        largest = max(counts)
        scaled = [c / largest for c in counts]
        total = math.fsum(scaled)
        probabilities = [c / total for c in scaled]
        mean = math.fsum(p * x for p, x in zip(probabilities, centres))
        variance = math.fsum(
            p * (x - mean) ** 2 for p, x in zip(probabilities, centres)
        )

        prefix_mass = []
        prefix_moment = []
        mass = 0.0
        moment = 0.0
        for p, x in zip(probabilities, centres):
            mass += p
            moment += p * x
            prefix_mass.append(mass)
            prefix_moment.append(moment)

        # Compute suffixes independently to retain very small nonempty classes.
        suffix_mass = [0.0] * bins
        suffix_moment = [0.0] * bins
        mass = 0.0
        moment = 0.0
        for i in range(bins - 1, -1, -1):
            mass += probabilities[i]
            moment += probabilities[i] * centres[i]
            suffix_mass[i] = mass
            suffix_moment[i] = moment

        scores = []
        for s in candidates:
            p0 = prefix_mass[s]
            p1 = suffix_mass[s + 1]
            if p0 > 0.0 and p1 > 0.0:
                m0 = prefix_moment[s] / p0
                m1 = suffix_moment[s + 1] / p1
                eta = p0 * p1 * (m0 - m1) ** 2 / variance
                if not math.isfinite(eta):
                    raise ValueError("Nonfinite between-class variance")
                scores.append((s, float(eta)))
        return scores

    tile_counts = []
    tile_bmax = []
    selected = []

    for index, tile in enumerate(tiles):
        counts = [float(c) for c in tile["counts"]]
        if len(counts) != bins or any(
            not math.isfinite(c) or c < 0.0 for c in counts
        ):
            raise ValueError("Invalid histogram counts")
        valid = tile["valid_pixels"]
        pixels = tile["tile_pixels"]
        if (
            isinstance(valid, bool)
            or isinstance(pixels, bool)
            or int(valid) != valid
            or int(pixels) != pixels
            or pixels <= 0
            or valid < 0
            or valid > pixels
        ):
            raise ValueError("Invalid tile pixel counts")

        tile_counts.append(counts)
        scores = split_scores(counts) if 2 * valid >= pixels else []
        maximum = max((value for _, value in scores), default=None)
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
        math.fsum(tile_counts[t][b] for t in selected)
        for b in range(bins)
    ]
    scores = split_scores(pooled)
    if not scores:
        raise ValueError("Selected tiles produced no defined pooled split")
    maximum = max(value for _, value in scores)
    split, criterion = next(
        (s, value) for s, value in scores if value >= maximum - 1e-12
    )
    result.update(
        status="OK",
        split_index=int(split),
        threshold=float(edges[split + 1]),
        criterion=float(criterion),
    )
    return result


def _unpack_inputs(inputs):
    if isinstance(inputs, Mapping):
        return (
            inputs["county_mask"],
            inputs["jrc_waterclass"],
            inputs["jrc_valid_obs"],
        )
    if all(
        hasattr(inputs, name)
        for name in ("county_mask", "jrc_waterclass", "jrc_valid_obs")
    ):
        return (
            inputs.county_mask,
            inputs.jrc_waterclass,
            inputs.jrc_valid_obs,
        )
    county, waterclass, observations = inputs
    return county, waterclass, observations


def _parse_histogram(value, edges):
    bins = len(edges) - 1
    if value is None or value == []:
        return [0] * bins
    if not isinstance(value, list) or len(value) != bins:
        raise ValueError("Malformed nonempty histogram")
    counts = []
    for i, row in enumerate(value):
        if not isinstance(row, (list, tuple)) or len(row) != 2:
            raise ValueError("Malformed histogram row")
        left, count = row
        if (
            isinstance(left, bool)
            or not isinstance(left, (int, float))
            or not math.isfinite(left)
            or left != edges[i]
        ):
            raise ValueError("Unexpected histogram bin edge")
        if (
            isinstance(count, bool)
            or not isinstance(count, (int, float))
            or not math.isfinite(count)
            or count < 0
            or int(count) != count
        ):
            raise ValueError("Invalid unweighted histogram count")
        counts.append(int(count))
    return counts


def main():
    with open("task.json", "r", encoding="utf-8") as handle:
        task = json.load(handle)

    import runner_io_main

    supplied = runner_io_main.get_inputs()

    import ee

    county, waterclass, observations = _unpack_inputs(supplied)
    crs = task["crs"]
    transform = task["window_transform"]
    width = int(task["width"])
    height = int(task["height"])
    tile_size = int(task["tile_size"])
    projection = ee.Projection(crs)

    def frozen(image):
        return ee.Image(image).reproject(crs=crs, crsTransform=transform)

    county = frozen(county)
    waterclass = frozen(waterclass)
    observations = frozen(observations)

    scenes = {
        "pre": frozen(ee.Image(task["pre_id"]).select(["VV"])).updateMask(county),
        "post": frozen(ee.Image(task["post_id"]).select(["VV"])).updateMask(county),
    }

    histogram = task["histogram"]
    minimum = float(histogram["min"])
    maximum = float(histogram["max"])
    bins = int(histogram["bins"])
    edges = [
        minimum + i * (maximum - minimum) / bins for i in range(bins + 1)
    ]

    reducer = (
        ee.Reducer.fixedHistogram(minimum, maximum, bins, False)
        .unweighted()
        .setOutputs(["histogram"])
        .combine(
            reducer2=ee.Reducer.count()
            .unweighted()
            .setOutputs(["valid_pixels"]),
            sharedInputs=True,
        )
    )

    a, b, c, d, e, f = transform
    if b != 0 or d != 0:
        raise ValueError("This task requires an axis-aligned frozen grid")

    tiles = []
    for row in range(0, height, tile_size):
        for col in range(0, width, tile_size):
            row_end = min(row + tile_size, height)
            col_end = min(col + tile_size, width)
            x0, x1 = c + a * col, c + a * col_end
            y0, y1 = f + e * row, f + e * row_end
            rectangle = ee.Geometry.Rectangle(
                [min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1)],
                proj=projection,
                geodesic=False,
            )
            tiles.append(
                (rectangle, (row_end - row) * (col_end - col))
            )

    reductions = {"pre": [], "post": []}
    # Bound concurrent aggregations while transferring only histogram/count data.
    for date in ("pre", "post"):
        image = scenes[date]
        for start in range(0, len(tiles), 8):
            batch = []
            for rectangle, _ in tiles[start:start + 8]:
                batch.append(
                    image.reduceRegion(
                        reducer=reducer,
                        geometry=rectangle,
                        crs=crs,
                        crsTransform=transform,
                        maxPixels=int(task["max_pixels"]),
                        tileScale=int(task["tile_scale"]),
                        bestEffort=False,
                    )
                )
            values = ee.List(batch).getInfo()
            if not isinstance(values, list) or len(values) != len(batch):
                raise ValueError("Incomplete tile reduction response")
            reductions[date].extend(values)

    date_results = {}
    for date in ("pre", "post"):
        payload_tiles = []
        for reduction, (_, tile_pixels) in zip(reductions[date], tiles):
            if reduction is None:
                reduction = {}
            if not isinstance(reduction, dict):
                raise ValueError("Malformed reduction response")
            counts = _parse_histogram(reduction.get("VV_histogram"), edges)
            valid = reduction.get("VV_valid_pixels")
            if valid is None:
                valid = 0
            if (
                isinstance(valid, bool)
                or not isinstance(valid, (int, float))
                or not math.isfinite(valid)
                or int(valid) != valid
                or not 0 <= valid <= tile_pixels
            ):
                raise ValueError("Invalid VV valid-pixel count")
            payload_tiles.append(
                {
                    "counts": counts,
                    "valid_pixels": int(valid),
                    "tile_pixels": int(tile_pixels),
                }
            )

        pure_result = bmax_otsu(
            {
                "bin_edges": edges,
                "tiles": payload_tiles,
                "bmax_cutoff": task["bmax_cutoff"],
                "threshold_range": task["threshold_range"],
            }
        )
        pooled = [
            sum(payload_tiles[t]["counts"][i]
                for t in pure_result["selected_tiles"])
            for i in range(bins)
        ]
        date_results[date] = {
            "status": pure_result["status"],
            "tile_valid_pixels": [
                tile["valid_pixels"] for tile in payload_tiles
            ],
            "tile_bmax": pure_result["tile_bmax"],
            "selected_tiles": pure_result["selected_tiles"],
            "split_index": pure_result["split_index"],
            "threshold": pure_result["threshold"],
            "criterion": pure_result["criterion"],
            "pooled_histogram_counts": pooled,
        }

    empty = frozen(ee.Image.constant(0)).updateMask(ee.Image.constant(0))
    water = {}
    for date in ("pre", "post"):
        result = date_results[date]
        if result["status"] == "OK":
            water[date] = (
                scenes[date].lt(result["threshold"]).rename("water").toByte()
            )
        else:
            water[date] = empty.rename("water").toByte()

    both_ok = all(
        date_results[date]["status"] == "OK" for date in ("pre", "post")
    )
    if both_ok:
        explicit_known = (
            waterclass.eq(1)
            .Or(waterclass.eq(2))
            .Or(waterclass.eq(3))
            .unmask(0, False)
        )
        missing_waterclass = waterclass.mask().unmask(0, False).Not()
        observed = observations.unmask(0, False).gt(0)
        known = explicit_known.Or(missing_waterclass.And(observed))
        permanent = waterclass.eq(3).unmask(0, False)
        flood = (
            water["post"]
            .And(water["pre"].Not())
            .And(permanent.Not())
            .updateMask(known)
            .updateMask(county)
            .rename("flood")
            .toByte()
        )
    else:
        flood = empty.rename("flood").toByte()

    outputs = {}
    outputs["pre_water"] = runner_io_main.save_raster(
        water["pre"], "pre_water"
    )
    outputs["post_water"] = runner_io_main.save_raster(
        water["post"], "post_water"
    )
    outputs["flood"] = runner_io_main.save_raster(flood, "flood")

    result = {
        "status": "OK" if both_ok else "NO_BIMODAL_TILE",
        "pre": date_results["pre"],
        "post": date_results["post"],
        "outputs": outputs,
    }
    with open("result.json", "w", encoding="utf-8") as handle:
        json.dump(result, handle, ensure_ascii=False, allow_nan=False, indent=2)
        handle.write("\n")


if __name__ == "__main__":
    main()
