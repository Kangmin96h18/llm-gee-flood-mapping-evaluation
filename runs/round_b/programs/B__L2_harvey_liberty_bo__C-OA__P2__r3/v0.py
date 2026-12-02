import json
import math
from pathlib import Path


def bmax_otsu(payload):
    """Compute tile Bmax selection and pooled Otsu without I/O or GEE."""
    edges = [float(v) for v in payload["bin_edges"]]
    tiles = payload["tiles"]
    cutoff = float(payload["bmax_cutoff"])
    lo, hi = (float(v) for v in payload["threshold_range"])
    bins = len(edges) - 1
    centres = [edges[i] / 2.0 + edges[i + 1] / 2.0
               for i in range(bins)]
    candidates = [s for s in range(bins - 1)
                  if lo <= edges[s + 1] <= hi]

    def criteria(counts):
        if sum(1 for v in counts if v > 0) < 2 or not candidates:
            return []
        # Scaling preserves every statistic and avoids overflow in count sums.
        largest = max(counts)
        weights = [float(v / largest) for v in counts]
        total = math.fsum(weights)
        probabilities = [v / total for v in weights]
        origin = centres[next(i for i, v in enumerate(weights) if v > 0)]
        positions = [x - origin for x in centres]
        mean = math.fsum(p * x for p, x in zip(probabilities, positions))
        variance = math.fsum(
            p * (x - mean) ** 2 for p, x in zip(probabilities, positions)
        )
        values = []
        for s in candidates:
            p0 = math.fsum(probabilities[:s + 1])
            p1 = math.fsum(probabilities[s + 1:])
            if p0 <= 0 or p1 <= 0:
                continue
            m0 = math.fsum(
                probabilities[i] * positions[i] for i in range(s + 1)
            ) / p0
            m1 = math.fsum(
                probabilities[i] * positions[i] for i in range(s + 1, bins)
            ) / p1
            eta = p0 * p1 * (m0 - m1) ** 2 / variance
            values.append((s, float(eta)))
        return values

    tile_bmax = []
    selected = []
    for index, tile in enumerate(tiles):
        value = None
        if 2 * tile["valid_pixels"] >= tile["tile_pixels"]:
            values = criteria(tile["counts"])
            if values:
                value = max(eta for _, eta in values)
        tile_bmax.append(value)
        if value is not None and value > cutoff:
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
        math.fsum(tiles[t]["counts"][i] for t in selected)
        for i in range(bins)
    ]
    values = criteria(pooled)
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
        if (
            isinstance(left, bool)
            or not isinstance(left, (int, float))
            or not math.isfinite(left)
            or abs(left - edges[i]) > 1e-10
        ):
            raise ValueError("Unexpected histogram bin edge")
        if (
            isinstance(count, bool)
            or not isinstance(count, (int, float))
            or not math.isfinite(count)
            or count < 0
            or count != int(count)
        ):
            raise ValueError("Invalid unweighted histogram count")
        counts.append(int(count))
    return counts


def main():
    import ee
    import runner_io_s24 as rio

    cfg = json.loads(Path("task.json").read_text(encoding="utf-8"))
    inputs = rio.get_inputs()  # Must precede every other Earth Engine call.
    county = inputs["county_mask"]

    histogram = cfg["histogram"]
    minimum = histogram["min"]
    maximum = histogram["max"]
    bins = histogram["bins"]
    edges = [
        minimum + i * (maximum - minimum) / bins
        for i in range(bins + 1)
    ]
    transform = cfg["window_transform"]
    projection = ee.Projection(cfg["crs"])
    tile_size = int(cfg["tile_size"])
    width, height = int(cfg["width"]), int(cfg["height"])
    if width % tile_size or height % tile_size:
        raise ValueError("The window must contain complete fixed tiles")

    def rectangle(row, col, rows, cols):
        a, b, c, d, e, f = transform
        corners = [
            (a * x + b * y + c, d * x + e * y + f)
            for x, y in (
                (col, row),
                (col + cols, row),
                (col, row + rows),
                (col + cols, row + rows),
            )
        ]
        xs, ys = zip(*corners)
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
        ee.Reducer.fixedHistogram(minimum, maximum, bins, False)
        .unweighted()
        .setOutputs(["histogram"])
        .combine(
            reducer2=ee.Reducer.count().unweighted().setOutputs(["valid_pixels"]),
            sharedInputs=True,
        )
    )

    dates = {}
    waters = {}
    for date in ("pre", "post"):
        vv = ee.Image(cfg[date + "_id"]).select("VV").updateMask(county)
        reductions = []
        # Bound the number of simultaneous server-side aggregations.
        for start in range(0, len(regions), 8):
            batch = []
            for geometry in regions[start:start + 8]:
                batch.append(vv.reduceRegion(
                    reducer=reducer,
                    geometry=geometry,
                    crs=cfg["crs"],
                    crsTransform=transform,
                    maxPixels=cfg["max_pixels"],
                    tileScale=cfg["tile_scale"],
                    bestEffort=False,
                ))
            reductions.extend(ee.List(batch).getInfo())

        tiles = []
        for reduction in reductions:
            reduction = reduction or {}
            counts = parse_histogram(reduction.get("VV_histogram"), edges)
            raw_valid = reduction.get("VV_valid_pixels")
            if raw_valid is None:
                valid = 0
            else:
                if (
                    isinstance(raw_valid, bool)
                    or not isinstance(raw_valid, (int, float))
                    or not math.isfinite(raw_valid)
                    or raw_valid != int(raw_valid)
                ):
                    raise ValueError("Invalid VV valid-pixel count")
                valid = int(raw_valid)
            if not 0 <= valid <= tile_size * tile_size:
                raise ValueError("VV valid-pixel count outside tile bounds")
            tiles.append({
                "counts": counts,
                "valid_pixels": valid,
                "tile_pixels": tile_size * tile_size,
            })

        outcome = bmax_otsu({
            "bin_edges": edges,
            "tiles": tiles,
            "bmax_cutoff": cfg["bmax_cutoff"],
            "threshold_range": cfg["threshold_range"],
        })
        pooled = [
            sum(tiles[t]["counts"][i] for t in outcome["selected_tiles"])
            for i in range(bins)
        ]
        date_result = dict(outcome)
        date_result["tile_valid_pixels"] = [
            tile["valid_pixels"] for tile in tiles
        ]
        date_result["pooled_histogram_counts"] = pooled
        dates[date] = date_result

        if outcome["status"] == "OK":
            waters[date] = vv.lt(outcome["threshold"]).rename(date + "_water")
        else:
            waters[date] = (
                vv.multiply(0).updateMask(ee.Image.constant(0))
                .rename(date + "_water")
            )

    wc = inputs["jrc_waterclass"]
    obs = inputs["jrc_valid_obs"]
    present = wc.mask().unmask(0, False).gt(0)
    known_class = (
        wc.eq(1).Or(wc.eq(2)).Or(wc.eq(3)).unmask(0, False)
    )
    observed_when_missing = (
        present.Not().And(obs.gt(0).unmask(0, False))
    )
    known = known_class.Or(observed_when_missing)
    permanent = wc.eq(3).unmask(0, False)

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
