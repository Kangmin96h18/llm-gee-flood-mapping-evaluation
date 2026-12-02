import json
import math
from pathlib import Path


def bmax_otsu(payload):
    """Compute tile Bmax selection and pooled Otsu without I/O or GEE."""
    edges = [float(value) for value in payload["bin_edges"]]
    centres = [
        edges[i] / 2.0 + edges[i + 1] / 2.0
        for i in range(len(edges) - 1)
    ]
    bins = len(centres)
    lo, hi = payload["threshold_range"]
    candidates = [
        s for s in range(bins - 1)
        if lo <= edges[s + 1] <= hi
    ]
    cutoff = float(payload["bmax_cutoff"])
    tiles = payload["tiles"]

    def criteria(counts):
        if sum(value > 0 for value in counts) < 2:
            return []
        total = math.fsum(counts)
        if total == 0:
            return []

        weights = [value / total for value in counts]
        mean = math.fsum(w * x for w, x in zip(weights, centres))
        variance = math.fsum(
            w * (x - mean) ** 2 for w, x in zip(weights, centres)
        )

        values = []
        for s in candidates:
            left = math.fsum(weights[:s + 1])
            right = math.fsum(weights[s + 1:])
            if left == 0 or right == 0:
                continue
            m0 = math.fsum(
                weights[i] * centres[i] for i in range(s + 1)
            ) / left
            m1 = math.fsum(
                weights[i] * centres[i] for i in range(s + 1, bins)
            ) / right
            eta = left * right * (m0 - m1) ** 2 / variance
            values.append((s, float(eta)))
        return values

    tile_bmax = []
    selected = []
    for index, tile in enumerate(tiles):
        maximum = None
        if 2 * tile["valid_pixels"] >= tile["tile_pixels"]:
            values = criteria(tile["counts"])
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

    pooled = [
        math.fsum(tiles[index]["counts"][b] for index in selected)
        for b in range(bins)
    ]
    values = criteria(pooled)
    if not values:
        raise ArithmeticError("Selected histograms have no defined pooled split")
    maximum = max(value for _, value in values)
    split, criterion = next(
        (s, value) for s, value in values
        if value >= maximum - 1e-12
    )
    result.update({
        "status": "OK",
        "split_index": int(split),
        "threshold": float(edges[split + 1]),
        "criterion": float(criterion),
    })
    return result


def tile_rectangle(ee, cfg, row, col, size):
    a, b, c, d, e, f = cfg["window_transform"]
    corners = [
        (a * x + b * y + c, d * x + e * y + f)
        for x, y in (
            (col, row),
            (col + size, row),
            (col, row + size),
            (col + size, row + size),
        )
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
    for index, item in enumerate(raw):
        if not isinstance(item, (list, tuple)) or len(item) != 2:
            raise ValueError("Malformed histogram row")
        left, count = item
        if (
            not isinstance(left, (int, float))
            or not math.isfinite(left)
            or abs(left - edges[index]) > 1e-10
        ):
            raise ValueError("Unexpected histogram bin edge")
        if (
            not isinstance(count, (int, float))
            or not math.isfinite(count)
            or count < 0
            or int(count) != count
        ):
            raise ValueError("Invalid unweighted histogram count")
        counts.append(int(count))
    return counts


def analyse(ee, image, cfg, edges):
    size = int(cfg["tile_size"])
    histogram_cfg = cfg["histogram"]
    reducer = (
        ee.Reducer.fixedHistogram(
            histogram_cfg["min"],
            histogram_cfg["max"],
            histogram_cfg["bins"],
            False,
        )
        .unweighted()
        .combine(
            reducer2=ee.Reducer.count().unweighted(),
            sharedInputs=True,
        )
        .setOutputs(["histogram", "valid_pixels"])
    )

    rectangles = [
        tile_rectangle(ee, cfg, row, col, size)
        for row in range(0, cfg["height"], size)
        for col in range(0, cfg["width"], size)
    ]

    tiles = []
    # Small batches bound the number of concurrent server-side aggregations.
    for start in range(0, len(rectangles), 4):
        requests = []
        for geometry in rectangles[start:start + 4]:
            reduced = image.reduceRegion(
                reducer=reducer,
                geometry=geometry,
                crs=cfg["crs"],
                crsTransform=cfg["window_transform"],
                maxPixels=cfg["max_pixels"],
                tileScale=cfg["tile_scale"],
                bestEffort=False,
            )
            requests.append(reduced)
        rows = ee.List(requests).getInfo()
        for reduced in rows:
            raw_count = reduced.get("VV_valid_pixels")
            if raw_count is None:
                raw_count = 0
            if (
                not isinstance(raw_count, (int, float))
                or not math.isfinite(raw_count)
                or raw_count != int(raw_count)
                or not 0 <= raw_count <= size * size
            ):
                raise ValueError("Invalid valid-pixel count")
            tiles.append({
                "counts": parse_histogram(
                    reduced.get("VV_histogram"), edges
                ),
                "valid_pixels": int(raw_count),
                "tile_pixels": size * size,
            })

    calculation = bmax_otsu({
        "bin_edges": edges,
        "tiles": tiles,
        "bmax_cutoff": cfg["bmax_cutoff"],
        "threshold_range": cfg["threshold_range"],
    })
    pooled = [
        sum(tiles[index]["counts"][b]
            for index in calculation["selected_tiles"])
        for b in range(len(edges) - 1)
    ]
    result = {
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
        water = image.lt(calculation["threshold"]).rename("water")
    else:
        water = (
            image.multiply(0)
            .updateMask(ee.Image.constant(0))
            .rename("water")
        )
    return result, water


def main():
    import ee
    import runner_io_main as rio

    cfg = json.loads(Path("task.json").read_text(encoding="utf-8"))
    inputs = rio.get_inputs()

    county = inputs["county_mask"]
    histogram = cfg["histogram"]
    bins = int(histogram["bins"])
    edges = [
        histogram["min"]
        + i * (histogram["max"] - histogram["min"]) / bins
        for i in range(bins + 1)
    ]

    dates = {}
    water = {}
    for date in ("pre", "post"):
        image = (
            ee.Image(cfg[date + "_id"])
            .select("VV")
            .updateMask(county)
        )
        dates[date], water[date] = analyse(ee, image, cfg, edges)

    wc = inputs["jrc_waterclass"]
    obs = inputs["jrc_valid_obs"]
    filled_wc = wc.unmask(0, False)
    explicit_known = (
        filled_wc.eq(1)
        .Or(filled_wc.eq(2))
        .Or(filled_wc.eq(3))
    )
    missing_wc = wc.mask().unmask(0, False).eq(0)
    observed = obs.gt(0).unmask(0, False)
    known = explicit_known.Or(missing_wc.And(observed))
    permanent = filled_wc.eq(3)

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
        if isinstance(receipt, dict) and "status" in receipt:
            if receipt["status"] != "completed":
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
        json.dumps(result, ensure_ascii=False, allow_nan=False),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
