import json
import math
from pathlib import Path


def bmax_otsu(payload):
    """Compute tile Bmax selection and the pooled Otsu split without I/O."""
    edges = [float(x) for x in payload["bin_edges"]]
    centres = [
        edges[i] / 2.0 + edges[i + 1] / 2.0
        for i in range(len(edges) - 1)
    ]
    lo, hi = payload["threshold_range"]
    candidates = [
        s for s in range(len(centres) - 1)
        if lo <= edges[s + 1] <= hi
    ]
    cutoff = float(payload["bmax_cutoff"])
    tiles = payload["tiles"]

    def criteria(counts):
        counts = [float(c) for c in counts]
        if sum(c > 0 for c in counts) < 2:
            return []
        total = math.fsum(counts)
        mean = math.fsum(c * x for c, x in zip(counts, centres)) / total
        variance = math.fsum(
            (c / total) * (x - mean) ** 2
            for c, x in zip(counts, centres)
        )
        result = []
        for s in candidates:
            n0 = math.fsum(counts[:s + 1])
            n1 = math.fsum(counts[s + 1:])
            if n0 == 0 or n1 == 0:
                continue
            m0 = math.fsum(
                counts[i] * centres[i] for i in range(s + 1)
            ) / n0
            m1 = math.fsum(
                counts[i] * centres[i]
                for i in range(s + 1, len(counts))
            ) / n1
            eta = (n0 / total) * (n1 / total) * (m0 - m1) ** 2 / variance
            result.append((s, float(eta)))
        return result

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
        math.fsum(float(tiles[t]["counts"][i]) for t in selected)
        for i in range(len(centres))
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


def parse_histogram(raw, edges):
    bins = len(edges) - 1
    if raw is None or raw == []:
        return [0] * bins
    if not isinstance(raw, list) or len(raw) != bins:
        raise ValueError("Malformed non-empty fixed histogram")
    counts = []
    for i, pair in enumerate(raw):
        if not isinstance(pair, (list, tuple)) or len(pair) != 2:
            raise ValueError("Malformed histogram row")
        left, count = pair
        if isinstance(left, bool) or isinstance(count, bool):
            raise ValueError("Boolean histogram value")
        left, count = float(left), float(count)
        if (
            not math.isfinite(left)
            or not math.isfinite(count)
            or abs(left - edges[i]) > 1e-9
            or count < 0
            or not count.is_integer()
        ):
            raise ValueError("Invalid unweighted histogram value")
        counts.append(int(count))
    return counts


def analyse(ee, image, cfg):
    histogram = cfg["histogram"]
    lower = histogram["min"]
    upper = histogram["max"]
    bins = int(histogram["bins"])
    edges = [
        lower + i * (upper - lower) / bins for i in range(bins + 1)
    ]
    reducer = (
        ee.Reducer.fixedHistogram(lower, upper, bins, False)
        .unweighted()
        .combine(
            reducer2=ee.Reducer.count().unweighted(),
            sharedInputs=True,
        )
        .setOutputs(["histogram", "valid"])
    )

    size = int(cfg["tile_size"])
    descriptors = []
    for row in range(0, int(cfg["height"]), size):
        for col in range(0, int(cfg["width"]), size):
            height = min(size, int(cfg["height"]) - row)
            width = min(size, int(cfg["width"]) - col)
            descriptors.append((row, col, height, width))

    tiles = []
    # Small batches bound the number of concurrently evaluated aggregations.
    for start in range(0, len(descriptors), 4):
        batch_descriptors = descriptors[start:start + 4]
        reductions = []
        for row, col, height, width in batch_descriptors:
            reductions.append(image.reduceRegion(
                reducer=reducer,
                geometry=tile_rectangle(ee, cfg, row, col, height, width),
                crs=cfg["crs"],
                crsTransform=cfg["window_transform"],
                maxPixels=cfg["max_pixels"],
                tileScale=cfg["tile_scale"],
                bestEffort=False,
            ))
        values = ee.List(reductions).getInfo()
        if len(values) != len(batch_descriptors):
            raise ValueError("Missing tile reductions")
        for raw, (_, _, height, width) in zip(values, batch_descriptors):
            raw = raw or {}
            counts = parse_histogram(raw.get("VV_histogram"), edges)
            valid_raw = raw.get("VV_valid")
            valid = 0 if valid_raw is None else float(valid_raw)
            if (
                isinstance(valid_raw, bool)
                or not math.isfinite(valid)
                or valid != int(valid)
                or not 0 <= valid <= height * width
            ):
                raise ValueError("Invalid VV observation count")
            tiles.append({
                "counts": counts,
                "valid_pixels": int(valid),
                "tile_pixels": int(height * width),
            })

    computed = bmax_otsu({
        "bin_edges": edges,
        "tiles": tiles,
        "bmax_cutoff": cfg["bmax_cutoff"],
        "threshold_range": cfg["threshold_range"],
    })

    pooled = [
        sum(tiles[t]["counts"][i] for t in computed["selected_tiles"])
        for i in range(bins)
    ]
    result = {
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
        water = image.lt(computed["threshold"])
    else:
        water = image.lt(0).updateMask(ee.Image.constant(0))
    return result, water


def main():
    import ee
    import runner_io_s24 as rio

    cfg = json.loads(Path("task.json").read_text(encoding="utf-8"))
    inputs = rio.get_inputs()  # Must precede all Earth Engine calls here.
    county = inputs["county_mask"]

    dates = {}
    water = {}
    for date in ("pre", "post"):
        image = (
            ee.Image(cfg[date + "_id"])
            .select("VV")
            .updateMask(county)
        )
        dates[date], water[date] = analyse(ee, image, cfg)

    wc = inputs["jrc_waterclass"]
    obs = inputs["jrc_valid_obs"]
    filled_wc = wc.unmask(-1, False)
    wc_missing = wc.mask().unmask(0, False).eq(0)
    known = (
        filled_wc.eq(1)
        .Or(filled_wc.eq(2))
        .Or(filled_wc.eq(3))
        .Or(wc_missing.And(obs.unmask(0, False).gt(0)))
    )
    permanent = filled_wc.eq(3)

    if all(dates[date]["status"] == "OK" for date in ("pre", "post")):
        flood = (
            water["post"]
            .And(water["pre"].Not())
            .And(permanent.Not())
            .updateMask(known)
            .updateMask(county)
        )
    else:
        flood = ee.Image.constant(0).updateMask(ee.Image.constant(0))

    outputs = {
        "pre_water": rio.save_raster(water["pre"], "pre_water"),
        "post_water": rio.save_raster(water["post"], "post_water"),
        "flood": rio.save_raster(flood, "flood"),
    }
    if any(receipt.get("status") != "completed" for receipt in outputs.values()):
        raise RuntimeError("An export did not complete")

    result = {
        "status": (
            "OK"
            if all(dates[d]["status"] == "OK" for d in ("pre", "post"))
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
