import json
import math
from pathlib import Path


def bmax_otsu(payload):
    """Compute tile Bmax selection and pooled Otsu without external I/O."""
    edges = [float(v) for v in payload["bin_edges"]]
    bins = len(edges) - 1
    centres = [edges[i] / 2.0 + edges[i + 1] / 2.0 for i in range(bins)]
    lo, hi = payload["threshold_range"]
    candidates = [
        s for s in range(bins - 1) if lo <= edges[s + 1] <= hi
    ]
    cutoff = float(payload["bmax_cutoff"])
    tiles = payload["tiles"]

    def criteria(counts):
        positive = sum(c > 0 for c in counts)
        if positive < 2 or not candidates:
            return []
        # Rescaling counts does not alter probabilities or eta.
        largest = max(counts)
        scaled = [float(c / largest) for c in counts]
        total = math.fsum(scaled)
        weights = [c / total for c in scaled]
        mean = math.fsum(p * x for p, x in zip(weights, centres))
        variance = math.fsum(
            p * (x - mean) ** 2 for p, x in zip(weights, centres)
        )
        values = []
        for s in candidates:
            p0 = math.fsum(weights[:s + 1])
            p1 = math.fsum(weights[s + 1:])
            if p0 == 0 or p1 == 0:
                continue
            m0 = math.fsum(
                weights[i] * centres[i] for i in range(s + 1)
            ) / p0
            m1 = math.fsum(
                weights[i] * centres[i] for i in range(s + 1, bins)
            ) / p1
            eta = p0 * p1 * (m0 - m1) ** 2 / variance
            values.append((s, float(eta)))
        return values

    tile_bmax = []
    selected = []
    for index, tile in enumerate(tiles):
        value = None
        if 2 * tile["valid_pixels"] >= tile["tile_pixels"]:
            defined = criteria(tile["counts"])
            if defined:
                value = float(max(eta for _, eta in defined))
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
        math.fsum(float(tiles[t]["counts"][b]) for t in selected)
        for b in range(bins)
    ]
    defined = criteria(pooled)
    maximum = max(eta for _, eta in defined)
    split, criterion = next(
        (s, eta) for s, eta in defined if eta >= maximum - 1e-12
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
    points = [
        (a * x + b * y + c, d * x + e * y + f)
        for x, y in (
            (col, row),
            (col + cols, row),
            (col, row + rows),
            (col + cols, row + rows),
        )
    ]
    return ee.Geometry.Rectangle(
        [
            min(p[0] for p in points),
            min(p[1] for p in points),
            max(p[0] for p in points),
            max(p[1] for p in points),
        ],
        proj=ee.Projection(cfg["crs"]),
        geodesic=False,
    )


def decode_histogram(raw, edges):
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
            or count < 0
            or abs(left - edges[i]) > 1e-10
        ):
            raise ValueError("Invalid histogram edge or count")
        counts.append(int(count) if count.is_integer() else count)
    return counts


def analyse_date(ee, image, cfg, edges):
    histogram = cfg["histogram"]
    reducer = (
        ee.Reducer.fixedHistogram(
            histogram["min"], histogram["max"], histogram["bins"], False
        )
        .unweighted()
        .setOutputs(["histogram"])
        .combine(
            reducer2=ee.Reducer.count().unweighted().setOutputs(["valid_pixels"]),
            sharedInputs=True,
        )
    )

    size = cfg["tile_size"]
    rectangles = []
    tile_sizes = []
    for row in range(0, cfg["height"], size):
        for col in range(0, cfg["width"], size):
            rows = min(size, cfg["height"] - row)
            cols = min(size, cfg["width"] - col)
            rectangles.append(tile_rectangle(ee, cfg, row, col, rows, cols))
            tile_sizes.append(rows * cols)

    tiles = []
    # Bound the number of concurrent server-side aggregations per request.
    for start in range(0, len(rectangles), 8):
        reductions = []
        for geometry in rectangles[start:start + 8]:
            reductions.append(image.reduceRegion(
                reducer=reducer,
                geometry=geometry,
                crs=cfg["crs"],
                crsTransform=cfg["window_transform"],
                maxPixels=cfg["max_pixels"],
                tileScale=cfg["tile_scale"],
                bestEffort=False,
            ))
        records = ee.List(reductions).getInfo()
        for offset, record in enumerate(records):
            record = record or {}
            counts = decode_histogram(record.get("VV_histogram"), edges)
            raw_valid = record.get("VV_valid_pixels")
            valid_number = 0.0 if raw_valid is None else float(raw_valid)
            if (
                not math.isfinite(valid_number)
                or not valid_number.is_integer()
                or not 0 <= valid_number <= tile_sizes[start + offset]
            ):
                raise ValueError("Malformed valid-pixel count")
            tiles.append({
                "counts": counts,
                "valid_pixels": int(valid_number),
                "tile_pixels": int(tile_sizes[start + offset]),
            })

    answer = bmax_otsu({
        "bin_edges": edges,
        "tiles": tiles,
        "bmax_cutoff": cfg["bmax_cutoff"],
        "threshold_range": cfg["threshold_range"],
    })
    pooled = [
        sum(tiles[t]["counts"][b] for t in answer["selected_tiles"])
        for b in range(len(edges) - 1)
    ]
    date_result = {
        "status": answer["status"],
        "tile_valid_pixels": [int(t["valid_pixels"]) for t in tiles],
        "tile_bmax": answer["tile_bmax"],
        "selected_tiles": answer["selected_tiles"],
        "split_index": answer["split_index"],
        "threshold": answer["threshold"],
        "criterion": answer["criterion"],
        "pooled_histogram_counts": pooled,
    }

    if answer["status"] == "OK":
        water = image.lt(answer["threshold"])
    else:
        water = image.multiply(0).updateMask(ee.Image.constant(0))
    return date_result, water


def main():
    import ee
    import runner_io_s24 as rio

    cfg = json.loads(Path("task.json").read_text(encoding="utf-8"))
    inputs = rio.get_inputs()  # Must precede every Earth Engine call here.
    county = inputs["county_mask"]

    histogram = cfg["histogram"]
    edges = [
        histogram["min"]
        + i * (histogram["max"] - histogram["min"]) / histogram["bins"]
        for i in range(histogram["bins"] + 1)
    ]

    dates = {}
    water = {}
    for date in ("pre", "post"):
        image = ee.Image(cfg[date + "_id"]).select("VV").updateMask(county)
        dates[date], water[date] = analyse_date(ee, image, cfg, edges)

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

    both_ok = all(dates[d]["status"] == "OK" for d in ("pre", "post"))
    if both_ok:
        flood = (
            water["post"]
            .And(water["pre"].Not())
            .And(permanent.Not())
            .updateMask(known)
            .updateMask(county)
        )
    else:
        flood = ee.Image.constant(0).updateMask(ee.Image.constant(0))

    outputs = {}
    for name, image in (
        ("pre_water", water["pre"]),
        ("post_water", water["post"]),
        ("flood", flood),
    ):
        receipt = rio.save_raster(image.rename(name), name)
        if receipt.get("status") != "completed":
            raise RuntimeError("Export did not complete: " + name)
        outputs[name] = receipt

    result = {
        "status": "OK" if both_ok else "NO_BIMODAL_TILE",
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
