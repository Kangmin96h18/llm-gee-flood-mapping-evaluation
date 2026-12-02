import json
import math
from pathlib import Path


def bmax_otsu(payload):
    """Calculate tile Bmax values and an Otsu threshold from selected tiles."""
    edges = [float(v) for v in payload["bin_edges"]]
    if len(edges) < 2 or any(not math.isfinite(v) for v in edges):
        raise ValueError("Invalid bin edges")
    if any(a >= b for a, b in zip(edges, edges[1:])):
        raise ValueError("Bin edges must be strictly increasing")

    bins = len(edges) - 1
    lo, hi = map(float, payload["threshold_range"])
    cutoff = float(payload["bmax_cutoff"])
    if not (math.isfinite(lo) and math.isfinite(hi) and lo <= hi):
        raise ValueError("Invalid threshold range")
    if not 0 < cutoff < 1:
        raise ValueError("Invalid Bmax cutoff")

    candidates = [
        s for s in range(bins - 1) if lo <= edges[s + 1] <= hi
    ]
    centres = [
        edges[i] / 2.0 + edges[i + 1] / 2.0 for i in range(bins)
    ]

    # Rescaling coordinates does not change normalized between-class variance.
    coordinate_scale = max(abs(x) for x in centres) or 1.0
    x = [v / coordinate_scale for v in centres]

    def criteria(counts):
        if sum(c > 0 for c in counts) < 2 or not candidates:
            return []
        count_scale = max(counts)
        weights = [c / count_scale for c in counts]
        total = math.fsum(weights)
        mean = math.fsum(w * v for w, v in zip(weights, x)) / total
        variance = math.fsum(
            w * (v - mean) ** 2 for w, v in zip(weights, x)
        ) / total

        values = []
        for s in candidates:
            n0 = math.fsum(weights[:s + 1])
            n1 = math.fsum(weights[s + 1:])
            if n0 <= 0 or n1 <= 0:
                continue
            m0 = math.fsum(
                weights[i] * x[i] for i in range(s + 1)
            ) / n0
            m1 = math.fsum(
                weights[i] * x[i] for i in range(s + 1, bins)
            ) / n1
            eta = (n0 / total) * (n1 / total) * (m0 - m1) ** 2 / variance
            if not math.isfinite(eta):
                raise ValueError("Non-finite criterion")
            values.append((s, float(eta)))
        return values

    tiles = payload["tiles"]
    if not tiles:
        raise ValueError("At least one tile is required")

    histograms = []
    tile_bmax = []
    selected = []
    for index, tile in enumerate(tiles):
        counts = [float(c) for c in tile["counts"]]
        if len(counts) != bins or any(
            not math.isfinite(c) or c < 0 for c in counts
        ):
            raise ValueError("Invalid tile histogram")
        valid = tile["valid_pixels"]
        pixels = tile["tile_pixels"]
        if (
            isinstance(valid, bool)
            or isinstance(pixels, bool)
            or int(valid) != valid
            or int(pixels) != pixels
            or pixels <= 0
            or not 0 <= valid <= pixels
        ):
            raise ValueError("Invalid tile pixel counts")
        histograms.append(counts)

        scores = criteria(counts) if 2 * valid >= pixels else []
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
        math.fsum(histograms[t][b] for t in selected) for b in range(bins)
    ]
    scores = criteria(pooled)
    if not scores:
        raise ValueError("Selected histograms have no defined pooled split")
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


def tile_rectangle(ee, cfg, row, col, size):
    a, b, c, d, e, f = cfg["window_transform"]
    corners = [
        (a * cc + b * rr + c, d * cc + e * rr + f)
        for rr, cc in (
            (row, col),
            (row, col + size),
            (row + size, col),
            (row + size, col + size),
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
    for index, pair in enumerate(raw):
        if not isinstance(pair, (list, tuple)) or len(pair) != 2:
            raise ValueError("Malformed fixed histogram row")
        left, count = map(float, pair)
        if (
            not math.isfinite(left)
            or not math.isfinite(count)
            or abs(left - edges[index]) > 1e-10
            or count < 0
            or count != int(count)
        ):
            raise ValueError("Invalid fixed histogram edge or count")
        counts.append(int(count))
    return counts


def analyse(ee, image, cfg, edges):
    size = int(cfg["tile_size"])
    locations = [
        (row, col)
        for row in range(0, int(cfg["height"]), size)
        for col in range(0, int(cfg["width"]), size)
    ]
    hist_cfg = cfg["histogram"]
    reducer = (
        ee.Reducer.fixedHistogram(
            hist_cfg["min"], hist_cfg["max"], hist_cfg["bins"], False
        )
        .unweighted()
        .combine(
            reducer2=ee.Reducer.count().unweighted(),
            sharedInputs=True,
        )
        .setOutputs(["histogram", "valid_pixels"])
    )

    tiles = []
    # Batching limits the number of simultaneous server-side aggregations.
    for start in range(0, len(locations), 4):
        requests = []
        for row, col in locations[start:start + 4]:
            reduction = image.reduceRegion(
                reducer=reducer,
                geometry=tile_rectangle(ee, cfg, row, col, size),
                crs=cfg["crs"],
                crsTransform=cfg["window_transform"],
                maxPixels=cfg["max_pixels"],
                tileScale=cfg["tile_scale"],
                bestEffort=False,
            )
            requests.append(reduction)
        reductions = ee.List(requests).getInfo()
        for reduction in reductions:
            if not isinstance(reduction, dict):
                raise ValueError("Invalid reduction response")
            raw = reduction.get("VV_histogram")
            raw_valid = reduction.get("VV_valid_pixels")
            # Nonempty responses must use the requested reducer output names.
            if reduction and not (
                "VV_histogram" in reduction
                and "VV_valid_pixels" in reduction
            ):
                raise ValueError("Unexpected reduction output names")
            valid = 0 if raw_valid is None else raw_valid
            if (
                isinstance(valid, bool)
                or not math.isfinite(float(valid))
                or int(valid) != valid
                or not 0 <= valid <= size * size
            ):
                raise ValueError("Invalid VV valid-pixel count")
            tiles.append({
                "counts": parse_histogram(raw, edges),
                "valid_pixels": int(valid),
                "tile_pixels": size * size,
            })

    calculated = bmax_otsu({
        "bin_edges": edges,
        "tiles": tiles,
        "bmax_cutoff": cfg["bmax_cutoff"],
        "threshold_range": cfg["threshold_range"],
    })
    pooled = [
        sum(tiles[t]["counts"][b] for t in calculated["selected_tiles"])
        for b in range(len(edges) - 1)
    ]
    date_result = {
        "status": calculated["status"],
        "tile_valid_pixels": [t["valid_pixels"] for t in tiles],
        "tile_bmax": calculated["tile_bmax"],
        "selected_tiles": calculated["selected_tiles"],
        "split_index": calculated["split_index"],
        "threshold": calculated["threshold"],
        "criterion": calculated["criterion"],
        "pooled_histogram_counts": pooled,
    }
    if calculated["status"] == "OK":
        water = image.lt(calculated["threshold"])
    else:
        water = image.lt(0).updateMask(ee.Image.constant(0))
    return date_result, water.rename("water")


def main():
    import ee
    import runner_io_s24 as rio

    cfg = json.loads(Path("task.json").read_text(encoding="utf-8"))
    inputs = rio.get_inputs()

    county = inputs["county_mask"]
    hist_cfg = cfg["histogram"]
    bins = int(hist_cfg["bins"])
    edges = [
        hist_cfg["min"] + i * (hist_cfg["max"] - hist_cfg["min"]) / bins
        for i in range(bins + 1)
    ]

    dates = {}
    water = {}
    for date in ("pre", "post"):
        image = ee.Image(cfg[date + "_id"]).select("VV").updateMask(county)
        dates[date], water[date] = analyse(ee, image, cfg, edges)

    wc = inputs["jrc_waterclass"]
    obs = inputs["jrc_valid_obs"]
    explicit_known = wc.eq(1).Or(wc.eq(2)).Or(wc.eq(3)).unmask(0, False)
    absent_class = wc.mask().unmask(0, False).eq(0)
    observed = obs.gt(0).unmask(0, False)
    known = explicit_known.Or(absent_class.And(observed))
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
