import json
import math
from pathlib import Path

import ee
import runner_io_main as rio


def bmax_otsu(payload):
    """Compute tile selection and pooled Otsu statistics without I/O."""
    edges = [float(value) for value in payload["bin_edges"]]
    tiles = payload["tiles"]
    cutoff = float(payload["bmax_cutoff"])
    lo, hi = [float(value) for value in payload["threshold_range"]]
    bins = len(edges) - 1

    if bins < 1 or not all(math.isfinite(value) for value in edges):
        raise ValueError("Invalid bin edges")
    if any(edges[i] >= edges[i + 1] for i in range(bins)):
        raise ValueError("Bin edges must be strictly increasing")
    if not tiles or not 0 < cutoff < 1 or lo > hi:
        raise ValueError("Invalid Bmax parameters")

    centres = [(edges[i] + edges[i + 1]) / 2.0 for i in range(bins)]
    candidates = [
        s for s in range(bins - 1) if lo <= edges[s + 1] <= hi
    ]

    def criteria(counts):
        if sum(value > 0 for value in counts) < 2:
            return []
        total = math.fsum(counts)
        if total == 0:
            return []

        mean = math.fsum(
            (count / total) * centre
            for count, centre in zip(counts, centres)
        )
        variance = math.fsum(
            (count / total) * (centre - mean) ** 2
            for count, centre in zip(counts, centres)
        )

        values = []
        for s in candidates:
            n0 = math.fsum(counts[:s + 1])
            n1 = math.fsum(counts[s + 1:])
            if n0 == 0 or n1 == 0:
                continue
            m0 = math.fsum(
                counts[i] * centres[i] for i in range(s + 1)
            ) / n0
            m1 = math.fsum(
                counts[i] * centres[i] for i in range(s + 1, bins)
            ) / n1
            eta = (n0 / total) * (n1 / total) * (m0 - m1) ** 2 / variance
            if not math.isfinite(eta):
                raise ValueError("Non-finite criterion")
            values.append((s, float(eta)))
        return values

    histograms = []
    tile_bmax = []
    selected = []

    for index, tile in enumerate(tiles):
        counts = [float(value) for value in tile["counts"]]
        if len(counts) != bins or any(
            not math.isfinite(value) or value < 0 for value in counts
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
            or not 0 <= valid <= pixels
        ):
            raise ValueError("Invalid pixel counts")

        histograms.append(counts)
        value = None
        if 2 * valid >= pixels:
            scores = criteria(counts)
            if scores:
                value = float(max(eta for _, eta in scores))
        tile_bmax.append(value)
        if value is not None and value > cutoff:
            selected.append(int(index))

    if not selected:
        return {
            "status": "NO_BIMODAL_TILE",
            "tile_bmax": tile_bmax,
            "selected_tiles": [],
            "split_index": None,
            "threshold": None,
            "criterion": None,
        }

    pooled = [
        math.fsum(histograms[index][i] for index in selected)
        for i in range(bins)
    ]
    scores = criteria(pooled)
    if not scores:
        raise ValueError("Selected histograms have no pooled candidate")
    maximum = max(eta for _, eta in scores)
    split, criterion = next(
        (s, eta) for s, eta in scores if eta >= maximum - 1e-12
    )
    return {
        "status": "OK",
        "tile_bmax": tile_bmax,
        "selected_tiles": selected,
        "split_index": int(split),
        "threshold": float(edges[split + 1]),
        "criterion": float(criterion),
    }


def rectangle(cfg, row, col, rows, cols):
    a, b, c, d, e, f = cfg["window_transform"]
    if b != 0 or d != 0:
        raise ValueError("The supplied grid must be axis-aligned")
    x0 = c + a * col
    x1 = c + a * (col + cols)
    y0 = f + e * row
    y1 = f + e * (row + rows)
    return ee.Geometry.Rectangle(
        [min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1)],
        proj=ee.Projection(cfg["crs"]),
        geodesic=False,
    )


def reduction_args(cfg, geometry):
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
    for index, pair in enumerate(raw):
        if not isinstance(pair, (list, tuple)) or len(pair) != 2:
            raise ValueError("Malformed histogram row")
        left, count = pair
        if (
            isinstance(left, bool)
            or not isinstance(left, (int, float))
            or not math.isfinite(left)
            or abs(left - edges[index]) > 1e-9
        ):
            raise ValueError("Unexpected histogram edge")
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


def analyse(image, cfg):
    hist_cfg = cfg["histogram"]
    bins = int(hist_cfg["bins"])
    minimum = hist_cfg["min"]
    maximum = hist_cfg["max"]
    if (minimum, maximum, bins) != (-40, 10, 256):
        raise ValueError("Unexpected transport histogram configuration")
    edges = [
        float(minimum + i * (maximum - minimum) / bins)
        for i in range(bins + 1)
    ]

    size = int(cfg["tile_size"])
    width = int(cfg["width"])
    height = int(cfg["height"])
    if width % size or height % size:
        raise ValueError("Window must contain whole fixed tiles")

    reducer = (
        ee.Reducer.fixedHistogram(-40, 10, 256, False)
        .unweighted()
        .setOutputs(["hist"])
        .combine(
            reducer2=ee.Reducer.count().unweighted().setOutputs(["valid"]),
            sharedInputs=True,
        )
    )

    reductions = []
    for row in range(0, height, size):
        for col in range(0, width, size):
            reductions.append(
                image.reduceRegion(
                    reducer=reducer,
                    **reduction_args(
                        cfg, rectangle(cfg, row, col, size, size)
                    )
                )
            )

    raw_results = []
    for start in range(0, len(reductions), 8):
        batch = ee.List(reductions[start:start + 8]).getInfo()
        if not isinstance(batch, list) or len(batch) != len(
            reductions[start:start + 8]
        ):
            raise ValueError("Incomplete tile reduction")
        raw_results.extend(batch)

    tiles = []
    valid_counts = []
    for result in raw_results:
        if not isinstance(result, dict):
            raise ValueError("Malformed tile reduction")
        counts = parse_histogram(result.get("VV_hist"), edges)
        valid = result.get("VV_valid")
        if valid is None:
            valid = 0
        if (
            isinstance(valid, bool)
            or not isinstance(valid, (int, float))
            or not math.isfinite(valid)
            or int(valid) != valid
            or not 0 <= valid <= size * size
        ):
            raise ValueError("Malformed valid-pixel count")
        valid = int(valid)
        valid_counts.append(valid)
        tiles.append({
            "counts": counts,
            "valid_pixels": valid,
            "tile_pixels": size * size,
        })

    computed = bmax_otsu({
        "bin_edges": edges,
        "tiles": tiles,
        "bmax_cutoff": cfg["bmax_cutoff"],
        "threshold_range": cfg["threshold_range"],
    })

    selected = computed["selected_tiles"]
    pooled = [
        sum(tiles[index]["counts"][bin_index] for index in selected)
        for bin_index in range(bins)
    ]
    result = {
        "status": computed["status"],
        "tile_valid_pixels": valid_counts,
        "tile_bmax": computed["tile_bmax"],
        "selected_tiles": selected,
        "split_index": computed["split_index"],
        "threshold": computed["threshold"],
        "criterion": computed["criterion"],
        "pooled_histogram_counts": pooled,
    }

    if computed["status"] == "OK":
        water = image.lt(computed["threshold"])
    else:
        water = image.multiply(0).updateMask(ee.Image.constant(0))
    return result, water.rename("water")


def main():
    cfg = json.loads(Path("task.json").read_text(encoding="utf-8"))

    # This helper must perform initialization before any Earth Engine operation.
    inputs = rio.get_inputs()

    county = inputs["county_mask"]
    grid = {
        "crs": cfg["crs"],
        "crsTransform": cfg["window_transform"],
    }

    results = {}
    water = {}
    for date in ("pre", "post"):
        image = (
            ee.Image(cfg[date + "_id"])
            .select("VV")
            .reproject(**grid)
            .updateMask(county)
        )
        results[date], water[date] = analyse(image, cfg)

    wc = inputs["jrc_waterclass"].reproject(**grid)
    obs = inputs["jrc_valid_obs"].reproject(**grid)

    explicit_known = wc.eq(1).Or(wc.eq(2)).Or(wc.eq(3)).unmask(0, False)
    wc_missing = wc.mask().unmask(0, False).Not()
    observed = obs.gt(0).unmask(0, False)
    known = explicit_known.Or(wc_missing.And(observed))
    permanent = wc.eq(3).unmask(0, False)

    both_ok = all(results[date]["status"] == "OK" for date in ("pre", "post"))
    if both_ok:
        flood = (
            water["post"]
            .And(water["pre"].Not())
            .And(permanent.Not())
            .updateMask(known)
            .updateMask(county)
        )
    else:
        flood = (
            ee.Image.constant(0)
            .reproject(**grid)
            .updateMask(ee.Image.constant(0))
        )

    outputs = {
        "pre_water": rio.save_raster(water["pre"], "pre_water"),
        "post_water": rio.save_raster(water["post"], "post_water"),
        "flood": rio.save_raster(flood.rename("flood"), "flood"),
    }
    for name, receipt in outputs.items():
        if not isinstance(receipt, dict) or receipt.get("status") != "completed":
            raise RuntimeError("Export did not complete: " + name)

    result = {
        "status": "OK" if both_ok else "NO_BIMODAL_TILE",
        "pre": results["pre"],
        "post": results["post"],
        "outputs": outputs,
    }
    Path("result.json").write_text(
        json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
