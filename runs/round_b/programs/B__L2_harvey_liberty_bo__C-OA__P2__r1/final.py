import json
import math
import os
import time
from numbers import Integral
from pathlib import Path


def bmax_otsu(payload):
    """Pure tile selection and pooled Otsu calculation."""
    edges = [float(v) for v in payload["bin_edges"]]
    if len(edges) < 2 or any(not math.isfinite(v) for v in edges):
        raise ValueError("Invalid bin edges")
    if any(a >= b for a, b in zip(edges, edges[1:])):
        raise ValueError("Bin edges must be strictly increasing")

    bins = len(edges) - 1
    centres = [a / 2.0 + b / 2.0 for a, b in zip(edges, edges[1:])]
    cutoff = float(payload["bmax_cutoff"])
    lo, hi = map(float, payload["threshold_range"])
    if not 0 < cutoff < 1 or not lo <= hi:
        raise ValueError("Invalid selection parameters")

    candidates = [
        s for s in range(bins - 1) if lo <= edges[s + 1] <= hi
    ]
    tiles = payload["tiles"]
    if not tiles:
        raise ValueError("At least one tile is required")

    def criteria(counts):
        if sum(c > 0 for c in counts) < 2 or not candidates:
            return []

        largest = max(counts)
        scaled = [c / largest for c in counts]
        total = math.fsum(scaled)
        probabilities = [c / total for c in scaled]
        mean = math.fsum(p * x for p, x in zip(probabilities, centres))
        variance = math.fsum(
            p * (x - mean) ** 2 for p, x in zip(probabilities, centres)
        )

        values = []
        for s in candidates:
            p0 = math.fsum(probabilities[:s + 1])
            p1 = math.fsum(probabilities[s + 1:])
            if p0 == 0 or p1 == 0:
                continue
            m0 = math.fsum(
                probabilities[i] * centres[i] for i in range(s + 1)
            ) / p0
            m1 = math.fsum(
                probabilities[i] * centres[i] for i in range(s + 1, bins)
            ) / p1
            eta = p0 * p1 * (m0 - m1) ** 2 / variance
            if not math.isfinite(eta):
                raise ValueError("Non-finite criterion")
            values.append((s, float(eta)))
        return values

    all_counts = []
    tile_bmax = []
    selected = []

    for index, tile in enumerate(tiles):
        counts = [float(c) for c in tile["counts"]]
        if len(counts) != bins:
            raise ValueError("Wrong histogram length")
        if any(not math.isfinite(c) or c < 0 for c in counts):
            raise ValueError("Invalid histogram counts")

        valid = tile["valid_pixels"]
        pixels = tile["tile_pixels"]
        if (
            isinstance(valid, bool)
            or isinstance(pixels, bool)
            or not isinstance(valid, Integral)
            or not isinstance(pixels, Integral)
            or pixels <= 0
            or not 0 <= valid <= pixels
        ):
            raise ValueError("Invalid tile pixel counts")

        all_counts.append(counts)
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
        math.fsum(all_counts[t][b] for t in selected)
        for b in range(bins)
    ]
    values = criteria(pooled)
    if not values:
        raise ValueError("Selected tiles produced no defined pooled split")
    maximum = max(v for _, v in values)
    split, criterion = next(
        (s, value) for s, value in values if value >= maximum - 1e-12
    )
    result.update(
        status="OK",
        split_index=int(split),
        threshold=float(edges[split + 1]),
        criterion=float(criterion),
    )
    return result


def tile_rectangle(ee, cfg, row, col, height, width):
    a, b, c, d, e, f = cfg["window_transform"]
    corners = [
        (a * x + b * y + c, d * x + e * y + f)
        for x in (col, col + width)
        for y in (row, row + height)
    ]
    xs, ys = zip(*corners)
    return ee.Geometry.Rectangle(
        [min(xs), min(ys), max(xs), max(ys)],
        proj=ee.Projection(cfg["crs"]),
        geodesic=False,
    )


def get_info_with_retry(value):
    """Evaluate one aggregation at a time, retrying transient service limits."""
    for attempt in range(6):
        try:
            return value.getInfo()
        except Exception as exc:
            message = str(exc).lower()
            transient = any(
                term in message
                for term in (
                    "too many concurrent aggregations",
                    "429",
                    "rate limit",
                    "quota exceeded",
                    "503",
                    "502",
                    "temporarily unavailable",
                    "internal error",
                )
            )
            if not transient or attempt == 5:
                raise
            delay = min(30, 2 ** (attempt + 1))
            deadline = os.environ.get("FLOODEVAL_DEADLINE")
            if deadline and time.time() + delay >= float(deadline):
                raise
            time.sleep(delay)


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
            or isinstance(count, bool)
            or not isinstance(left, (int, float))
            or not isinstance(count, (int, float))
            or not math.isfinite(left)
            or not math.isfinite(count)
            or count < 0
            or not math.isclose(left, edges[index], rel_tol=0, abs_tol=1e-10)
        ):
            raise ValueError("Invalid fixed histogram row")
        if count != int(count):
            raise ValueError("Nonintegral unweighted histogram count")
        counts.append(int(count))
    return counts


def analyse_date(ee, image, cfg, edges):
    size = int(cfg["tile_size"])
    width, height = int(cfg["width"]), int(cfg["height"])
    if width % size or height % size:
        raise ValueError("Window dimensions must be multiples of tile_size")

    hist_cfg = cfg["histogram"]
    histogram_reducer = (
        ee.Reducer.fixedHistogram(
            hist_cfg["min"], hist_cfg["max"], hist_cfg["bins"], False
        )
        .unweighted()
        .setOutputs(["histogram"])
    )
    count_reducer = ee.Reducer.count().unweighted().setOutputs(["valid"])
    reducer = histogram_reducer.combine(
        reducer2=count_reducer, sharedInputs=True
    )

    tiles = []
    # Each request has exactly one reduceRegion aggregation. The count reducer
    # counts all unmasked VV pixels, independently of the histogram bounds.
    for row in range(0, height, size):
        for col in range(0, width, size):
            geometry = tile_rectangle(ee, cfg, row, col, size, size)
            raw = get_info_with_retry(
                image.reduceRegion(
                    reducer=reducer,
                    geometry=geometry,
                    crs=cfg["crs"],
                    crsTransform=cfg["window_transform"],
                    maxPixels=cfg["max_pixels"],
                    tileScale=cfg["tile_scale"],
                    bestEffort=False,
                )
            )
            if not isinstance(raw, dict):
                raise ValueError("Malformed reduction result")

            valid = raw.get("VV_valid")
            if valid is None:
                valid = 0
            if (
                isinstance(valid, bool)
                or not isinstance(valid, (int, float))
                or not math.isfinite(valid)
                or valid != int(valid)
                or not 0 <= valid <= size * size
            ):
                raise ValueError("Malformed valid-pixel count")

            tiles.append({
                "counts": parse_histogram(raw.get("VV_histogram"), edges),
                "valid_pixels": int(valid),
                "tile_pixels": size * size,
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
    report = {
        "status": answer["status"],
        "tile_valid_pixels": [t["valid_pixels"] for t in tiles],
        "tile_bmax": answer["tile_bmax"],
        "selected_tiles": answer["selected_tiles"],
        "split_index": answer["split_index"],
        "threshold": answer["threshold"],
        "criterion": answer["criterion"],
        "pooled_histogram_counts": pooled,
    }
    if answer["status"] == "OK":
        water = image.lt(answer["threshold"]).rename("water")
    else:
        water = image.multiply(0).updateMask(ee.Image(0)).rename("water")
    return report, water


def main():
    import ee
    import runner_io_s24 as rio

    cfg = json.loads(Path("task.json").read_text(encoding="utf-8"))
    inputs = rio.get_inputs()
    county = inputs["county_mask"]

    hist_cfg = cfg["histogram"]
    bins = int(hist_cfg["bins"])
    lower, upper = hist_cfg["min"], hist_cfg["max"]
    edges = [
        float(lower + i * (upper - lower) / bins)
        for i in range(bins + 1)
    ]

    reports = {}
    waters = {}
    for date in ("pre", "post"):
        image = ee.Image(cfg[date + "_id"]).select("VV").updateMask(county)
        reports[date], waters[date] = analyse_date(ee, image, cfg, edges)

    wc = inputs["jrc_waterclass"]
    obs = inputs["jrc_valid_obs"]
    known_class = (
        wc.eq(1).Or(wc.eq(2)).Or(wc.eq(3)).unmask(0, False)
    )
    class_missing = wc.mask().unmask(0, False).eq(0)
    observed = obs.gt(0).unmask(0, False)
    known = known_class.Or(class_missing.And(observed))
    permanent = wc.eq(3).unmask(0, False)

    both_ok = all(reports[d]["status"] == "OK" for d in ("pre", "post"))
    if both_ok:
        flood = (
            waters["post"]
            .And(waters["pre"].Not())
            .And(permanent.Not())
            .updateMask(known)
            .updateMask(county)
            .rename("flood")
        )
    else:
        flood = (
            ee.Image(0)
            .updateMask(ee.Image(0))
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
        "status": "OK" if both_ok else "NO_BIMODAL_TILE",
        "pre": reports["pre"],
        "post": reports["post"],
        "outputs": outputs,
    }
    Path("result.json").write_text(
        json.dumps(result, allow_nan=False, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
