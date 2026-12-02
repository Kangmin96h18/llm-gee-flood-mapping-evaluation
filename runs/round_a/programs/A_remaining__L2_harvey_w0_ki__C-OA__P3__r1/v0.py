import json
import math
from pathlib import Path


def kittler_split(counts, bin_edges, threshold_range):
    """Return the minimum-error split, with the specified absolute tie rule."""
    counts = [float(value) for value in counts]
    edges = [float(value) for value in bin_edges]
    limits = [float(value) for value in threshold_range]
    n = len(counts)

    if n < 1 or len(edges) != n + 1:
        raise ValueError("Histogram dimensions are invalid")
    if any(not math.isfinite(value) or value < 0 for value in counts):
        raise ValueError("Counts must be finite and nonnegative")
    if any(not math.isfinite(value) for value in edges):
        raise ValueError("Edges must be finite")
    if any(edges[i] >= edges[i + 1] for i in range(n)):
        raise ValueError("Edges must be strictly increasing")
    if (len(limits) != 2 or
            any(not math.isfinite(value) for value in limits) or
            limits[0] > limits[1]):
        raise ValueError("Invalid threshold range")

    no_result = {
        "status": "NO_VALID_SPLIT",
        "split_index": None,
        "threshold": None,
        "criterion": None,
    }

    maximum = max(counts)
    if maximum == 0 or n < 2:
        return no_result

    # Common rescaling leaves shares, means, and variances unchanged.
    weights = [value / maximum for value in counts]
    centres = [edges[i] / 2.0 + edges[i + 1] / 2.0 for i in range(n)]
    candidates = []

    for s in range(n - 1):
        boundary = edges[s + 1]
        if not limits[0] <= boundary <= limits[1]:
            continue

        left = [i for i in range(s + 1) if counts[i] > 0]
        right = [i for i in range(s + 1, n) if counts[i] > 0]

        # This is the required zero-variance rule, independent of rounding.
        if len(left) < 2 or len(right) < 2:
            continue

        w0 = math.fsum(weights[i] for i in left)
        w1 = math.fsum(weights[i] for i in right)
        total = w0 + w1
        p0, p1 = w0 / total, w1 / total

        mean0 = math.fsum((weights[i] / w0) * centres[i] for i in left)
        mean1 = math.fsum((weights[i] / w1) * centres[i] for i in right)
        variance0 = math.fsum(
            (weights[i] / w0) * (centres[i] - mean0) ** 2 for i in left
        )
        variance1 = math.fsum(
            (weights[i] / w1) * (centres[i] - mean1) ** 2 for i in right
        )

        # 2 * ln(sigma) = ln(population variance).
        criterion = (
            1.0
            + p0 * math.log(variance0)
            + p1 * math.log(variance1)
            - 2.0 * (p0 * math.log(p0) + p1 * math.log(p1))
        )
        if not math.isfinite(criterion):
            raise ArithmeticError("Nonfinite Kittler criterion")
        candidates.append((s, criterion))

    if not candidates:
        return no_result

    minimum = min(value for _, value in candidates)
    s, criterion = next(
        (index, value)
        for index, value in candidates
        if value <= minimum + 1e-12
    )
    return {
        "status": "OK",
        "split_index": int(s),
        "threshold": float(edges[s + 1]),
        "criterion": float(criterion),
    }


def histogram_counts(raw, edges):
    """Validate and unpack the fixedHistogram transport."""
    bins = len(edges) - 1
    if raw is None or raw == []:
        return [0] * bins
    if not isinstance(raw, list) or len(raw) != bins:
        raise ValueError("Malformed non-empty histogram")

    counts = []
    for index, row in enumerate(raw):
        if not isinstance(row, (list, tuple)) or len(row) != 2:
            raise ValueError("Malformed histogram row")
        left, count = float(row[0]), float(row[1])
        if not math.isfinite(left) or abs(left - edges[index]) > 1e-12:
            raise ValueError("Unexpected histogram bin edge")
        if not math.isfinite(count) or count < 0:
            raise ValueError("Invalid histogram count")
        counts.append(int(count) if count.is_integer() else count)
    return counts


def main():
    import ee
    import runner_io_s24 as rio

    cfg = json.loads(Path("task.json").read_text(encoding="utf-8"))

    # This helper initializes the configured project before any other EE call.
    inputs = rio.get_inputs()

    county = inputs["county_mask"]
    transform = cfg["window_transform"]
    a, b, c, d, e, f = transform
    width, height = cfg["width"], cfg["height"]

    corners = [
        (a * col + b * row + c, d * col + e * row + f)
        for col, row in ((0, 0), (width, 0), (0, height), (width, height))
    ]
    rectangle = ee.Geometry.Rectangle(
        [
            min(point[0] for point in corners),
            min(point[1] for point in corners),
            max(point[0] for point in corners),
            max(point[1] for point in corners),
        ],
        proj=ee.Projection(cfg["crs"]),
        geodesic=False,
    )
    reduction_args = {
        "geometry": rectangle,
        "crs": cfg["crs"],
        "crsTransform": transform,
        "maxPixels": cfg["max_pixels"],
        "tileScale": cfg["tile_scale"],
        "bestEffort": False,
    }

    histogram = cfg["histogram"]
    lower, upper, bins = (
        histogram["min"], histogram["max"], histogram["bins"]
    )
    if (lower, upper, bins) != (-40, 10, 256):
        raise ValueError("Task histogram does not match the required transport")
    edges = [
        lower + index * (upper - lower) / bins
        for index in range(bins + 1)
    ]

    images = {
        date: ee.Image(cfg[date + "_id"]).select("VV").updateMask(county)
        for date in ("pre", "post")
    }

    dates = {}
    water = {}
    for date in ("pre", "post"):
        reduced = images[date].reduceRegion(
            reducer=ee.Reducer.fixedHistogram(
                lower, upper, bins, False
            ).unweighted(),
            **reduction_args
        ).getInfo()
        if reduced is None:
            raw = None
        elif isinstance(reduced, dict):
            raw = reduced.get("VV")
        else:
            raise ValueError("Malformed reduction result")

        counts = histogram_counts(raw, edges)
        split = kittler_split(counts, edges, cfg["threshold_range"])
        dates[date] = dict(split, histogram_counts=counts)

        if split["status"] == "OK":
            water[date] = images[date].lt(split["threshold"]).rename(date + "_water")
        else:
            water[date] = (
                images[date].lt(0)
                .updateMask(ee.Image.constant(0))
                .rename(date + "_water")
            )

    wc = inputs["jrc_waterclass"]
    observations = inputs["jrc_valid_obs"]

    explicit_known = (
        wc.eq(1).Or(wc.eq(2)).Or(wc.eq(3)).unmask(0, False)
    )
    wc_missing = wc.mask().unmask(0, False).eq(0)
    has_observations = observations.gt(0).unmask(0, False)
    known = explicit_known.Or(wc_missing.And(has_observations))
    permanent = wc.eq(3).unmask(0, False)

    flood = (
        water["post"]
        .And(water["pre"].Not())
        .And(permanent.Not())
        .updateMask(known)
        .updateMask(county)
        .rename("flood")
    )

    outputs = {
        "pre_water": rio.save_raster(water["pre"], "pre_water"),
        "post_water": rio.save_raster(water["post"], "post_water"),
        "flood": rio.save_raster(flood, "flood"),
    }
    if any(receipt.get("status") != "completed" for receipt in outputs.values()):
        raise RuntimeError("An export did not complete")

    result = {
        "task_id": cfg["task_id"],
        "status": (
            "OK"
            if all(dates[date]["status"] == "OK" for date in ("pre", "post"))
            else "NO_VALID_SPLIT"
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
