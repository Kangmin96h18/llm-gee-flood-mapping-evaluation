import json
import math
from pathlib import Path


def kittler_split(counts, bin_edges, threshold_range):
    """Select the minimum-error Kittler split of a weighted histogram."""
    counts = [float(value) for value in counts]
    edges = [float(value) for value in bin_edges]
    limits = [float(value) for value in threshold_range]

    if not counts or len(edges) != len(counts) + 1:
        raise ValueError("Expected B counts and B+1 edges, with B >= 1")
    if any(not math.isfinite(value) or value < 0 for value in counts):
        raise ValueError("Counts must be finite and nonnegative")
    if any(not math.isfinite(value) for value in edges):
        raise ValueError("Edges must be finite")
    if any(left >= right for left, right in zip(edges, edges[1:])):
        raise ValueError("Edges must be strictly increasing")
    if (
        len(limits) != 2
        or any(not math.isfinite(value) for value in limits)
        or limits[0] > limits[1]
    ):
        raise ValueError("Invalid threshold range")

    no_result = {
        "status": "NO_VALID_SPLIT",
        "split_index": None,
        "threshold": None,
        "criterion": None,
    }
    maximum = max(counts)
    if maximum == 0:
        return no_result

    # Scaling all counts by the same constant leaves every statistic unchanged.
    weights = [value / maximum for value in counts]
    total = math.fsum(weights)
    centres = [
        edges[i] / 2.0 + edges[i + 1] / 2.0
        for i in range(len(counts))
    ]

    positive_prefix = [0]
    for value in counts:
        positive_prefix.append(positive_prefix[-1] + int(value > 0))

    candidates = []
    for split in range(len(counts) - 1):
        boundary = edges[split + 1]
        if not limits[0] <= boundary <= limits[1]:
            continue
        if positive_prefix[split + 1] < 2:
            continue
        if positive_prefix[-1] - positive_prefix[split + 1] < 2:
            continue

        w0 = weights[:split + 1]
        w1 = weights[split + 1:]
        x0 = centres[:split + 1]
        x1 = centres[split + 1:]
        n0 = math.fsum(w0)
        n1 = math.fsum(w1)
        if n0 == 0 or n1 == 0:
            continue

        mean0 = math.fsum((w / n0) * x for w, x in zip(w0, x0))
        mean1 = math.fsum((w / n1) * x for w, x in zip(w1, x1))
        variance0 = math.fsum(
            (w / n0) * (x - mean0) ** 2
            for w, x in zip(w0, x0)
        )
        variance1 = math.fsum(
            (w / n1) * (x - mean1) ** 2
            for w, x in zip(w1, x1)
        )
        p0 = n0 / total
        p1 = n1 / total

        # Positive-bin counts above, not a floating-point variance test,
        # determine whether either class has zero variance.
        criterion = (
            1.0
            + p0 * math.log(variance0)
            + p1 * math.log(variance1)
            - 2.0 * (p0 * math.log(p0) + p1 * math.log(p1))
        )
        if not math.isfinite(criterion):
            raise ArithmeticError("Non-finite Kittler criterion")
        candidates.append((split, boundary, criterion))

    if not candidates:
        return no_result

    minimum = min(item[2] for item in candidates)
    for split, boundary, criterion in candidates:
        if criterion <= minimum + 1e-12:
            return {
                "status": "OK",
                "split_index": int(split),
                "threshold": float(boundary),
                "criterion": float(criterion),
            }

    raise RuntimeError("Failed to select a valid candidate")


def parse_histogram(raw, edges):
    """Validate the full fixedHistogram transport, retaining exact counts."""
    bins = len(edges) - 1
    if raw is None or raw == []:
        return [0] * bins
    if not isinstance(raw, (list, tuple)) or len(raw) != bins:
        raise ValueError("Malformed non-empty fixed histogram")

    counts = []
    for index, row in enumerate(raw):
        if not isinstance(row, (list, tuple)) or len(row) != 2:
            raise ValueError("Malformed fixed-histogram row")
        left, count = row
        if isinstance(left, bool) or isinstance(count, bool):
            raise ValueError("Boolean histogram values are invalid")
        if not isinstance(left, (int, float)) or not isinstance(count, (int, float)):
            raise ValueError("Histogram entries must be numeric")
        if not math.isfinite(left) or abs(left - edges[index]) > 1e-12:
            raise ValueError("Unexpected histogram bin boundary")
        if not math.isfinite(count) or count < 0:
            raise ValueError("Invalid histogram count")
        counts.append(int(count) if float(count).is_integer() else float(count))
    return counts


def main():
    import ee
    import runner_io_s24 as rio

    cfg = json.loads(Path("task.json").read_text(encoding="utf-8"))

    # This must precede all Earth Engine calls in this program.
    inputs = rio.get_inputs()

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

    histogram_cfg = cfg["histogram"]
    lower = histogram_cfg["min"]
    upper = histogram_cfg["max"]
    bins = histogram_cfg["bins"]
    if (lower, upper, bins) != (-40, 10, 256):
        raise ValueError("This workflow requires the specified fixed histogram")
    edges = [
        lower + index * (upper - lower) / bins
        for index in range(bins + 1)
    ]
    reducer = ee.Reducer.fixedHistogram(lower, upper, bins, False).unweighted()

    county = inputs["county_mask"]
    dates = {}
    water = {}
    for date in ("pre", "post"):
        vv = ee.Image(cfg[date + "_id"]).select("VV").updateMask(county)
        reduction = vv.reduceRegion(
            reducer=reducer,
            **reduction_args
        ).getInfo()
        if reduction is None:
            raw = None
        elif isinstance(reduction, dict):
            raw = reduction.get("VV")
        else:
            raise ValueError("Malformed histogram reduction result")

        counts = parse_histogram(raw, edges)
        split = kittler_split(counts, edges, cfg["threshold_range"])
        dates[date] = dict(split, histogram_counts=counts)

        if split["status"] == "OK":
            water[date] = vv.lt(split["threshold"]).rename(date + "_water")
        else:
            water[date] = (
                vv.multiply(0)
                .updateMask(ee.Image.constant(0))
                .rename(date + "_water")
            )

    wc = inputs["jrc_waterclass"]
    obs = inputs["jrc_valid_obs"]

    # Fill values and observation availability separately: an explicit zero
    # waterClass must not be confused with an absent waterClass observation.
    wc_filled = wc.unmask(-1, False)
    wc_missing = wc.mask().unmask(0, False).eq(0)
    observed = obs.unmask(0, False).gt(0)
    known = (
        wc_filled.eq(1)
        .Or(wc_filled.eq(2))
        .Or(wc_filled.eq(3))
        .Or(wc_missing.And(observed))
    )
    permanent = wc_filled.eq(3)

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
