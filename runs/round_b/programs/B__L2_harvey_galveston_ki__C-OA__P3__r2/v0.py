import json
import math
from pathlib import Path


def kittler_split(counts, bin_edges, threshold_range):
    """Select a Kittler minimum-error split from a count histogram."""
    counts = [float(value) for value in counts]
    edges = [float(value) for value in bin_edges]
    limits = [float(value) for value in threshold_range]
    b = len(counts)

    if b < 1 or len(edges) != b + 1:
        raise ValueError("Histogram and bin-edge lengths do not agree")
    if any(not math.isfinite(value) or value < 0 for value in counts):
        raise ValueError("Counts must be finite and nonnegative")
    if any(not math.isfinite(value) for value in edges):
        raise ValueError("Bin edges must be finite")
    if any(edges[i] >= edges[i + 1] for i in range(b)):
        raise ValueError("Bin edges must be strictly increasing")
    if len(limits) != 2 or any(not math.isfinite(value) for value in limits):
        raise ValueError("Threshold range must contain two finite numbers")
    lo, hi = limits
    if lo > hi:
        raise ValueError("Threshold range is reversed")

    no_result = {
        "status": "NO_VALID_SPLIT",
        "split_index": None,
        "threshold": None,
        "criterion": None,
    }
    largest = max(counts)
    if largest == 0 or b < 2:
        return no_result

    # A common normalization leaves every share, mean and variance unchanged.
    weights = [value / largest for value in counts]
    total = math.fsum(weights)
    centres = [edges[i] * 0.5 + edges[i + 1] * 0.5 for i in range(b)]

    positive_prefix = [0]
    for value in counts:
        positive_prefix.append(positive_prefix[-1] + int(value > 0))
    positive_total = positive_prefix[-1]

    def class_statistics(start, stop):
        mass = math.fsum(weights[start:stop])
        # Center the calculation around an actual bin centre to avoid
        # cancellation from large absolute bin coordinates.
        anchor = next(centres[i] for i in range(start, stop) if counts[i] > 0)
        offset_mean = math.fsum(
            weights[i] * (centres[i] - anchor)
            for i in range(start, stop)
        ) / mass
        variance = math.fsum(
            (weights[i] / mass)
            * ((centres[i] - anchor) - offset_mean) ** 2
            for i in range(start, stop)
        )
        return mass / total, variance

    candidates = []
    for s in range(b - 1):
        boundary = edges[s + 1]
        if not lo <= boundary <= hi:
            continue

        # Apply the specified positive-bin rule directly.
        n0 = positive_prefix[s + 1]
        n1 = positive_total - n0
        if n0 < 2 or n1 < 2:
            continue

        p0, variance0 = class_statistics(0, s + 1)
        p1, variance1 = class_statistics(s + 1, b)
        criterion = (
            1.0
            + p0 * math.log(variance0)
            + p1 * math.log(variance1)
            - 2.0 * (p0 * math.log(p0) + p1 * math.log(p1))
        )
        if not math.isfinite(criterion):
            raise ArithmeticError("Non-finite Kittler criterion")
        candidates.append((s, criterion))

    if not candidates:
        return no_result

    minimum = min(value for _, value in candidates)
    for s, value in candidates:
        if value <= minimum + 1e-12:
            return {
                "status": "OK",
                "split_index": int(s),
                "threshold": float(edges[s + 1]),
                "criterion": float(value),
            }

    raise AssertionError("A minimum criterion must have a selected split")


def parse_histogram(raw, edges):
    """Validate the fixedHistogram transport without truncating counts."""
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
            raise ValueError("Boolean histogram entry")
        left = float(left)
        count = float(count)
        if not math.isfinite(left) or abs(left - edges[i]) > 1e-12:
            raise ValueError("Unexpected fixed histogram bin boundary")
        if not math.isfinite(count) or count < 0:
            raise ValueError("Invalid histogram count")
        counts.append(int(count) if count.is_integer() else count)
    return counts


def window_rectangle(cfg, ee):
    a, b, c, d, e, f = cfg["window_transform"]
    width, height = cfg["width"], cfg["height"]
    corners = [
        (a * col + b * row + c, d * col + e * row + f)
        for col, row in ((0, 0), (width, 0), (0, height), (width, height))
    ]
    xs, ys = zip(*corners)
    return ee.Geometry.Rectangle(
        [min(xs), min(ys), max(xs), max(ys)],
        proj=ee.Projection(cfg["crs"]),
        geodesic=False,
    )


def main():
    import ee
    import runner_io_s24 as rio

    cfg = json.loads(Path("task.json").read_text(encoding="utf-8"))
    inputs = rio.get_inputs()  # Must precede every Earth Engine call here.

    histogram = cfg["histogram"]
    lower = histogram["min"]
    upper = histogram["max"]
    bins = histogram["bins"]
    if (lower, upper, bins) != (-40, 10, 256):
        raise ValueError("This task requires the specified 256-bin histogram")
    edges = [lower + i * (upper - lower) / bins for i in range(bins + 1)]

    geometry = window_rectangle(cfg, ee)
    reduction_args = {
        "geometry": geometry,
        "crs": cfg["crs"],
        "crsTransform": cfg["window_transform"],
        "maxPixels": cfg["max_pixels"],
        "tileScale": cfg["tile_scale"],
        "bestEffort": False,
    }
    reducer = ee.Reducer.fixedHistogram(lower, upper, bins, False).unweighted()
    county = inputs["county_mask"]

    dates = {}
    water = {}
    for date in ("pre", "post"):
        image = ee.Image(cfg[date + "_id"]).select("VV").updateMask(county)
        reduction = image.reduceRegion(
            reducer=reducer, **reduction_args
        ).getInfo()
        raw = None if reduction is None else reduction.get("VV")
        counts = parse_histogram(raw, edges)

        split = kittler_split(counts, edges, cfg["threshold_range"])
        dates[date] = dict(split, histogram_counts=counts)
        if split["status"] == "OK":
            water[date] = image.lt(split["threshold"])
        else:
            water[date] = image.multiply(0).updateMask(ee.Image.constant(0))

    wc = inputs["jrc_waterclass"]
    obs = inputs["jrc_valid_obs"]

    # Fill values and observation masks independently: explicit class 0 is
    # unknown even when valid_obs is positive.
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
    )

    outputs = {}
    for name, image in (
        ("pre_water", water["pre"]),
        ("post_water", water["post"]),
        ("flood", flood),
    ):
        receipt = rio.save_raster(image, name)
        if not isinstance(receipt, dict) or receipt.get("status") != "completed":
            raise RuntimeError("Export did not complete: " + name)
        outputs[name] = receipt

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
