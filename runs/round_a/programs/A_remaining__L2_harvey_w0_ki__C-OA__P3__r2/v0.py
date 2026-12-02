import json
import math
from pathlib import Path


def kittler_split(counts, bin_edges, threshold_range):
    """Select the minimum-error histogram split without external side effects."""
    counts = [float(value) for value in counts]
    edges = [float(value) for value in bin_edges]
    limits = [float(value) for value in threshold_range]

    if not counts or len(edges) != len(counts) + 1:
        raise ValueError("Expected B counts and B+1 bin edges, with B >= 1")
    if any(not math.isfinite(value) or value < 0 for value in counts):
        raise ValueError("Counts must be finite and nonnegative")
    if any(not math.isfinite(value) for value in edges):
        raise ValueError("Bin edges must be finite")
    if any(edges[i] >= edges[i + 1] for i in range(len(counts))):
        raise ValueError("Bin edges must be strictly increasing")
    if len(limits) != 2 or any(not math.isfinite(value) for value in limits):
        raise ValueError("Expected two finite threshold limits")
    lo, hi = limits
    if lo > hi:
        raise ValueError("Threshold limits must be increasing")

    no_result = {
        "status": "NO_VALID_SPLIT",
        "split_index": None,
        "threshold": None,
        "criterion": None,
    }
    largest = max(counts)
    if largest == 0:
        return no_result

    # Scaling weights leaves all class statistics and the objective unchanged.
    weights = [value / largest for value in counts]
    centres = [
        edges[i] * 0.5 + edges[i + 1] * 0.5
        for i in range(len(counts))
    ]
    total = math.fsum(weights)
    candidates = []

    def class_statistics(start, stop):
        positive = [i for i in range(start, stop) if counts[i] > 0]
        # Test degeneracy by occupied-bin count, not rounded variance.
        if len(positive) < 2:
            return None
        mass = math.fsum(weights[i] for i in positive)
        origin = centres[positive[0]]
        offset = math.fsum(
            weights[i] * (centres[i] - origin) for i in positive
        ) / mass
        variance = math.fsum(
            weights[i] * ((centres[i] - origin) - offset) ** 2
            for i in positive
        ) / mass
        return mass / total, variance

    for s in range(len(counts) - 1):
        boundary = edges[s + 1]
        if not lo <= boundary <= hi:
            continue
        left = class_statistics(0, s + 1)
        right = class_statistics(s + 1, len(counts))
        if left is None or right is None:
            continue

        p0, variance0 = left
        p1, variance1 = right
        # 2 * ln(sigma) equals ln(population variance).
        criterion = (
            1.0
            + p0 * math.log(variance0)
            + p1 * math.log(variance1)
            - 2.0 * (p0 * math.log(p0) + p1 * math.log(p1))
        )
        if not math.isfinite(criterion):
            raise ArithmeticError("Non-finite Kittler criterion")
        candidates.append((s, boundary, criterion))

    if not candidates:
        return no_result

    minimum = min(candidate[2] for candidate in candidates)
    for s, boundary, criterion in candidates:
        if criterion <= minimum + 1e-12:
            return {
                "status": "OK",
                "split_index": int(s),
                "threshold": float(boundary),
                "criterion": float(criterion),
            }

    raise AssertionError("No minimum selected")


def histogram_counts(raw, edges):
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
        if isinstance(left, bool) or isinstance(count, bool):
            raise ValueError("Boolean histogram entries are invalid")
        left = float(left)
        count = float(count)
        if not math.isfinite(left) or left != edges[i]:
            raise ValueError("Unexpected histogram bin boundary")
        if not math.isfinite(count) or count < 0:
            raise ValueError("Invalid histogram count")
        counts.append(int(count) if count.is_integer() else count)
    return counts


def main():
    cfg = json.loads(Path("task.json").read_text(encoding="utf-8"))

    import runner_io_s24 as rio

    # This helper initializes the configured project before any other EE call.
    inputs = rio.get_inputs()
    import ee

    histogram = cfg["histogram"]
    lower = histogram["min"]
    upper = histogram["max"]
    bins = histogram["bins"]
    if (lower, upper, bins) != (-40, 10, 256):
        raise ValueError("Unexpected fixed-histogram configuration")
    edges = [lower + i * (upper - lower) / bins for i in range(bins + 1)]

    a, b, c, d, e, f = cfg["window_transform"]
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
        "crsTransform": cfg["window_transform"],
        "maxPixels": cfg["max_pixels"],
        "tileScale": cfg["tile_scale"],
        "bestEffort": False,
    }

    county = inputs["county_mask"]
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
            raise ValueError("Unexpected histogram reduction result")

        counts = histogram_counts(raw, edges)
        split = kittler_split(counts, edges, cfg["threshold_range"])
        dates[date] = dict(split, histogram_counts=counts)

        if split["status"] == "OK":
            water[date] = images[date].lt(split["threshold"]).rename(date + "_water")
        else:
            water[date] = (
                ee.Image.constant(0)
                .updateMask(ee.Image.constant(0))
                .rename(date + "_water")
            )

    wc = inputs["jrc_waterclass"]
    obs = inputs["jrc_valid_obs"]
    explicit_known = wc.eq(1).Or(wc.eq(2)).Or(wc.eq(3)).unmask(0, False)
    wc_missing = wc.mask().unmask(0, False).eq(0)
    observed = obs.gt(0).unmask(0, False)
    known = explicit_known.Or(wc_missing.And(observed))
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
