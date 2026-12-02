import json
import math
from pathlib import Path


def kittler_split(counts, bin_edges, threshold_range):
    """Select the minimum-error histogram split without I/O or GEE calls."""
    counts = [float(v) for v in counts]
    edges = [float(v) for v in bin_edges]
    bounds = [float(v) for v in threshold_range]

    if not counts or len(edges) != len(counts) + 1:
        raise ValueError("Expected B counts and B+1 edges, with B >= 1")
    if any(not math.isfinite(v) or v < 0 for v in counts):
        raise ValueError("Counts must be finite and nonnegative")
    if any(not math.isfinite(v) for v in edges):
        raise ValueError("Edges must be finite")
    if any(a >= b for a, b in zip(edges, edges[1:])):
        raise ValueError("Edges must be strictly increasing")
    if (len(bounds) != 2 or
            any(not math.isfinite(v) for v in bounds) or
            bounds[0] > bounds[1]):
        raise ValueError("Invalid threshold range")

    no_result = {
        "status": "NO_VALID_SPLIT",
        "split_index": None,
        "threshold": None,
        "criterion": None,
    }
    largest = max(counts)
    if largest == 0:
        return no_result

    # Scaling all counts by the same factor preserves probabilities and moments.
    weights = [v / largest for v in counts]
    total = math.fsum(weights)
    centres = [a / 2.0 + b / 2.0 for a, b in zip(edges, edges[1:])]
    positive = [i for i, v in enumerate(counts) if v > 0]
    candidates = []

    for s in range(len(counts) - 1):
        boundary = edges[s + 1]
        if not bounds[0] <= boundary <= bounds[1]:
            continue

        left = [i for i in positive if i <= s]
        right = [i for i in positive if i > s]

        # Apply the specified exact degeneracy rule, not a variance epsilon.
        if len(left) < 2 or len(right) < 2:
            continue

        statistics = []
        for indices in (left, right):
            mass = math.fsum(weights[i] for i in indices)
            mean = math.fsum(
                (weights[i] / mass) * centres[i] for i in indices
            )
            variance = math.fsum(
                (weights[i] / mass) * (centres[i] - mean) ** 2
                for i in indices
            )
            statistics.append((mass / total, variance))

        (p0, v0), (p1, v1) = statistics
        criterion = (
            1.0
            + p0 * math.log(v0)
            + p1 * math.log(v1)
            - 2.0 * (p0 * math.log(p0) + p1 * math.log(p1))
        )
        if not math.isfinite(criterion):
            raise ArithmeticError("Non-finite Kittler criterion")
        candidates.append((s, criterion))

    if not candidates:
        return no_result

    minimum = min(value for _, value in candidates)
    split, criterion = next(
        (s, value) for s, value in candidates if value <= minimum + 1e-12
    )
    return {
        "status": "OK",
        "split_index": int(split),
        "threshold": float(edges[split + 1]),
        "criterion": float(criterion),
    }


def decode_histogram(raw, edges):
    bins = len(edges) - 1
    if raw is None:
        return [0] * bins
    if not isinstance(raw, (list, tuple)):
        raise ValueError("Malformed histogram")
    if len(raw) == 0:
        return [0] * bins
    if len(raw) != bins:
        raise ValueError("Unexpected histogram length")

    counts = []
    for i, row in enumerate(raw):
        if not isinstance(row, (list, tuple)) or len(row) != 2:
            raise ValueError("Malformed histogram row")
        left, count = row
        if isinstance(left, bool) or isinstance(count, bool):
            raise ValueError("Boolean histogram entry")
        left, count = float(left), float(count)
        if not math.isfinite(left) or abs(left - edges[i]) > 1e-12:
            raise ValueError("Unexpected histogram bin boundary")
        if not math.isfinite(count) or count < 0:
            raise ValueError("Invalid histogram count")
        counts.append(int(count) if count.is_integer() else count)
    return counts


def main():
    import ee
    import runner_io_s24 as rio

    cfg = json.loads(Path("task.json").read_text(encoding="utf-8"))
    inputs = rio.get_inputs()  # Must precede every other Earth Engine call.

    transform = cfg["window_transform"]
    a, b, c, d, e, f = transform
    width, height = cfg["width"], cfg["height"]
    corners = [
        (a * col + b * row + c, d * col + e * row + f)
        for col, row in ((0, 0), (width, 0), (0, height), (width, height))
    ]
    geometry = ee.Geometry.Rectangle(
        [
            min(x for x, _ in corners),
            min(y for _, y in corners),
            max(x for x, _ in corners),
            max(y for _, y in corners),
        ],
        proj=ee.Projection(cfg["crs"]),
        geodesic=False,
    )
    reduction_args = {
        "geometry": geometry,
        "crs": cfg["crs"],
        "crsTransform": transform,
        "maxPixels": cfg["max_pixels"],
        "tileScale": cfg["tile_scale"],
        "bestEffort": False,
    }

    histogram = cfg["histogram"]
    low = histogram["min"]
    high = histogram["max"]
    bins = histogram["bins"]
    edges = [low + i * (high - low) / bins for i in range(bins + 1)]

    county = inputs["county_mask"]
    dates = {}
    water = {}

    for date in ("pre", "post"):
        vv = ee.Image(cfg[date + "_id"]).select("VV").updateMask(county)
        reduction = vv.reduceRegion(
            reducer=ee.Reducer.fixedHistogram(
                low, high, bins, False
            ).unweighted(),
            **reduction_args
        ).getInfo()
        if reduction is None:
            raw = None
        elif isinstance(reduction, dict):
            raw = reduction.get("VV")
        else:
            raise ValueError("Malformed histogram reduction")

        counts = decode_histogram(raw, edges)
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
    observations = inputs["jrc_valid_obs"]

    wc_valid = wc.mask().unmask(0, False).gt(0)
    known_class = (
        wc.eq(1).Or(wc.eq(2)).Or(wc.eq(3)).unmask(0, False)
    )
    observed = observations.gt(0).unmask(0, False)
    known = known_class.Or(wc_valid.Not().And(observed))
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
