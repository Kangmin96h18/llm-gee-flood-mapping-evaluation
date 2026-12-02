import json
import math
from pathlib import Path


def kittler_split(counts, bin_edges, threshold_range):
    """Select the minimum-error histogram split, with the specified tie rule."""
    counts = [float(value) for value in counts]
    edges = [float(value) for value in bin_edges]
    bounds = [float(value) for value in threshold_range]

    if not counts or len(edges) != len(counts) + 1:
        raise ValueError("Expected B counts and B+1 edges, with B >= 1")
    if any(not math.isfinite(value) or value < 0 for value in counts):
        raise ValueError("Counts must be finite and nonnegative")
    if any(not math.isfinite(value) for value in edges):
        raise ValueError("Edges must be finite")
    if any(right <= left for left, right in zip(edges, edges[1:])):
        raise ValueError("Edges must be strictly increasing")
    if len(bounds) != 2 or any(not math.isfinite(value) for value in bounds):
        raise ValueError("Expected two finite threshold bounds")
    lo, hi = bounds
    if lo > hi:
        raise ValueError("Threshold bounds are reversed")

    no_result = {
        "status": "NO_VALID_SPLIT",
        "split_index": None,
        "threshold": None,
        "criterion": None,
    }
    if not any(counts):
        return no_result

    # Scaling the counts preserves all shares and weighted statistics.
    largest = max(counts)
    weights = [value / largest for value in counts]
    total = math.fsum(weights)
    centres = [left / 2.0 + right / 2.0
               for left, right in zip(edges, edges[1:])]
    support = [0]
    for value in counts:
        support.append(support[-1] + int(value > 0))

    def class_statistics(start, end):
        mass = math.fsum(weights[start:end])
        mean = math.fsum(
            (weights[i] / mass) * centres[i] for i in range(start, end)
        )
        variance = math.fsum(
            (weights[i] / mass) * (centres[i] - mean) ** 2
            for i in range(start, end)
        )
        return mass / total, variance

    candidates = []
    number_of_bins = len(counts)
    for split in range(number_of_bins - 1):
        boundary = edges[split + 1]
        if not lo <= boundary <= hi:
            continue

        # A positive variance requires at least two occupied bins per class.
        if support[split + 1] < 2:
            continue
        if support[-1] - support[split + 1] < 2:
            continue

        p0, variance0 = class_statistics(0, split + 1)
        p1, variance1 = class_statistics(split + 1, number_of_bins)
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

    raise AssertionError("No minimum candidate selected")


def histogram_counts(raw, edges):
    """Validate and decode the fixedHistogram transport."""
    bins = len(edges) - 1
    if raw is None or raw == []:
        return [0] * bins
    if not isinstance(raw, list) or len(raw) != bins:
        raise ValueError("Malformed non-empty fixed histogram")

    counts = []
    for index, row in enumerate(raw):
        if not isinstance(row, (list, tuple)) or len(row) != 2:
            raise ValueError("Malformed fixed histogram row")
        left, count = row
        if isinstance(left, bool) or isinstance(count, bool):
            raise ValueError("Boolean histogram value")
        left = float(left)
        count = float(count)
        if not math.isfinite(left) or not math.isclose(
            left, edges[index], rel_tol=0.0, abs_tol=1e-10
        ):
            raise ValueError("Unexpected histogram bin boundary")
        if not math.isfinite(count) or count < 0:
            raise ValueError("Invalid histogram count")
        counts.append(int(count) if count.is_integer() else count)
    return counts


def main():
    import ee
    import runner_io_s24 as rio

    cfg = json.loads(Path("task.json").read_text(encoding="utf-8"))
    inputs = rio.get_inputs()  # Must precede all Earth Engine calls here.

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

    histogram = cfg["histogram"]
    lower = histogram["min"]
    upper = histogram["max"]
    bins = histogram["bins"]
    if (lower, upper, bins) != (-40, 10, 256):
        raise ValueError("Unexpected histogram configuration")
    edges = [lower + i * (upper - lower) / bins for i in range(bins + 1)]

    reduction_arguments = {
        "geometry": rectangle,
        "crs": cfg["crs"],
        "crsTransform": transform,
        "maxPixels": cfg["max_pixels"],
        "tileScale": cfg["tile_scale"],
        "bestEffort": False,
    }

    dates = {}
    water = {}
    for date in ("pre", "post"):
        vv = ee.Image(cfg[date + "_id"]).select("VV").updateMask(county)
        reduction = vv.reduceRegion(
            reducer=ee.Reducer.fixedHistogram(
                lower, upper, bins, False
            ).unweighted(),
            **reduction_arguments
        ).getInfo()
        if reduction is None:
            raw = None
        elif isinstance(reduction, dict):
            raw = reduction.get("VV")
        else:
            raise ValueError("Malformed histogram reduction result")

        counts = histogram_counts(raw, edges)
        selected = kittler_split(counts, edges, cfg["threshold_range"])
        dates[date] = dict(selected, histogram_counts=counts)

        if selected["status"] == "OK":
            water[date] = vv.lt(selected["threshold"])
        else:
            water[date] = vv.multiply(0).updateMask(ee.Image.constant(0))

    wc = inputs["jrc_waterclass"]
    observations = inputs["jrc_valid_obs"]

    explicit_known = wc.eq(1).Or(wc.eq(2)).Or(wc.eq(3)).unmask(0, False)
    wc_missing = wc.mask().unmask(0, False).eq(0)
    observed = observations.gt(0).unmask(0, False)
    known = explicit_known.Or(wc_missing.And(observed))
    permanent = wc.eq(3).unmask(0, False)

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
