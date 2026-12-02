import json
import math
from pathlib import Path


def kittler_split(counts, bin_edges, threshold_range):
    """Select the minimum-error Kittler split of a weighted histogram."""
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
    largest = max(counts)
    if largest == 0:
        return no_result

    # A common weight rescaling leaves every class statistic unchanged.
    weights = [value / largest for value in counts]
    centres = [
        edges[i] * 0.5 + edges[i + 1] * 0.5
        for i in range(len(counts))
    ]
    total = math.fsum(weights)

    def class_statistics(start, stop):
        positive = [i for i in range(start, stop) if counts[i] > 0]
        # Determine variance degeneracy from the occupied bins, not from
        # a cancellation-prone floating-point variance calculation.
        if len(positive) < 2:
            return None
        mass = math.fsum(weights[i] for i in positive)
        mean = math.fsum(
            (weights[i] / mass) * centres[i] for i in positive
        )
        variance = math.fsum(
            (weights[i] / mass) * (centres[i] - mean) ** 2
            for i in positive
        )
        return mass / total, variance

    candidates = []
    for split in range(len(counts) - 1):
        boundary = edges[split + 1]
        if not limits[0] <= boundary <= limits[1]:
            continue
        left = class_statistics(0, split + 1)
        right = class_statistics(split + 1, len(counts))
        if left is None or right is None:
            continue

        p0, variance0 = left
        p1, variance1 = right
        criterion = (
            1.0
            + p0 * math.log(variance0)
            + p1 * math.log(variance1)
            - 2.0 * (p0 * math.log(p0) + p1 * math.log(p1))
        )
        if not math.isfinite(criterion):
            raise ArithmeticError("Nonfinite Kittler criterion")
        candidates.append((split, boundary, criterion))

    if not candidates:
        return no_result

    minimum = min(item[2] for item in candidates)
    split, boundary, criterion = next(
        item for item in candidates if item[2] <= minimum + 1e-12
    )
    return {
        "status": "OK",
        "split_index": int(split),
        "threshold": float(boundary),
        "criterion": float(criterion),
    }


def histogram_counts(raw, edges):
    """Validate and decode a noncumulative fixedHistogram reduction."""
    bins = len(edges) - 1
    if raw is None or raw == []:
        return [0] * bins
    if not isinstance(raw, list) or len(raw) != bins:
        raise ValueError("Malformed non-empty fixed histogram")

    counts = []
    for index, row in enumerate(raw):
        if not isinstance(row, (list, tuple)) or len(row) != 2:
            raise ValueError("Malformed histogram row")
        left, count = row
        if (
            isinstance(left, bool)
            or isinstance(count, bool)
            or not isinstance(left, (int, float))
            or not isinstance(count, (int, float))
        ):
            raise ValueError("Histogram entries must be numeric")
        left, count = float(left), float(count)
        if (
            not math.isfinite(left)
            or not math.isfinite(count)
            or count < 0
            or not math.isclose(left, edges[index], rel_tol=0, abs_tol=1e-12)
        ):
            raise ValueError("Invalid histogram edge or count")
        counts.append(int(count) if count.is_integer() else count)
    return counts


def main():
    import ee
    import runner_io_s24 as rio

    cfg = json.loads(Path("task.json").read_text(encoding="utf-8"))

    # This initializes Earth Engine before any Earth Engine operations here.
    inputs = rio.get_inputs()

    histogram = cfg["histogram"]
    minimum = histogram["min"]
    maximum = histogram["max"]
    bins = histogram["bins"]
    if (minimum, maximum, bins) != (-40, 10, 256):
        raise ValueError("This workflow requires fixedHistogram(-40,10,256)")
    edges = [
        minimum + i * (maximum - minimum) / bins
        for i in range(bins + 1)
    ]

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
    dates = {}
    water = {}
    for date in ("pre", "post"):
        vv = ee.Image(cfg[date + "_id"]).select("VV").updateMask(county)
        reduction = vv.reduceRegion(
            reducer=ee.Reducer.fixedHistogram(
                -40, 10, 256, False
            ).unweighted(),
            **reduction_args
        ).getInfo()
        if reduction is None:
            raw = None
        elif isinstance(reduction, dict):
            raw = reduction.get("VV")
        else:
            raise ValueError("Malformed reduction result")

        counts = histogram_counts(raw, edges)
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

    explicit_known = (
        wc.eq(1).Or(wc.eq(2)).Or(wc.eq(3)).unmask(0, False)
    )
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

    outputs = {
        "pre_water": rio.save_raster(water["pre"], "pre_water"),
        "post_water": rio.save_raster(water["post"], "post_water"),
        "flood": rio.save_raster(flood, "flood"),
    }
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
