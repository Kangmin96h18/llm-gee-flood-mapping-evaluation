import json
import math
from pathlib import Path


def kittler_split(counts, bin_edges, threshold_range):
    """Select a Kittler split using count-weighted population variances."""
    counts = [float(value) for value in counts]
    edges = [float(value) for value in bin_edges]
    limits = [float(value) for value in threshold_range]

    if not counts or len(edges) != len(counts) + 1:
        raise ValueError("Expected B counts and B+1 bin edges, with B >= 1")
    if any(not math.isfinite(value) or value < 0 for value in counts):
        raise ValueError("Counts must be finite and nonnegative")
    if any(not math.isfinite(value) for value in edges):
        raise ValueError("Bin edges must be finite")
    if any(left >= right for left, right in zip(edges, edges[1:])):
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

    # Scaling all weights by the same value leaves every statistic unchanged.
    weights = [value / largest for value in counts]
    total = math.fsum(weights)
    centres = [
        left * 0.5 + right * 0.5
        for left, right in zip(edges, edges[1:])
    ]

    positive_prefix = [0]
    for value in counts:
        positive_prefix.append(positive_prefix[-1] + int(value > 0))

    def class_statistics(start, stop):
        weight_sum = math.fsum(weights[start:stop])
        mean = math.fsum(
            (weights[i] / weight_sum) * centres[i]
            for i in range(start, stop)
        )
        variance = math.fsum(
            (weights[i] / weight_sum) * (centres[i] - mean) ** 2
            for i in range(start, stop)
        )
        return weight_sum / total, variance

    candidates = []
    size = len(counts)
    for split in range(size - 1):
        threshold = edges[split + 1]
        if not limits[0] <= threshold <= limits[1]:
            continue

        # Determine zero variance by positive-bin support, not rounded moments.
        if positive_prefix[split + 1] < 2:
            continue
        if positive_prefix[size] - positive_prefix[split + 1] < 2:
            continue

        p0, variance0 = class_statistics(0, split + 1)
        p1, variance1 = class_statistics(split + 1, size)
        criterion = (
            1.0
            + p0 * math.log(variance0)
            + p1 * math.log(variance1)
            - 2.0 * (p0 * math.log(p0) + p1 * math.log(p1))
        )
        if not math.isfinite(criterion):
            raise ArithmeticError("Non-finite Kittler criterion")
        candidates.append((split, threshold, criterion))

    if not candidates:
        return no_result

    minimum = min(candidate[2] for candidate in candidates)
    for split, threshold, criterion in candidates:
        if criterion <= minimum + 1e-12:
            return {
                "status": "OK",
                "split_index": int(split),
                "threshold": float(threshold),
                "criterion": float(criterion),
            }

    raise AssertionError("No minimum candidate selected")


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
    for index, row in enumerate(raw):
        if not isinstance(row, (list, tuple)) or len(row) != 2:
            raise ValueError("Malformed histogram row")
        if isinstance(row[0], bool) or isinstance(row[1], bool):
            raise ValueError("Boolean histogram entry")
        lower, count = float(row[0]), float(row[1])
        if not math.isfinite(lower) or not math.isfinite(count) or count < 0:
            raise ValueError("Invalid histogram entry")
        if not math.isclose(lower, edges[index], rel_tol=0, abs_tol=1e-12):
            raise ValueError("Unexpected histogram bin boundary")
        counts.append(int(count) if count.is_integer() else count)
    return counts


def main():
    task = json.loads(Path("task.json").read_text(encoding="utf-8"))

    import runner_io_s24

    inputs = runner_io_s24.get_inputs()

    import ee

    county = inputs["county_mask"]
    waterclass = inputs["jrc_waterclass"]
    valid_obs = inputs["jrc_valid_obs"]

    transform = task["window_transform"]
    a, b, c, d, e, f = transform
    width, height = task["width"], task["height"]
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
        proj=ee.Projection(task["crs"]),
        geodesic=False,
    )

    histogram = task["histogram"]
    minimum = histogram["min"]
    maximum = histogram["max"]
    bins = histogram["bins"]
    edges = [
        minimum + index * (maximum - minimum) / bins
        for index in range(bins + 1)
    ]

    reducer = ee.Reducer.fixedHistogram(
        minimum, maximum, bins, False
    ).unweighted()

    vv_images = {}
    date_results = {}
    water_images = {}

    for date in ("pre", "post"):
        vv = ee.Image(task[date + "_id"]).select("VV").updateMask(county)
        vv_images[date] = vv

        reduced = vv.reduceRegion(
            reducer=reducer,
            geometry=rectangle,
            crs=task["crs"],
            crsTransform=transform,
            maxPixels=task["max_pixels"],
            tileScale=task["tile_scale"],
            bestEffort=False,
        ).getInfo()
        if reduced is None:
            raw_histogram = None
        elif isinstance(reduced, dict):
            raw_histogram = reduced.get("VV")
        else:
            raise ValueError("Malformed reduction result")

        counts = decode_histogram(raw_histogram, edges)
        selected = kittler_split(counts, edges, task["threshold_range"])
        date_results[date] = dict(selected, histogram_counts=counts)

        if selected["status"] == "OK":
            water = vv.lt(selected["threshold"])
        else:
            water = vv.lt(0).updateMask(ee.Image.constant(0))
        water_images[date] = water.rename(date + "_water")

    wc_present = waterclass.mask().unmask(0, False).gt(0)
    wc_values = waterclass.unmask(0, False)
    observations = valid_obs.unmask(0, False)

    known = (
        wc_values.eq(1)
        .Or(wc_values.eq(2))
        .Or(wc_values.eq(3))
        .Or(wc_present.Not().And(observations.gt(0)))
    )
    permanent = wc_values.eq(3)

    both_ok = all(date_results[date]["status"] == "OK" for date in ("pre", "post"))
    if both_ok:
        flood = (
            water_images["post"]
            .And(water_images["pre"].Not())
            .And(permanent.Not())
            .updateMask(known)
            .updateMask(county)
        )
    else:
        flood = (
            vv_images["pre"].lt(0)
            .updateMask(ee.Image.constant(0))
            .updateMask(county)
        )
    flood = flood.rename("flood")

    outputs = {}
    outputs["pre_water"] = runner_io_s24.save_raster(
        water_images["pre"], "pre_water"
    )
    outputs["post_water"] = runner_io_s24.save_raster(
        water_images["post"], "post_water"
    )
    outputs["flood"] = runner_io_s24.save_raster(flood, "flood")

    for receipt in outputs.values():
        if receipt.get("status") != "completed":
            raise RuntimeError("Raster export did not complete")

    result = {
        "task_id": task["task_id"],
        "status": "OK" if both_ok else "NO_VALID_SPLIT",
        "pre": date_results["pre"],
        "post": date_results["post"],
        "outputs": outputs,
    }
    Path("result.json").write_text(
        json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2) + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
