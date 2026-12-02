import json
import math
from pathlib import Path


def kittler_split(counts, bin_edges, threshold_range):
    """Find the minimum-error histogram split without performing any I/O."""
    counts = [float(value) for value in counts]
    edges = [float(value) for value in bin_edges]
    limits = [float(value) for value in threshold_range]

    if not counts or len(edges) != len(counts) + 1:
        raise ValueError("Expected B counts and B+1 edges, with B >= 1")
    if any(not math.isfinite(v) or v < 0 for v in counts):
        raise ValueError("Counts must be finite and nonnegative")
    if any(not math.isfinite(v) for v in edges):
        raise ValueError("Edges must be finite")
    if any(a >= b for a, b in zip(edges, edges[1:])):
        raise ValueError("Edges must be strictly increasing")
    if (
        len(limits) != 2
        or any(not math.isfinite(v) for v in limits)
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

    weights = [v / maximum for v in counts]
    total = math.fsum(weights)
    centers = [a / 2.0 + b / 2.0 for a, b in zip(edges, edges[1:])]
    positive_prefix = [0]
    for value in counts:
        positive_prefix.append(positive_prefix[-1] + int(value > 0))

    candidates = []
    for split in range(len(counts) - 1):
        boundary = edges[split + 1]
        if not limits[0] <= boundary <= limits[1]:
            continue
        if (
            positive_prefix[split + 1] < 2
            or positive_prefix[-1] - positive_prefix[split + 1] < 2
        ):
            continue

        class_statistics = []
        for start, stop in ((0, split + 1), (split + 1, len(counts))):
            mass = math.fsum(weights[start:stop])
            share = mass / total
            mean = math.fsum(
                weights[i] * centers[i] for i in range(start, stop)
            ) / mass
            variance = math.fsum(
                weights[i] * (centers[i] - mean) ** 2
                for i in range(start, stop)
            ) / mass
            class_statistics.append((share, math.log(math.sqrt(variance))))

        p0, log_sigma0 = class_statistics[0]
        p1, log_sigma1 = class_statistics[1]
        criterion = (
            1.0
            + 2.0 * (p0 * log_sigma0 + p1 * log_sigma1)
            - 2.0 * (p0 * math.log(p0) + p1 * math.log(p1))
        )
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


def decode_histogram(raw, edges):
    """Validate fixedHistogram transport, retaining every supplied count."""
    bins = len(edges) - 1
    if raw is None or raw == []:
        return [0] * bins
    if not isinstance(raw, list) or len(raw) != bins:
        raise ValueError("Malformed nonempty fixed histogram")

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
        if not math.isfinite(left) or not math.isclose(
            left, edges[index], rel_tol=0.0, abs_tol=1e-12
        ):
            raise ValueError("Unexpected histogram bin boundary")
        if not math.isfinite(count) or count < 0:
            raise ValueError("Invalid histogram count")
        counts.append(int(count) if float(count).is_integer() else float(count))
    return counts


def main():
    task = json.loads(Path("task.json").read_text(encoding="utf-8"))

    import runner_io_s24

    inputs = runner_io_s24.get_inputs()

    import ee

    county = inputs["county_mask"]
    pre_vv = ee.Image(task["pre_id"]).select("VV")
    post_vv = ee.Image(task["post_id"]).select("VV")

    transform = task["window_transform"]
    a, b, c, d, e, f = transform
    width = task["width"]
    height = task["height"]
    corners = [
        (a * col + b * row + c, d * col + e * row + f)
        for col, row in ((0, 0), (width, 0), (0, height), (width, height))
    ]
    rectangle = ee.Geometry.Rectangle(
        [
            min(p[0] for p in corners),
            min(p[1] for p in corners),
            max(p[0] for p in corners),
            max(p[1] for p in corners),
        ],
        proj=ee.Projection(task["crs"]),
        geodesic=False,
    )

    histogram = task["histogram"]
    low = histogram["min"]
    high = histogram["max"]
    bins = histogram["bins"]
    edges = [low + i * ((high - low) / bins) for i in range(bins + 1)]

    def analyze(vv):
        reduced = vv.updateMask(county).reduceRegion(
            reducer=ee.Reducer.fixedHistogram(low, high, bins, False).unweighted(),
            geometry=rectangle,
            crs=task["crs"],
            crsTransform=transform,
            maxPixels=task["max_pixels"],
            tileScale=task["tile_scale"],
            bestEffort=False,
        ).getInfo()
        if reduced is None:
            raw = None
        elif isinstance(reduced, dict):
            raw = reduced.get("VV")
        else:
            raise ValueError("Malformed histogram reduction")
        counts = decode_histogram(raw, edges)
        result = kittler_split(counts, edges, task["threshold_range"])
        return dict(result, histogram_counts=counts)

    pre = analyze(pre_vv)
    post = analyze(post_vv)

    def water_image(vv, result, name):
        if result["status"] == "OK":
            return vv.lt(result["threshold"]).updateMask(county).rename(name)
        return (
            vv.lt(0)
            .updateMask(county)
            .updateMask(ee.Image.constant(0))
            .rename(name)
        )

    pre_water = water_image(pre_vv, pre, "pre_water")
    post_water = water_image(post_vv, post, "post_water")

    waterclass = inputs["jrc_waterclass"]
    wc_present = waterclass.mask().unmask(0, False).gt(0)
    wc = waterclass.unmask(0, False)
    observed = inputs["jrc_valid_obs"].unmask(0, False).gt(0)
    known = (
        wc.eq(1)
        .Or(wc.eq(2))
        .Or(wc.eq(3))
        .Or(wc_present.Not().And(observed))
    )
    permanent = wc.eq(3)

    flood = (
        post_water.And(pre_water.Not())
        .And(permanent.Not())
        .updateMask(known)
        .updateMask(county)
        .rename("flood")
    )

    outputs = {}
    for name, image in (
        ("pre_water", pre_water),
        ("post_water", post_water),
        ("flood", flood),
    ):
        outputs[name] = runner_io_s24.save_raster(image, name)

    result = {
        "task_id": task["task_id"],
        "status": (
            "OK"
            if pre["status"] == "OK" and post["status"] == "OK"
            else "NO_VALID_SPLIT"
        ),
        "pre": pre,
        "post": post,
        "outputs": outputs,
    }
    Path("result.json").write_text(
        json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2) + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
