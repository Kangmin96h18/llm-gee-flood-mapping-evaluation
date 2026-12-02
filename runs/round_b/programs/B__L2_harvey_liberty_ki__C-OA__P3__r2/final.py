import json
import math
from pathlib import Path


def kittler_split(counts, bin_edges, threshold_range):
    """Return the minimum-error split of a count histogram, without I/O."""
    counts = [float(v) for v in counts]
    edges = [float(v) for v in bin_edges]
    limits = [float(v) for v in threshold_range]

    b = len(counts)
    if b < 1 or len(edges) != b + 1:
        raise ValueError("Incompatible histogram dimensions")
    if any(not math.isfinite(v) or v < 0 for v in counts):
        raise ValueError("Counts must be finite and nonnegative")
    if any(not math.isfinite(v) for v in edges):
        raise ValueError("Bin edges must be finite")
    if any(edges[i] >= edges[i + 1] for i in range(b)):
        raise ValueError("Bin edges must be strictly increasing")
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
    if maximum == 0 or b < 2:
        return no_result

    # A common count rescaling changes neither shares nor class statistics.
    weights = [v / maximum for v in counts]
    total = math.fsum(weights)
    centres = [edges[i] * 0.5 + edges[i + 1] * 0.5 for i in range(b)]
    positive = [v > 0 for v in counts]

    def class_statistics(start, stop):
        indices = [i for i in range(start, stop) if positive[i]]
        # Apply the specified degeneracy rule directly, rather than examining
        # cancellation-prone raw second moments.
        if len(indices) < 2:
            return None
        mass = math.fsum(weights[i] for i in indices)
        origin = centres[indices[0]]
        mean_offset = math.fsum(
            (weights[i] / mass) * (centres[i] - origin) for i in indices
        )
        variance = math.fsum(
            (weights[i] / mass)
            * ((centres[i] - origin) - mean_offset) ** 2
            for i in indices
        )
        return mass / total, variance

    candidates = []
    lo, hi = limits
    for s in range(b - 1):
        if not lo <= edges[s + 1] <= hi:
            continue
        left = class_statistics(0, s + 1)
        right = class_statistics(s + 1, b)
        if left is None or right is None:
            continue

        p0, v0 = left
        p1, v1 = right
        # log(variance) equals twice log(population standard deviation).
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
    selected, criterion = next(
        (s, value) for s, value in candidates if value <= minimum + 1e-12
    )
    return {
        "status": "OK",
        "split_index": int(selected),
        "threshold": float(edges[selected + 1]),
        "criterion": float(criterion),
    }


def window_rectangle(cfg, ee):
    a, b, c, d, e, f = cfg["window_transform"]
    width, height = cfg["width"], cfg["height"]
    # The transform is already window-relative; parent offsets must not be
    # applied a second time.
    corners = [
        (a * col + b * row + c, d * col + e * row + f)
        for col, row in ((0, 0), (width, 0), (0, height), (width, height))
    ]
    xs = [point[0] for point in corners]
    ys = [point[1] for point in corners]
    return ee.Geometry.Rectangle(
        [min(xs), min(ys), max(xs), max(ys)],
        proj=ee.Projection(cfg["crs"]),
        geodesic=False,
    )


def decode_histogram(raw, edges):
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
        if (
            isinstance(left, bool)
            or isinstance(count, bool)
            or not isinstance(left, (int, float))
            or not isinstance(count, (int, float))
        ):
            raise ValueError("Non-numeric histogram entry")
        if not math.isfinite(left) or left != edges[i]:
            raise ValueError("Unexpected histogram bin boundary")
        if not math.isfinite(count) or count < 0:
            raise ValueError("Invalid histogram count")
        counts.append(int(count) if float(count).is_integer() else float(count))
    return counts


def main():
    import ee
    import runner_io_s24 as rio

    cfg = json.loads(Path("task.json").read_text(encoding="utf-8"))

    # This is deliberately the first Earth Engine operation in this program.
    inputs = rio.get_inputs()
    county = inputs["county_mask"]

    hist_cfg = cfg["histogram"]
    hist_min = hist_cfg["min"]
    hist_max = hist_cfg["max"]
    bins = hist_cfg["bins"]
    if (hist_min, hist_max, bins) != (-40, 10, 256):
        raise ValueError("Task histogram does not match the required transport")
    edges = [
        hist_min + i * (hist_max - hist_min) / bins
        for i in range(bins + 1)
    ]

    geometry = window_rectangle(cfg, ee)
    reduction_args = {
        "geometry": geometry,
        "crs": cfg["crs"],
        "crsTransform": cfg["window_transform"],
        "maxPixels": cfg["max_pixels"],
        "tileScale": cfg["tile_scale"],
        "bestEffort": False,
    }

    images = {
        date: ee.Image(cfg[date + "_id"]).select("VV").updateMask(county)
        for date in ("pre", "post")
    }

    dates = {}
    water = {}
    for date in ("pre", "post"):
        reduced = images[date].reduceRegion(
            reducer=ee.Reducer.fixedHistogram(
                hist_min, hist_max, bins, False
            ).unweighted(),
            **reduction_args
        ).getInfo()

        if reduced is None:
            raw = None
        elif isinstance(reduced, dict):
            raw = reduced.get("VV")
        else:
            raise ValueError("Malformed histogram reduction result")

        counts = decode_histogram(raw, edges)
        split = kittler_split(counts, edges, cfg["threshold_range"])
        dates[date] = dict(split, histogram_counts=counts)

        if split["status"] == "OK":
            water[date] = images[date].lt(split["threshold"])
        else:
            water[date] = images[date].lt(0).updateMask(ee.Image(0))

    wc = inputs["jrc_waterclass"]
    obs = inputs["jrc_valid_obs"]

    # Fill only after preserving whether waterClass itself was observed.
    wc_value = wc.unmask(-1, False)
    wc_missing = wc.mask().unmask(0, False).eq(0)
    observed = obs.unmask(0, False).gt(0)
    known = (
        wc_value.eq(1)
        .Or(wc_value.eq(2))
        .Or(wc_value.eq(3))
        .Or(wc_missing.And(observed))
    )
    permanent = wc_value.eq(3)

    # Binary operations retain the intersection of the two independent VV
    # observation masks, including an empty mask for a no-result date.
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
        receipt = rio.save_raster(image.rename(name), name)
        if not isinstance(receipt, dict) or receipt.get("status") != "completed":
            raise RuntimeError("Raster export did not complete: " + name)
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
