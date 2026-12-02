import json
import math
from pathlib import Path


def kittler_split(counts, bin_edges, threshold_range):
    """Compute the minimum-error histogram split without I/O or GEE calls."""
    counts = [float(v) for v in counts]
    edges = [float(v) for v in bin_edges]
    limits = [float(v) for v in threshold_range]
    b = len(counts)

    if b < 1 or len(edges) != b + 1:
        raise ValueError("Inconsistent histogram dimensions")
    if any(not math.isfinite(v) or v < 0 for v in counts):
        raise ValueError("Counts must be finite and nonnegative")
    if any(not math.isfinite(v) for v in edges):
        raise ValueError("Bin edges must be finite")
    if any(edges[i] >= edges[i + 1] for i in range(b)):
        raise ValueError("Bin edges must be strictly increasing")
    if (len(limits) != 2 or
            any(not math.isfinite(v) for v in limits) or
            limits[0] > limits[1]):
        raise ValueError("Invalid threshold range")

    no_result = {
        "status": "NO_VALID_SPLIT",
        "split_index": None,
        "threshold": None,
        "criterion": None,
    }
    if not any(counts):
        return no_result

    # A common rescaling leaves all probabilities and moments unchanged.
    largest = max(counts)
    weights = [v / largest for v in counts]
    total = math.fsum(weights)
    centres = [edges[i] / 2.0 + edges[i + 1] / 2.0 for i in range(b)]
    candidates = []

    def class_statistics(start, stop):
        support = [i for i in range(start, stop) if counts[i] > 0]
        # Enforce the exact positive-bin rule, not a rounded variance test.
        if len(support) < 2:
            return None
        mass = math.fsum(weights[i] for i in support)
        mean = math.fsum((weights[i] / mass) * centres[i] for i in support)
        variance = math.fsum(
            (weights[i] / mass) * (centres[i] - mean) ** 2
            for i in support
        )
        return mass / total, variance

    for s in range(b - 1):
        if not limits[0] <= edges[s + 1] <= limits[1]:
            continue
        first = class_statistics(0, s + 1)
        second = class_statistics(s + 1, b)
        if first is None or second is None:
            continue
        p0, v0 = first
        p1, v1 = second
        # ln(sigma) = 0.5 * ln(population variance).
        criterion = (
            1.0
            + p0 * math.log(v0)
            + p1 * math.log(v1)
            - 2.0 * (p0 * math.log(p0) + p1 * math.log(p1))
        )
        if not math.isfinite(criterion):
            raise ArithmeticError("Nonfinite Kittler criterion")
        candidates.append((s, criterion))

    if not candidates:
        return no_result

    minimum = min(j for _, j in candidates)
    s, criterion = next(
        (s, j) for s, j in candidates if j <= minimum + 1e-12
    )
    return {
        "status": "OK",
        "split_index": int(s),
        "threshold": float(edges[s + 1]),
        "criterion": float(criterion),
    }


def decode_histogram(raw, edges):
    """Validate the fixedHistogram transport and retain every bin."""
    bins = len(edges) - 1
    if raw is None or raw == []:
        return [0] * bins
    if not isinstance(raw, list) or len(raw) != bins:
        raise ValueError("Malformed nonempty fixed histogram")

    counts = []
    for i, row in enumerate(raw):
        if not isinstance(row, (list, tuple)) or len(row) != 2:
            raise ValueError("Malformed histogram row")
        left, value = row
        if (isinstance(left, bool) or isinstance(value, bool) or
                not isinstance(left, (int, float)) or
                not isinstance(value, (int, float))):
            raise ValueError("Histogram entries must be numeric")
        if not math.isfinite(left) or left != edges[i]:
            raise ValueError("Unexpected histogram bin boundary")
        if not math.isfinite(value) or value < 0:
            raise ValueError("Invalid histogram count")
        counts.append(int(value) if float(value).is_integer() else float(value))
    return counts


def main():
    import ee
    import runner_io_s24 as rio

    cfg = json.loads(Path("task.json").read_text(encoding="utf-8"))

    # This must precede all other Earth Engine calls.
    inputs = rio.get_inputs()
    county = inputs["county_mask"]

    transform = cfg["window_transform"]
    width, height = cfg["width"], cfg["height"]
    # The transform is already window-local; parent offsets must not be
    # applied a second time.
    _parent_offsets = cfg["window_offsets_in_parent"]
    a, b, c, d, e, f = transform
    corners = [
        (a * col + b * row + c, d * col + e * row + f)
        for col, row in ((0, 0), (width, 0), (0, height), (width, height))
    ]
    xs, ys = zip(*corners)
    geometry = ee.Geometry.Rectangle(
        [min(xs), min(ys), max(xs), max(ys)],
        proj=ee.Projection(cfg["crs"]),
        geodesic=False,
    )

    hist = cfg["histogram"]
    lower, upper, bins = hist["min"], hist["max"], hist["bins"]
    if (lower, upper, bins) != (-40, 10, 256):
        raise ValueError("This workflow requires the specified fixed histogram")
    edges = [lower + i * (upper - lower) / bins for i in range(bins + 1)]

    reduction_args = {
        "geometry": geometry,
        "crs": cfg["crs"],
        "crsTransform": transform,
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
            reducer=ee.Reducer.fixedHistogram(-40, 10, 256, False).unweighted(),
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
            water[date] = ee.Image.constant(0).updateMask(ee.Image.constant(0))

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
            "OK" if all(dates[d]["status"] == "OK" for d in ("pre", "post"))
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
