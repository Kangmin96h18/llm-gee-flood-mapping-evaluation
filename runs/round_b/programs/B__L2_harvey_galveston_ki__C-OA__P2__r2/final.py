import json
import math
from pathlib import Path


def kittler_split(counts, bin_edges, threshold_range):
    """Return the minimum-error split of a count histogram."""
    counts = [float(value) for value in counts]
    edges = [float(value) for value in bin_edges]
    limits = [float(value) for value in threshold_range]

    n = len(counts)
    if n < 1 or len(edges) != n + 1:
        raise ValueError("Invalid histogram dimensions")
    if any(not math.isfinite(c) or c < 0 for c in counts):
        raise ValueError("Counts must be finite and nonnegative")
    if any(not math.isfinite(e) for e in edges):
        raise ValueError("Bin edges must be finite")
    if any(edges[i] >= edges[i + 1] for i in range(n)):
        raise ValueError("Bin edges must increase strictly")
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
    largest = max(counts)
    if largest == 0 or n < 2:
        return no_result

    # A common count scaling leaves all probabilities and moments unchanged.
    weights = [c / largest for c in counts]
    centres = [edges[i] / 2.0 + edges[i + 1] / 2.0 for i in range(n)]
    total = math.fsum(weights)
    positive_prefix = [0]
    for c in counts:
        positive_prefix.append(positive_prefix[-1] + int(c > 0))

    def moments(start, stop):
        mass = math.fsum(weights[start:stop])
        anchor = centres[next(i for i in range(start, stop) if counts[i] > 0)]
        offset = math.fsum(
            weights[i] * (centres[i] - anchor)
            for i in range(start, stop)
        ) / mass
        variance = math.fsum(
            weights[i] * ((centres[i] - anchor) - offset) ** 2
            for i in range(start, stop)
        ) / mass
        return mass, variance

    candidates = []
    for s in range(n - 1):
        boundary = edges[s + 1]
        if not limits[0] <= boundary <= limits[1]:
            continue

        # Test support size directly, rather than a rounded variance.
        if positive_prefix[s + 1] < 2:
            continue
        if positive_prefix[n] - positive_prefix[s + 1] < 2:
            continue

        m0, variance0 = moments(0, s + 1)
        m1, variance1 = moments(s + 1, n)
        p0, p1 = m0 / total, m1 / total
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

    minimum = min(item[2] for item in candidates)
    for s, boundary, criterion in candidates:
        if criterion <= minimum + 1e-12:
            return {
                "status": "OK",
                "split_index": int(s),
                "threshold": float(boundary),
                "criterion": float(criterion),
            }

    raise RuntimeError("Unable to select a split")


def decode_histogram(raw, edges):
    """Validate the fixedHistogram transport without discarding any bins."""
    n = len(edges) - 1
    if raw is None or raw == []:
        return [0] * n
    if not isinstance(raw, list) or len(raw) != n:
        raise ValueError("Malformed non-empty fixed histogram")

    counts = []
    for i, row in enumerate(raw):
        if not isinstance(row, (list, tuple)) or len(row) != 2:
            raise ValueError("Malformed histogram row")
        left, count = row
        if isinstance(left, bool) or isinstance(count, bool):
            raise ValueError("Boolean histogram value")
        left, count = float(left), float(count)
        if not math.isfinite(left) or abs(left - edges[i]) > 1e-12:
            raise ValueError("Unexpected fixed histogram bin edge")
        if not math.isfinite(count) or count < 0:
            raise ValueError("Invalid histogram count")
        counts.append(int(count) if count.is_integer() else count)
    return counts


def main():
    import ee
    import runner_io_s24 as rio

    cfg = json.loads(Path("task.json").read_text(encoding="utf-8"))

    # This must precede all Earth Engine operations.
    inputs = rio.get_inputs()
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
            min(x for x, y in corners),
            min(y for x, y in corners),
            max(x for x, y in corners),
            max(y for x, y in corners),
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

    histogram = cfg["histogram"]
    lower, upper, bins = histogram["min"], histogram["max"], histogram["bins"]
    if (lower, upper, bins) != (-40, 10, 256):
        raise ValueError("Task requires fixedHistogram(-40, 10, 256, False)")
    edges = [lower + i * (upper - lower) / bins for i in range(bins + 1)]

    dates = {}
    water = {}
    for date in ("pre", "post"):
        vv = ee.Image(cfg[date + "_id"]).select("VV").updateMask(county)
        reduction = vv.reduceRegion(
            reducer=ee.Reducer.fixedHistogram(
                lower, upper, bins, False
            ).unweighted(),
            **reduction_args
        ).getInfo()
        if reduction is None:
            raw = None
        elif isinstance(reduction, dict):
            raw = reduction.get("VV")
        else:
            raise ValueError("Malformed reduction result")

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
    obs = inputs["jrc_valid_obs"]

    explicit_known = wc.eq(1).Or(wc.eq(2)).Or(wc.eq(3)).unmask(0, False)
    missing_class = wc.mask().unmask(0, False).eq(0)
    has_observations = obs.gt(0).unmask(0, False)
    known = explicit_known.Or(missing_class.And(has_observations))
    permanent = wc.eq(3).unmask(0, False)

    # Boolean operations intersect the two independent VV observation masks.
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
