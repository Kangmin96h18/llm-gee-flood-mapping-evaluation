import json
import math
from pathlib import Path


def kittler_split(counts, bin_edges, threshold_range):
    """Return the minimum-error split of a count histogram."""
    counts = [float(v) for v in counts]
    edges = [float(v) for v in bin_edges]
    limits = [float(v) for v in threshold_range]

    if not counts or len(edges) != len(counts) + 1:
        raise ValueError("Expected B counts and B+1 edges, with B >= 1")
    if any(not math.isfinite(v) or v < 0 for v in counts):
        raise ValueError("Counts must be finite and nonnegative")
    if any(not math.isfinite(v) for v in edges):
        raise ValueError("Edges must be finite")
    if any(a >= b for a, b in zip(edges, edges[1:])):
        raise ValueError("Edges must be strictly increasing")
    if len(limits) != 2 or any(not math.isfinite(v) for v in limits):
        raise ValueError("Expected two finite threshold limits")
    lo, hi = limits
    if lo > hi:
        raise ValueError("Threshold limits are reversed")

    no_result = {
        "status": "NO_VALID_SPLIT",
        "split_index": None,
        "threshold": None,
        "criterion": None,
    }
    maximum = max(counts)
    if maximum == 0 or len(counts) < 2:
        return no_result

    # Rescaling all counts equally leaves every class statistic unchanged.
    weights = [v / maximum for v in counts]
    total = math.fsum(weights)
    centers = [a / 2.0 + b / 2.0 for a, b in zip(edges, edges[1:])]
    candidates = []

    for s in range(len(counts) - 1):
        if not lo <= edges[s + 1] <= hi:
            continue

        left = [i for i in range(s + 1) if counts[i] > 0]
        right = [i for i in range(s + 1, len(counts)) if counts[i] > 0]

        # The specified zero-variance rule is based on occupied bins.
        if len(left) < 2 or len(right) < 2:
            continue

        terms = []
        for indices in (left, right):
            mass = math.fsum(weights[i] for i in indices)
            probabilities = [weights[i] / mass for i in indices]
            mean = math.fsum(
                p * centers[i] for p, i in zip(probabilities, indices)
            )
            variance = math.fsum(
                p * (centers[i] - mean) ** 2
                for p, i in zip(probabilities, indices)
            )
            share = mass / total
            terms.append((share, variance))

        p0, v0 = terms[0]
        p1, v1 = terms[1]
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
    s, criterion = next(
        (s, value) for s, value in candidates if value <= minimum + 1e-12
    )
    return {
        "status": "OK",
        "split_index": int(s),
        "threshold": float(edges[s + 1]),
        "criterion": float(criterion),
    }


def parse_histogram(raw, edges):
    """Validate the fixedHistogram transport without dropping zero bins."""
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
            raise ValueError("Boolean histogram entry")
        left = float(left)
        count = float(count)
        if not math.isfinite(left) or not math.isclose(
            left, edges[i], rel_tol=0.0, abs_tol=1e-12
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

    # This initializes the configured project before any other EE operation.
    inputs = rio.get_inputs()

    transform = cfg["window_transform"]
    a, b, c, d, e, f = transform
    width, height = cfg["width"], cfg["height"]
    # Offsets describe the location in the parent; the window affine already
    # includes that displacement and must not have it applied a second time.
    offsets = cfg["window_offsets_in_parent"]
    if not isinstance(offsets["row"], int) or not isinstance(offsets["col"], int):
        raise ValueError("Invalid parent offsets")

    corners = [
        (a * col + b * row + c, d * col + e * row + f)
        for col, row in ((0, 0), (width, 0), (0, height), (width, height))
    ]
    xs, ys = zip(*corners)
    region = ee.Geometry.Rectangle(
        [min(xs), min(ys), max(xs), max(ys)],
        proj=ee.Projection(cfg["crs"]),
        geodesic=False,
    )

    hist = cfg["histogram"]
    lower, upper, bins = hist["min"], hist["max"], hist["bins"]
    if (lower, upper, bins) != (-40, 10, 256):
        raise ValueError("Unexpected fixed histogram configuration")
    edges = [lower + i * (upper - lower) / bins for i in range(bins + 1)]
    reducer = ee.Reducer.fixedHistogram(lower, upper, bins, False).unweighted()
    reduction_args = {
        "geometry": region,
        "crs": cfg["crs"],
        "crsTransform": transform,
        "maxPixels": cfg["max_pixels"],
        "tileScale": cfg["tile_scale"],
        "bestEffort": False,
    }

    county = inputs["county_mask"]
    dates = {}
    waters = {}

    for date in ("pre", "post"):
        vv = ee.Image(cfg[date + "_id"]).select("VV").updateMask(county)
        reduction = vv.reduceRegion(
            reducer=reducer, **reduction_args
        ).getInfo()
        if reduction is None:
            raw = None
        elif isinstance(reduction, dict):
            raw = reduction.get("VV")
        else:
            raise ValueError("Malformed histogram reduction")

        counts = parse_histogram(raw, edges)
        split = kittler_split(counts, edges, cfg["threshold_range"])
        dates[date] = dict(split, histogram_counts=counts)

        if split["status"] == "OK":
            waters[date] = vv.lt(split["threshold"]).rename(date + "_water")
        else:
            waters[date] = (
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
        waters["post"]
        .And(waters["pre"].Not())
        .And(permanent.Not())
        .updateMask(known)
        .updateMask(county)
        .rename("flood")
    )

    outputs = {}
    for name, image in (
        ("pre_water", waters["pre"]),
        ("post_water", waters["post"]),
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
        json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2) + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
