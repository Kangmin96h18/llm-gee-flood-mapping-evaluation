import json
import math
from pathlib import Path


def kittler_split(counts, bin_edges, threshold_range):
    """Select a Kittler split using population variances and the stated tie rule."""
    counts = [float(value) for value in counts]
    edges = [float(value) for value in bin_edges]
    bounds = [float(value) for value in threshold_range]
    n = len(counts)

    if n < 1 or len(edges) != n + 1:
        raise ValueError("Expected B counts and B+1 edges, with B >= 1")
    if any(not math.isfinite(c) or c < 0 for c in counts):
        raise ValueError("Counts must be finite and nonnegative")
    if any(not math.isfinite(e) for e in edges):
        raise ValueError("Edges must be finite")
    if any(edges[i] >= edges[i + 1] for i in range(n)):
        raise ValueError("Edges must be strictly increasing")
    if (
        len(bounds) != 2
        or any(not math.isfinite(v) for v in bounds)
        or bounds[0] > bounds[1]
    ):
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

    # Scaling all counts by the same factor leaves every statistic unchanged.
    weights = [c / largest for c in counts]
    total = math.fsum(weights)
    centres = [edges[i] / 2.0 + edges[i + 1] / 2.0 for i in range(n)]
    positive_prefix = [0]
    for c in counts:
        positive_prefix.append(positive_prefix[-1] + int(c > 0))

    def class_stats(start, stop):
        mass = math.fsum(weights[start:stop])
        mean = math.fsum(
            (weights[i] / mass) * centres[i] for i in range(start, stop)
        )
        variance = math.fsum(
            (weights[i] / mass) * (centres[i] - mean) ** 2
            for i in range(start, stop)
        )
        return mass / total, variance

    candidates = []
    lo, hi = bounds
    for s in range(n - 1):
        if not lo <= edges[s + 1] <= hi:
            continue
        # Use positive-bin counts, not a floating-point variance test.
        if positive_prefix[s + 1] < 2:
            continue
        if positive_prefix[-1] - positive_prefix[s + 1] < 2:
            continue

        p0, variance0 = class_stats(0, s + 1)
        p1, variance1 = class_stats(s + 1, n)
        criterion = (
            1.0
            + p0 * math.log(variance0)
            + p1 * math.log(variance1)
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
    """Validate the fixedHistogram transport and retain every bin."""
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
        if not math.isfinite(left) or not math.isfinite(count) or count < 0:
            raise ValueError("Invalid histogram entry")
        if not math.isclose(left, edges[i], rel_tol=0.0, abs_tol=1e-12):
            raise ValueError("Unexpected histogram bin boundary")
        counts.append(int(count) if float(count).is_integer() else float(count))
    return counts


def main():
    import ee
    import runner_io_s24 as rio

    cfg = json.loads(Path("task.json").read_text(encoding="utf-8"))

    # This must precede every Earth Engine call in this program.
    inputs = rio.get_inputs()

    crs = cfg["crs"]
    transform = cfg["window_transform"]
    width = cfg["width"]
    height = cfg["height"]
    # The transform already describes the window, not the parent origin.
    offsets = cfg["window_offsets_in_parent"]
    if offsets["row"] < 0 or offsets["col"] < 0:
        raise ValueError("Invalid parent offsets")

    a, b, c, d, e, f = transform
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
        proj=ee.Projection(crs),
        geodesic=False,
    )

    hist_cfg = cfg["histogram"]
    low = hist_cfg["min"]
    high = hist_cfg["max"]
    bins = hist_cfg["bins"]
    if (low, high, bins) != (-40, 10, 256):
        raise ValueError("Unexpected histogram configuration")
    edges = [low + i * (high - low) / bins for i in range(bins + 1)]
    reducer = ee.Reducer.fixedHistogram(low, high, bins, False).unweighted()
    reduction_args = {
        "geometry": rectangle,
        "crs": crs,
        "crsTransform": transform,
        "maxPixels": cfg["max_pixels"],
        "tileScale": cfg["tile_scale"],
        "bestEffort": False,
    }

    county = inputs["county_mask"]
    images = {
        date: ee.Image(cfg[date + "_id"]).select("VV").updateMask(county)
        for date in ("pre", "post")
    }
    results = {}
    water = {}

    for date in ("pre", "post"):
        reduction = images[date].reduceRegion(
            reducer=reducer, **reduction_args
        ).getInfo()
        if reduction is None:
            raw = None
        elif isinstance(reduction, dict):
            raw = reduction.get("VV")
        else:
            raise ValueError("Malformed histogram reduction")

        counts = decode_histogram(raw, edges)
        selected = kittler_split(counts, edges, cfg["threshold_range"])
        results[date] = dict(selected, histogram_counts=counts)
        if selected["status"] == "OK":
            water[date] = images[date].lt(selected["threshold"])
        else:
            water[date] = images[date].multiply(0).updateMask(ee.Image(0))

    wc = inputs["jrc_waterclass"]
    obs = inputs["jrc_valid_obs"]

    # Fill only intermediate predicates, preserving explicit class zero as unknown.
    wc_present = wc.mask().unmask(0, False).gt(0)
    listed_class = (
        wc.eq(1).Or(wc.eq(2)).Or(wc.eq(3)).unmask(0, False)
    )
    has_observations = obs.gt(0).unmask(0, False)
    known = listed_class.Or(wc_present.Not().And(has_observations))
    permanent = wc.eq(3).unmask(0, False)

    both_ok = all(results[date]["status"] == "OK" for date in ("pre", "post"))
    if both_ok:
        flood = (
            water["post"]
            .And(water["pre"].Not())
            .And(permanent.Not())
            .updateMask(known)
            .updateMask(county)
        )
    else:
        flood = images["post"].multiply(0).updateMask(ee.Image(0))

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
        "status": "OK" if both_ok else "NO_VALID_SPLIT",
        "pre": results["pre"],
        "post": results["post"],
        "outputs": outputs,
    }
    Path("result.json").write_text(
        json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2) + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
