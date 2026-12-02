import json
import math
from pathlib import Path


def kittler_split(counts, bin_edges, threshold_range):
    """Compute the minimum-error split using all histogram bins."""
    counts = [float(value) for value in counts]
    edges = [float(value) for value in bin_edges]
    bounds = [float(value) for value in threshold_range]
    n = len(counts)

    if n < 1 or len(edges) != n + 1:
        raise ValueError("Expected B counts and B+1 bin edges, with B >= 1")
    if any(not math.isfinite(c) or c < 0 for c in counts):
        raise ValueError("Counts must be finite and nonnegative")
    if any(not math.isfinite(e) for e in edges):
        raise ValueError("Bin edges must be finite")
    if any(edges[i] >= edges[i + 1] for i in range(n)):
        raise ValueError("Bin edges must be strictly increasing")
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
    maximum = max(counts)
    if maximum == 0 or n < 2:
        return no_result

    # Common rescaling leaves class probabilities and moments unchanged.
    weights = [c / maximum for c in counts]
    centres = [edges[i] / 2.0 + edges[i + 1] / 2.0 for i in range(n)]
    total = math.fsum(weights)
    candidates = []

    for s in range(n - 1):
        boundary = edges[s + 1]
        if not bounds[0] <= boundary <= bounds[1]:
            continue

        left = [i for i in range(s + 1) if counts[i] > 0]
        right = [i for i in range(s + 1, n) if counts[i] > 0]
        # Test variance degeneracy by positive-bin count, not cancellation.
        if len(left) < 2 or len(right) < 2:
            continue

        class_terms = []
        for indices in (left, right):
            mass = math.fsum(weights[i] for i in indices)
            probability = mass / total
            mean = math.fsum(
                (weights[i] / mass) * centres[i] for i in indices
            )
            variance = math.fsum(
                (weights[i] / mass) * (centres[i] - mean) ** 2
                for i in indices
            )
            class_terms.append((probability, variance))

        p0, v0 = class_terms[0]
        p1, v1 = class_terms[1]
        criterion = (
            1.0
            + p0 * math.log(v0)
            + p1 * math.log(v1)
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

    raise RuntimeError("Unable to select a valid candidate")


def decode_histogram(raw, edges):
    """Validate the fixedHistogram transport without dropping any bins."""
    n = len(edges) - 1
    if raw is None or raw == []:
        return [0] * n
    if not isinstance(raw, (list, tuple)) or len(raw) != n:
        raise ValueError("Malformed nonempty fixed histogram")

    counts = []
    for i, row in enumerate(raw):
        if not isinstance(row, (list, tuple)) or len(row) != 2:
            raise ValueError("Malformed histogram row")
        left, count = float(row[0]), float(row[1])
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

    # This must precede every Earth Engine operation in this program.
    inputs = rio.get_inputs()
    county = inputs["county_mask"]

    transform = cfg["window_transform"]
    a, b, c, d, e, f = transform
    width, height = cfg["width"], cfg["height"]
    corners = [
        (a * col + b * row + c, d * col + e * row + f)
        for col, row in ((0, 0), (width, 0), (0, height), (width, height))
    ]
    geometry = ee.Geometry.Rectangle(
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
        "geometry": geometry,
        "crs": cfg["crs"],
        "crsTransform": transform,
        "maxPixels": cfg["max_pixels"],
        "tileScale": cfg["tile_scale"],
        "bestEffort": False,
    }

    histogram = cfg["histogram"]
    lower = histogram["min"]
    upper = histogram["max"]
    bins = histogram["bins"]
    if (lower, upper, bins) != (-40, 10, 256):
        raise ValueError("This workflow requires the specified fixed histogram")
    edges = [lower + i * (upper - lower) / bins for i in range(bins + 1)]
    reducer = ee.Reducer.fixedHistogram(lower, upper, bins, False).unweighted()

    dates = {}
    water = {}
    for date in ("pre", "post"):
        vv = ee.Image(cfg[date + "_id"]).select("VV").updateMask(county)
        reduction = vv.reduceRegion(
            reducer=reducer, **reduction_args
        ).getInfo()
        raw = None if reduction is None else reduction.get("VV")
        counts = decode_histogram(raw, edges)

        selected = kittler_split(counts, edges, cfg["threshold_range"])
        dates[date] = dict(selected, histogram_counts=counts)
        if selected["status"] == "OK":
            water[date] = vv.lt(selected["threshold"]).rename(date + "_water")
        else:
            water[date] = (
                vv.multiply(0)
                .updateMask(ee.Image.constant(0))
                .rename(date + "_water")
            )

    wc = inputs["jrc_waterclass"]
    obs = inputs["jrc_valid_obs"]
    wc_present = wc.mask().unmask(0, False).gt(0)
    explicit_known = (
        wc.eq(1).Or(wc.eq(2)).Or(wc.eq(3)).unmask(0, False)
    )
    observed_without_class = wc_present.Not().And(
        obs.gt(0).unmask(0, False)
    )
    known = explicit_known.Or(observed_without_class)
    permanent = wc.eq(3).unmask(0, False)

    # Logical operations retain both dates' separate observation masks.
    flood = (
        water["post"]
        .And(water["pre"].Not())
        .And(permanent.Not())
        .updateMask(known)
        .updateMask(county)
        .rename("flood")
    )

    outputs = {}
    outputs["pre_water"] = rio.save_raster(water["pre"], "pre_water")
    outputs["post_water"] = rio.save_raster(water["post"], "post_water")
    outputs["flood"] = rio.save_raster(flood, "flood")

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
