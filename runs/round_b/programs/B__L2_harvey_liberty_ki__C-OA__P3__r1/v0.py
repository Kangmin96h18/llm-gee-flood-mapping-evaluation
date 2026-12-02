import json
import math
from pathlib import Path


def kittler_split(counts, bin_edges, threshold_range):
    """Return the minimum-error Kittler split of a weighted histogram."""
    counts = [float(value) for value in counts]
    edges = [float(value) for value in bin_edges]
    limits = [float(value) for value in threshold_range]
    bins = len(counts)

    if bins < 1 or len(edges) != bins + 1:
        raise ValueError("Histogram dimensions are invalid")
    if any(not math.isfinite(v) or v < 0 for v in counts):
        raise ValueError("Counts must be finite and nonnegative")
    if any(not math.isfinite(v) for v in edges):
        raise ValueError("Edges must be finite")
    if any(edges[i] >= edges[i + 1] for i in range(bins)):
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

    largest = max(counts)
    if largest == 0 or bins < 2:
        return no_result

    # A common rescaling leaves the class shares and statistics unchanged.
    weights = [value / largest for value in counts]
    centres = [edges[i] / 2.0 + edges[i + 1] / 2.0 for i in range(bins)]
    total = math.fsum(weights)
    candidates = []

    for split in range(bins - 1):
        boundary = edges[split + 1]
        if not limits[0] <= boundary <= limits[1]:
            continue

        left = [i for i in range(split + 1) if counts[i] > 0]
        right = [i for i in range(split + 1, bins) if counts[i] > 0]

        # Apply the specified exact zero-variance rule before doing arithmetic.
        if len(left) < 2 or len(right) < 2:
            continue

        mass0 = math.fsum(weights[i] for i in left)
        mass1 = math.fsum(weights[i] for i in right)
        p0 = mass0 / total
        p1 = mass1 / total

        mean0 = math.fsum((weights[i] / mass0) * centres[i] for i in left)
        mean1 = math.fsum((weights[i] / mass1) * centres[i] for i in right)
        variance0 = math.fsum(
            (weights[i] / mass0) * (centres[i] - mean0) ** 2
            for i in left
        )
        variance1 = math.fsum(
            (weights[i] / mass1) * (centres[i] - mean1) ** 2
            for i in right
        )

        criterion = (
            1.0
            + p0 * math.log(variance0)
            + p1 * math.log(variance1)
            - 2.0 * (p0 * math.log(p0) + p1 * math.log(p1))
        )
        if not math.isfinite(criterion):
            raise ArithmeticError("Non-finite Kittler criterion")
        candidates.append((split, criterion))

    if not candidates:
        return no_result

    minimum = min(value for _, value in candidates)
    split, criterion = next(
        (index, value)
        for index, value in candidates
        if value <= minimum + 1e-12
    )
    return {
        "status": "OK",
        "split_index": int(split),
        "threshold": float(edges[split + 1]),
        "criterion": float(criterion),
    }


def parse_histogram(raw, edges):
    """Validate the fixedHistogram transport and retain its actual counts."""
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
            raise ValueError("Non-numeric histogram row")
        if not math.isfinite(left) or not math.isclose(
            left, edges[index], rel_tol=0.0, abs_tol=1e-10
        ):
            raise ValueError("Unexpected histogram bin boundary")
        if not math.isfinite(count) or count < 0:
            raise ValueError("Invalid histogram count")
        counts.append(int(count) if count == int(count) else float(count))
    return counts


def window_rectangle(ee, cfg):
    a, b, c, d, e, f = cfg["window_transform"]
    width, height = cfg["width"], cfg["height"]
    corners = [
        (a * col + b * row + c, d * col + e * row + f)
        for col, row in ((0, 0), (width, 0), (0, height), (width, height))
    ]
    xs, ys = zip(*corners)
    return ee.Geometry.Rectangle(
        [min(xs), min(ys), max(xs), max(ys)],
        proj=ee.Projection(cfg["crs"]),
        geodesic=False,
    )


def main():
    import runner_io_s24 as rio

    cfg = json.loads(Path("task.json").read_text(encoding="utf-8"))

    # This must precede all Earth Engine calls made by this program.
    inputs = rio.get_inputs()
    import ee

    county = inputs["county_mask"]
    geometry = window_rectangle(ee, cfg)
    histogram = cfg["histogram"]
    bins = int(histogram["bins"])
    lower = float(histogram["min"])
    upper = float(histogram["max"])
    edges = [lower + i * (upper - lower) / bins for i in range(bins + 1)]

    reduction_args = {
        "geometry": geometry,
        "crs": cfg["crs"],
        "crsTransform": cfg["window_transform"],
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
                histogram["min"], histogram["max"], bins, False
            ).unweighted(),
            **reduction_args
        ).getInfo()
        if reduction is None:
            raw = None
        elif isinstance(reduction, dict):
            raw = reduction.get("VV")
        else:
            raise ValueError("Malformed histogram reduction result")

        counts = parse_histogram(raw, edges)
        split_result = kittler_split(counts, edges, cfg["threshold_range"])
        dates[date] = dict(split_result)
        dates[date]["histogram_counts"] = counts

        if split_result["status"] == "OK":
            water[date] = vv.lt(split_result["threshold"]).rename(date + "_water")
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
        json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2) + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
