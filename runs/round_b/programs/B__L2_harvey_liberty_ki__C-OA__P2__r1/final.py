import json
import math
from pathlib import Path


def kittler_split(counts, bin_edges, threshold_range):
    """Return the minimum-error Kittler split of a binned distribution."""
    counts = [float(v) for v in counts]
    edges = [float(v) for v in bin_edges]
    limits = [float(v) for v in threshold_range]

    n = len(counts)
    if n < 1 or len(edges) != n + 1:
        raise ValueError("Incompatible histogram dimensions")
    if any(not math.isfinite(v) or v < 0 for v in counts):
        raise ValueError("Counts must be finite and nonnegative")
    if any(not math.isfinite(v) for v in edges):
        raise ValueError("Edges must be finite")
    if any(edges[i] >= edges[i + 1] for i in range(n)):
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
    if largest == 0 or n < 2:
        return no_result

    # Scaling all counts by the same number leaves the calculation unchanged.
    weights = [v / largest for v in counts]
    total = math.fsum(weights)
    centres = [edges[i] / 2.0 + edges[i + 1] / 2.0 for i in range(n)]
    candidates = []

    def class_statistics(start, stop):
        indices = [i for i in range(start, stop) if counts[i] > 0]
        # Apply the stipulated zero-variance rule, not a variance tolerance.
        if len(indices) < 2:
            return None
        mass = math.fsum(weights[i] for i in indices)
        mean = math.fsum(
            (weights[i] / mass) * centres[i] for i in indices
        )
        variance = math.fsum(
            (weights[i] / mass) * (centres[i] - mean) ** 2
            for i in indices
        )
        return mass / total, variance

    for s in range(n - 1):
        boundary = edges[s + 1]
        if not limits[0] <= boundary <= limits[1]:
            continue
        left = class_statistics(0, s + 1)
        right = class_statistics(s + 1, n)
        if left is None or right is None:
            continue
        p0, var0 = left
        p1, var1 = right
        # 2 * ln(sigma) = ln(variance).
        criterion = (
            1.0
            + p0 * math.log(var0)
            + p1 * math.log(var1)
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


def decode_histogram(raw, edges):
    """Validate the fixedHistogram transport and retain its actual counts."""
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
            raise ValueError("Malformed histogram number")
        left = float(left)
        count = float(count)
        if not math.isfinite(left) or abs(left - edges[i]) > 1e-10:
            raise ValueError("Unexpected histogram bin boundary")
        if not math.isfinite(count) or count < 0:
            raise ValueError("Invalid histogram count")
        counts.append(int(count) if count.is_integer() else count)
    return counts


def main():
    import ee
    import runner_io_s24 as rio

    cfg = json.loads(Path("task.json").read_text(encoding="utf-8"))

    # This must precede every Earth Engine operation in this process.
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
            min(x for x, _ in corners),
            min(y for _, y in corners),
            max(x for x, _ in corners),
            max(y for _, y in corners),
        ],
        proj=ee.Projection(cfg["crs"]),
        geodesic=False,
    )

    histogram_cfg = cfg["histogram"]
    hmin = histogram_cfg["min"]
    hmax = histogram_cfg["max"]
    bins = histogram_cfg["bins"]
    if (hmin, hmax, bins) != (-40, 10, 256):
        raise ValueError("Unexpected fixed-histogram configuration")
    edges = [hmin + i * (hmax - hmin) / bins for i in range(bins + 1)]

    reduction_args = {
        "geometry": rectangle,
        "crs": cfg["crs"],
        "crsTransform": transform,
        "maxPixels": cfg["max_pixels"],
        "tileScale": cfg["tile_scale"],
        "bestEffort": False,
    }

    dates = {}
    water = {}
    for date in ("pre", "post"):
        vv = ee.Image(cfg[date + "_id"]).select("VV").updateMask(county)
        reduced = vv.reduceRegion(
            reducer=ee.Reducer.fixedHistogram(
                hmin, hmax, bins, False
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
            water[date] = vv.lt(split["threshold"]).rename(date + "_water")
        else:
            water[date] = (
                vv.multiply(0)
                .updateMask(ee.Image(0))
                .rename(date + "_water")
            )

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
