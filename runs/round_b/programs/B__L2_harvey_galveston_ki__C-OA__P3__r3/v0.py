import json
import math
from pathlib import Path


def kittler_split(counts, bin_edges, threshold_range):
    """Select a Kittler split using bin centres and population variances."""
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
    largest = max(counts)
    if largest == 0 or b < 2:
        return no_result

    # A common count rescaling leaves all shares and class moments unchanged.
    weights = [v / largest for v in counts]
    total = math.fsum(weights)
    centres = [edges[i] / 2.0 + edges[i + 1] / 2.0 for i in range(b)]
    positive = [0]
    for count in counts:
        positive.append(positive[-1] + int(count > 0))

    candidates = []
    for s in range(b - 1):
        boundary = edges[s + 1]
        if not limits[0] <= boundary <= limits[1]:
            continue

        # Determine zero variance from positive-bin support, not cancellation
        # in a floating-point second-moment subtraction.
        if positive[s + 1] < 2 or positive[b] - positive[s + 1] < 2:
            continue

        n0 = math.fsum(weights[:s + 1])
        n1 = math.fsum(weights[s + 1:])
        p0, p1 = n0 / total, n1 / total

        mu0 = math.fsum(
            (weights[i] / n0) * centres[i] for i in range(s + 1)
        )
        mu1 = math.fsum(
            (weights[i] / n1) * centres[i] for i in range(s + 1, b)
        )
        var0 = math.fsum(
            (weights[i] / n0) * (centres[i] - mu0) ** 2
            for i in range(s + 1)
        )
        var1 = math.fsum(
            (weights[i] / n1) * (centres[i] - mu1) ** 2
            for i in range(s + 1, b)
        )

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
    for s, value in candidates:
        if value <= minimum + 1e-12:
            return {
                "status": "OK",
                "split_index": int(s),
                "threshold": float(edges[s + 1]),
                "criterion": float(value),
            }

    raise AssertionError("No minimum candidate selected")


def decode_histogram(raw, edges):
    """Validate the fixedHistogram transport without losing count precision."""
    bins = len(edges) - 1
    if raw is None or raw == []:
        return [0] * bins
    if not isinstance(raw, list) or len(raw) != bins:
        raise ValueError("Malformed non-empty histogram")

    counts = []
    for i, row in enumerate(raw):
        if not isinstance(row, (list, tuple)) or len(row) != 2:
            raise ValueError("Malformed histogram row")
        left, count = row
        if (isinstance(left, bool) or isinstance(count, bool)
                or not isinstance(left, (int, float))
                or not isinstance(count, (int, float))):
            raise ValueError("Non-numeric histogram value")
        if (not math.isfinite(left) or abs(left - edges[i]) > 1e-12
                or not math.isfinite(count) or count < 0):
            raise ValueError("Invalid histogram bin or count")
        counts.append(int(count) if float(count).is_integer() else float(count))
    return counts


def main():
    import ee
    import runner_io_s24 as rio

    cfg = json.loads(Path("task.json").read_text(encoding="utf-8"))

    # This must precede every Earth Engine operation in this program.
    inputs = rio.get_inputs()

    histogram = cfg["histogram"]
    hmin = histogram["min"]
    hmax = histogram["max"]
    bins = histogram["bins"]
    if (hmin, hmax, bins) != (-40, 10, 256):
        raise ValueError("This workflow requires the specified fixed histogram")
    edges = [hmin + i * (hmax - hmin) / bins for i in range(bins + 1)]

    transform = cfg["window_transform"]
    a, b, c, d, e, f = transform
    width, height = cfg["width"], cfg["height"]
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
    reduction_args = {
        "geometry": geometry,
        "crs": cfg["crs"],
        "crsTransform": transform,
        "maxPixels": cfg["max_pixels"],
        "tileScale": cfg["tile_scale"],
        "bestEffort": False,
    }

    county = inputs["county_mask"]
    dates = {}
    water = {}
    for date in ("pre", "post"):
        vv = ee.Image(cfg[date + "_id"]).select("VV").updateMask(county)
        reduction = vv.reduceRegion(
            reducer=ee.Reducer.fixedHistogram(
                hmin, hmax, bins, False
            ).unweighted(),
            **reduction_args
        ).getInfo()
        if reduction is None:
            raw = None
        elif isinstance(reduction, dict):
            raw = reduction.get("VV")
        else:
            raise ValueError("Malformed histogram reduction")

        counts = decode_histogram(raw, edges)
        selected = kittler_split(counts, edges, cfg["threshold_range"])
        dates[date] = dict(selected, histogram_counts=counts)
        if selected["status"] == "OK":
            water[date] = vv.lt(selected["threshold"])
        else:
            water[date] = vv.multiply(0).updateMask(ee.Image.constant(0))

    wc = inputs["jrc_waterclass"]
    obs = inputs["jrc_valid_obs"]
    wc_present = wc.mask().unmask(0, False).gt(0)
    explicit_known = (
        wc.eq(1).Or(wc.eq(2)).Or(wc.eq(3)).unmask(0, False)
    )
    inferred_known = wc_present.Not().And(obs.gt(0).unmask(0, False))
    known = explicit_known.Or(inferred_known)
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
        receipt = rio.save_raster(image.rename(name), name)
        if not isinstance(receipt, dict) or receipt.get("status") != "completed":
            raise RuntimeError("Raster export did not complete: " + name)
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
