import json
import math
from pathlib import Path

import ee


def kittler_split(counts, bin_edges, threshold_range):
    """Pure Kittler split calculation for a fixed histogram.

    Returns exactly: status, split_index, threshold, criterion.
    """
    B = len(counts)
    if B < 1 or len(bin_edges) != B + 1:
        raise ValueError("counts and bin_edges length mismatch")

    c = [float(v) for v in counts]
    edges = [float(v) for v in bin_edges]
    for v in c:
        if not math.isfinite(v) or v < 0.0:
            raise ValueError("counts must be finite and nonnegative")
    for v in edges:
        if not math.isfinite(v):
            raise ValueError("bin edges must be finite")
    for i in range(B):
        if not edges[i] < edges[i + 1]:
            raise ValueError("bin edges must be strictly increasing")

    lo = float(threshold_range[0])
    hi = float(threshold_range[1])

    no_result = {
        "status": "NO_VALID_SPLIT",
        "split_index": None,
        "threshold": None,
        "criterion": None,
    }

    total = math.fsum(c)
    if total <= 0.0:
        return no_result

    centers = [(edges[i] + edges[i + 1]) / 2.0 for i in range(B)]

    def class_stats(a, b):
        n = math.fsum(c[i] for i in range(a, b + 1))
        if n <= 0.0:
            return None
        positive_bins = 0
        for i in range(a, b + 1):
            if c[i] > 0.0:
                positive_bins += 1
        if positive_bins < 2:
            return None
        mean = math.fsum(c[i] * centers[i] for i in range(a, b + 1)) / n
        variance = math.fsum(
            c[i] * (centers[i] - mean) ** 2 for i in range(a, b + 1)
        ) / n
        return n, variance

    candidates = []
    for s in range(B - 1):
        boundary = edges[s + 1]
        if boundary < lo or boundary > hi:
            continue
        stats0 = class_stats(0, s)
        stats1 = class_stats(s + 1, B - 1)
        if stats0 is None or stats1 is None:
            continue
        n0, var0 = stats0
        n1, var1 = stats1
        p0 = n0 / total
        p1 = n1 / total
        sigma0 = math.sqrt(var0)
        sigma1 = math.sqrt(var1)
        criterion = (
            1.0
            + 2.0 * (p0 * math.log(sigma0) + p1 * math.log(sigma1))
            - 2.0 * (p0 * math.log(p0) + p1 * math.log(p1))
        )
        candidates.append((s, criterion))

    if not candidates:
        return no_result

    minimum = min(j for _, j in candidates)
    for s, j in candidates:
        if j <= minimum + 1e-12:
            return {
                "status": "OK",
                "split_index": int(s),
                "threshold": float(edges[s + 1]),
                "criterion": float(j),
            }
    return no_result


def _window_rectangle(cfg):
    tr = cfg["window_transform"]
    a, b, c, d, e, f = (float(v) for v in tr)
    width = int(cfg["width"])
    height = int(cfg["height"])
    xs = [c, c + a * width, c + b * height, c + a * width + b * height]
    ys = [f, f + d * width, f + e * height, f + d * width + e * height]
    coords = [min(xs), min(ys), max(xs), max(ys)]
    return ee.Geometry.Rectangle(
        coords, proj=ee.Projection(cfg["crs"]), geodesic=False
    )


def _reduction_kwargs(cfg, geometry):
    return {
        "geometry": geometry,
        "crs": cfg["crs"],
        "crsTransform": cfg["window_transform"],
        "maxPixels": int(cfg["max_pixels"]),
        "tileScale": int(cfg["tile_scale"]),
        "bestEffort": False,
    }


def _histogram_counts(raw, hist_min, hist_max, bins):
    counts = [0] * bins
    if raw is None:
        return counts
    if not isinstance(raw, (list, tuple)):
        raise ValueError("malformed histogram")
    if len(raw) == 0:
        return counts

    step = (hist_max - hist_min) / bins
    for item in raw:
        if not isinstance(item, (list, tuple)) or len(item) != 2:
            raise ValueError("malformed histogram bucket")
        left = float(item[0])
        count_value = float(item[1])
        if not math.isfinite(left) or not math.isfinite(count_value) or count_value < 0.0:
            raise ValueError("malformed histogram values")
        index = int(round((left - hist_min) / step))
        if index < 0 or index >= bins:
            raise ValueError("histogram bucket outside configured range")
        expected = hist_min + index * step
        tolerance = max(1e-9, 1e-9 * abs(expected))
        if abs(left - expected) > tolerance:
            raise ValueError("histogram bucket edge mismatch")
        count_int = int(round(count_value))
        if abs(count_value - count_int) > 1e-9:
            raise ValueError("histogram counts must be integral")
        counts[index] += count_int
    return counts


def _masked_zero(base, name):
    return base.multiply(0).rename(name).updateMask(ee.Image(0))


def _date_output(entry):
    split = entry["split"]
    return {
        "status": split["status"],
        "split_index": split["split_index"],
        "threshold": split["threshold"],
        "criterion": split["criterion"],
        "histogram_counts": entry["counts"],
    }


def main():
    import runner_io_s24 as rio

    cfg = json.loads(Path("task.json").read_text(encoding="utf-8"))
    inputs = rio.get_inputs()

    county = inputs["county_mask"]
    county_valid = county.mask().gt(0)

    geometry = _window_rectangle(cfg)
    reduce_kwargs = _reduction_kwargs(cfg, geometry)

    hist_cfg = cfg["histogram"]
    hist_min = float(hist_cfg["min"])
    hist_max = float(hist_cfg["max"])
    bins = int(hist_cfg["bins"])
    bin_edges = [hist_min + i * (hist_max - hist_min) / bins for i in range(bins + 1)]
    reducer = ee.Reducer.fixedHistogram(hist_min, hist_max, bins, False).unweighted()

    entries = {}
    masked_vv = {}
    observation_masks = {}

    for date in ("pre", "post"):
        image = ee.Image(cfg[date + "_id"]).select("VV")
        observation = image.mask().gt(0)
        valid = observation.And(county_valid)
        masked = image.updateMask(valid)

        reduction = masked.reduceRegion(reducer=reducer, **reduce_kwargs).getInfo()
        if reduction is None:
            raw_histogram = None
        elif isinstance(reduction, dict):
            raw_histogram = reduction.get("VV")
        else:
            raise ValueError("malformed reduction result")

        counts = _histogram_counts(raw_histogram, hist_min, hist_max, bins)
        split = kittler_split(counts, bin_edges, cfg["threshold_range"])
        entries[date] = {"split": split, "counts": counts}
        masked_vv[date] = masked
        observation_masks[date] = observation

    water = {}
    for date in ("pre", "post"):
        split = entries[date]["split"]
        if split["status"] == "OK":
            water[date] = masked_vv[date].lt(float(split["threshold"])).rename(
                date + "_water"
            )
        else:
            water[date] = _masked_zero(masked_vv[date], date + "_water")

    waterclass = inputs["jrc_waterclass"]
    valid_obs = inputs["jrc_valid_obs"]
    waterclass_known = (
        waterclass.eq(1).Or(waterclass.eq(2)).Or(waterclass.eq(3)).unmask(0)
    )
    waterclass_masked = waterclass.mask().eq(0)
    observations_available = valid_obs.gt(0).unmask(0)
    jrc_known = (
        waterclass_known.Or(waterclass_masked.And(observations_available)).unmask(0)
    )
    permanent = waterclass.eq(3).unmask(0)

    both_ok = all(entries[d]["split"]["status"] == "OK" for d in ("pre", "post"))
    if both_ok:
        flood_raw = (
            water["post"]
            .unmask(0)
            .And(water["pre"].unmask(0).Not())
            .And(permanent.Not())
        )
        flood_valid = (
            county_valid
            .And(observation_masks["pre"])
            .And(observation_masks["post"])
            .And(jrc_known)
        )
        flood = flood_raw.updateMask(flood_valid).rename("flood")
    else:
        flood = _masked_zero(masked_vv["post"], "flood")

    receipts = {
        "pre_water": rio.save_raster(water["pre"], "pre_water"),
        "post_water": rio.save_raster(water["post"], "post_water"),
        "flood": rio.save_raster(flood, "flood"),
    }

    exports_ok = all(
        receipts[name].get("status") == "completed"
        for name in ("pre_water", "post_water", "flood")
    )
    top_status = "OK" if both_ok and exports_ok else "NO_VALID_SPLIT"

    result = {
        "task_id": cfg["task_id"],
        "status": top_status,
        "pre": _date_output(entries["pre"]),
        "post": _date_output(entries["post"]),
        "outputs": receipts,
    }
    Path("result.json").write_text(
        json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2),
        encoding="utf-8",
    )
    print("DONE", top_status)


if __name__ == "__main__":
    main()
