import json
import math
from pathlib import Path


def kittler_split(counts, bin_edges, threshold_range):
    """Pure Kittler split calculation.

    Returns exactly: status, split_index, threshold, criterion.
    """
    try:
        n_bins = len(counts)
    except TypeError as exc:
        raise ValueError("counts must be a sequence") from exc

    if n_bins < 1:
        return {
            "status": "NO_VALID_SPLIT",
            "split_index": None,
            "threshold": None,
            "criterion": None,
        }

    try:
        edge_len = len(bin_edges)
    except TypeError as exc:
        raise ValueError("bin_edges must be a sequence") from exc

    if edge_len != n_bins + 1:
        raise ValueError("bin_edges must have len(counts) + 1 entries")

    c = []
    for value in counts:
        try:
            f = float(value)
        except (TypeError, ValueError) as exc:
            raise ValueError("counts must be finite nonnegative numbers") from exc
        if not math.isfinite(f) or f < 0.0:
            raise ValueError("counts must be finite nonnegative numbers")
        c.append(f)

    edges = []
    for value in bin_edges:
        try:
            f = float(value)
        except (TypeError, ValueError) as exc:
            raise ValueError("bin_edges must be finite numbers") from exc
        if not math.isfinite(f):
            raise ValueError("bin_edges must be finite numbers")
        edges.append(f)

    for i in range(n_bins):
        if not edges[i + 1] > edges[i]:
            raise ValueError("bin_edges must be strictly increasing")

    try:
        lo, hi = threshold_range
        lo = float(lo)
        hi = float(hi)
    except (TypeError, ValueError) as exc:
        raise ValueError("threshold_range must contain two finite numbers") from exc

    if not math.isfinite(lo) or not math.isfinite(hi) or lo > hi:
        raise ValueError("threshold_range must be finite and ordered")

    total = sum(c)
    if total <= 0.0:
        return {
            "status": "NO_VALID_SPLIT",
            "split_index": None,
            "threshold": None,
            "criterion": None,
        }

    centres = [(edges[i] + edges[i + 1]) * 0.5 for i in range(n_bins)]

    best_j = None
    best_s = None

    for s in range(n_bins - 1):
        boundary = edges[s + 1]
        if boundary < lo or boundary > hi:
            continue

        # Class 0: bins 0..s
        n0 = 0.0
        moment0 = 0.0
        positive0 = 0
        for i in range(0, s + 1):
            ci = c[i]
            if ci > 0.0:
                positive0 += 1
                n0 += ci
                moment0 += ci * centres[i]

        if n0 <= 0.0 or positive0 < 2:
            continue

        mean0 = moment0 / n0
        var0 = 0.0
        for i in range(0, s + 1):
            ci = c[i]
            if ci > 0.0:
                diff = centres[i] - mean0
                var0 += ci * diff * diff
        var0 /= n0

        # Class 1: bins s+1..B-1
        n1 = 0.0
        moment1 = 0.0
        positive1 = 0
        for i in range(s + 1, n_bins):
            ci = c[i]
            if ci > 0.0:
                positive1 += 1
                n1 += ci
                moment1 += ci * centres[i]

        if n1 <= 0.0 or positive1 < 2:
            continue

        mean1 = moment1 / n1
        var1 = 0.0
        for i in range(s + 1, n_bins):
            ci = c[i]
            if ci > 0.0:
                diff = centres[i] - mean1
                var1 += ci * diff * diff
        var1 /= n1

        if var0 <= 0.0 or var1 <= 0.0:
            continue

        p0 = n0 / total
        p1 = n1 / total
        sigma0 = math.sqrt(var0)
        sigma1 = math.sqrt(var1)

        j = (
            1.0
            + 2.0 * (p0 * math.log(sigma0) + p1 * math.log(sigma1))
            - 2.0 * (p0 * math.log(p0) + p1 * math.log(p1))
        )

        if not math.isfinite(j):
            continue

        if best_j is None or j < best_j - 1e-12:
            best_j = j
            best_s = s

    if best_s is None:
        return {
            "status": "NO_VALID_SPLIT",
            "split_index": None,
            "threshold": None,
            "criterion": None,
        }

    return {
        "status": "OK",
        "split_index": int(best_s),
        "threshold": float(edges[best_s + 1]),
        "criterion": float(best_j),
    }


_HMIN = -40.0
_HMAX = 10.0
_HBINS = 256


def _parse_histogram(raw):
    """Convert fixedHistogram output to 256 integer counts."""
    if raw is None:
        return [0] * _HBINS
    if isinstance(raw, (list, tuple)) and len(raw) == 0:
        return [0] * _HBINS
    if not isinstance(raw, (list, tuple)):
        raise ValueError("malformed histogram reduction result")

    counts = [0] * _HBINS
    step = (_HMAX - _HMIN) / float(_HBINS)

    for item in raw:
        if not isinstance(item, (list, tuple)) or len(item) != 2:
            raise ValueError("malformed histogram entry")
        left, count = item
        try:
            left_f = float(left)
            count_f = float(count)
        except (TypeError, ValueError) as exc:
            raise ValueError("malformed histogram entry") from exc

        if (
            not math.isfinite(left_f)
            or not math.isfinite(count_f)
            or count_f < 0.0
        ):
            raise ValueError("malformed histogram entry")

        index = int(round((left_f - _HMIN) / step))
        if index < 0 or index >= _HBINS:
            raise ValueError("histogram bucket outside expected range")

        count_i = int(round(count_f))
        if abs(count_f - count_i) > 1e-6:
            raise ValueError("histogram counts must be integral")
        counts[index] += count_i

    return counts


def _window_geometry(cfg, ee):
    transform = cfg["window_transform"]
    a, b, c, d, e, f = [float(v) for v in transform]
    width = int(cfg["width"])
    height = int(cfg["height"])

    xs = []
    ys = []
    for col, row in ((0, 0), (width, 0), (0, height), (width, height)):
        xs.append(a * col + b * row + c)
        ys.append(d * col + e * row + f)

    coords = [min(xs), min(ys), max(xs), max(ys)]
    return ee.Geometry.Rectangle(
        coords,
        proj=ee.Projection(cfg["crs"]),
        geodesic=False,
    )


def _reduction_args(cfg, geometry):
    return {
        "geometry": geometry,
        "crs": cfg["crs"],
        "crsTransform": cfg["window_transform"],
        "maxPixels": int(cfg.get("max_pixels", 100000000)),
        "tileScale": int(cfg.get("tile_scale", 4)),
        "bestEffort": False,
    }


def _histogram_counts(image, cfg, ee, geometry):
    reducer = ee.Reducer.fixedHistogram(-40, 10, 256, False).unweighted()
    info = image.reduceRegion(
        reducer=reducer,
        **_reduction_args(cfg, geometry),
    ).getInfo()

    raw = None
    if info is None:
        raw = None
    elif isinstance(info, dict):
        raw = info.get("VV")
        if raw is None and len(info) == 1:
            raw = next(iter(info.values()))
    else:
        raise ValueError("malformed reduction result")

    return _parse_histogram(raw)


def main():
    cfg = json.loads(Path("task.json").read_text(encoding="utf-8"))

    import runner_io_s24 as rio

    inputs = rio.get_inputs()

    import ee

    county = inputs["county_mask"]
    geometry = _window_geometry(cfg, ee)
    threshold_range = cfg["threshold_range"]

    edges = [_HMIN + i * ((_HMAX - _HMIN) / float(_HBINS)) for i in range(_HBINS + 1)]

    dates = {}
    vv_images = {}
    water = {}

    for date in ("pre", "post"):
        scene = ee.Image(cfg[date + "_id"]).select("VV")
        vv = scene.updateMask(county)
        vv_images[date] = vv

        counts = _histogram_counts(vv, cfg, ee, geometry)
        split = kittler_split(counts, edges, threshold_range)
        count_list = [int(v) for v in counts]

        if split["status"] == "OK":
            threshold = float(split["threshold"])
            dates[date] = {
                "status": "OK",
                "split_index": int(split["split_index"]),
                "threshold": threshold,
                "criterion": float(split["criterion"]),
                "histogram_counts": count_list,
            }
            water[date] = vv.lt(threshold)
        else:
            dates[date] = {
                "status": "NO_VALID_SPLIT",
                "split_index": None,
                "threshold": None,
                "criterion": None,
                "histogram_counts": count_list,
            }
            water[date] = vv.multiply(0).updateMask(ee.Image.constant(0))

    both_ok = (
        dates["pre"]["status"] == "OK"
        and dates["post"]["status"] == "OK"
    )

    if both_ok:
        wc = inputs["jrc_waterclass"]
        obs = inputs["jrc_valid_obs"]

        known = (
            wc.eq(1)
            .Or(wc.eq(2))
            .Or(wc.eq(3))
            .unmask(0)
            .Or(wc.mask().Not().And(obs.gt(0)).unmask(0))
        )
        permanent = wc.eq(3).unmask(0)

        county_bool = county.unmask(0).eq(1)
        both_valid = (
            vv_images["pre"].mask().gt(0)
            .And(vv_images["post"].mask().gt(0))
        )

        # Flood is DEFINED wherever county & both VV obs valid & JRC known.
        # Permanent water is only excluded from the flood VALUE (must export 0),
        # not from the definition mask.
        flood_mask = county_bool.And(both_valid).And(known)

        flood_value = (
            water["post"]
            .And(water["pre"].Not())
            .And(permanent.Not())
            .unmask(0)
        )

        flood = flood_value.updateMask(flood_mask)
    else:
        flood = vv_images["pre"].multiply(0).updateMask(ee.Image.constant(0))

    outputs = {}
    outputs["pre_water"] = rio.save_raster(water["pre"], "pre_water")
    outputs["post_water"] = rio.save_raster(water["post"], "post_water")
    outputs["flood"] = rio.save_raster(flood, "flood")

    exports_completed = all(
        receipt.get("status") == "completed"
        for receipt in outputs.values()
    )

    status = "OK" if both_ok and exports_completed else "NO_VALID_SPLIT"

    result = {
        "task_id": cfg["task_id"],
        "status": status,
        "pre": dates["pre"],
        "post": dates["post"],
        "outputs": outputs,
    }

    Path("result.json").write_text(
        json.dumps(result, ensure_ascii=False, allow_nan=False),
        encoding="utf-8",
    )
    print("L2_DONE", cfg["task_id"], status)


if __name__ == "__main__":
    main()
