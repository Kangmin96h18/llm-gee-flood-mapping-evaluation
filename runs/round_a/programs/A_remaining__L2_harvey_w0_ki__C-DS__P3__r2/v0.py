import json
import math
from pathlib import Path

import ee
import runner_io_s24 as rio


def kittler_split(counts, bin_edges, threshold_range):
    """Pure Kittler split calculation.

    Returns exactly: status, split_index, threshold, criterion.
    No Earth Engine or file/network access is performed here.
    """
    no_result = {
        "status": "NO_VALID_SPLIT",
        "split_index": None,
        "threshold": None,
        "criterion": None,
    }

    b = len(counts)
    if b < 2:
        return no_result

    edges = [float(e) for e in bin_edges]
    if len(edges) != b + 1:
        return no_result

    vals = [float(c) for c in counts]
    total = math.fsum(vals)
    if not math.isfinite(total) or total <= 0.0:
        return no_result

    centers = [(edges[i] + edges[i + 1]) / 2.0 for i in range(b)]
    lo = float(threshold_range[0])
    hi = float(threshold_range[1])

    def class_stats(start, stop):
        weight = 0.0
        weighted_x = 0.0
        positive_bins = 0
        for i in range(start, stop):
            c = vals[i]
            if c > 0.0:
                positive_bins += 1
                weight += c
                weighted_x += c * centers[i]

        if weight <= 0.0 or positive_bins < 2:
            return None

        mean = weighted_x / weight
        terms = []
        for i in range(start, stop):
            c = vals[i]
            if c > 0.0:
                diff = centers[i] - mean
                terms.append(c * diff * diff)

        variance = math.fsum(terms) / weight
        if variance <= 0.0 or not math.isfinite(variance):
            return None

        return weight, math.sqrt(variance)

    candidates = []
    for s in range(b - 1):
        boundary = edges[s + 1]
        if boundary < lo or boundary > hi:
            continue

        st0 = class_stats(0, s + 1)
        st1 = class_stats(s + 1, b)
        if st0 is None or st1 is None:
            continue

        w0, sigma0 = st0
        w1, sigma1 = st1
        p0 = w0 / total
        p1 = w1 / total
        if p0 <= 0.0 or p1 <= 0.0:
            continue

        criterion = (
            1.0
            + 2.0 * (p0 * math.log(sigma0) + p1 * math.log(sigma1))
            - 2.0 * (p0 * math.log(p0) + p1 * math.log(p1))
        )
        if not math.isfinite(criterion):
            continue

        candidates.append((s, criterion))

    if not candidates:
        return no_result

    best_criterion = min(j for _, j in candidates)
    for s, criterion in candidates:
        if criterion <= best_criterion + 1e-12:
            return {
                "status": "OK",
                "split_index": int(s),
                "threshold": float(edges[s + 1]),
                "criterion": float(criterion),
            }

    return no_result


def _window_rectangle(cfg):
    a, b, c, d, e, f = [float(v) for v in cfg["window_transform"]]
    width = float(cfg["width"])
    height = float(cfg["height"])

    corners = [
        (c, f),
        (c + a * width, f + d * width),
        (c + b * height, f + e * height),
        (c + a * width + b * height, f + d * width + e * height),
    ]
    xs = [p[0] for p in corners]
    ys = [p[1] for p in corners]

    return ee.Geometry.Rectangle(
        [min(xs), min(ys), max(xs), max(ys)],
        proj=ee.Projection(cfg["crs"]),
        geodesic=False,
    )


def _reduction_args(cfg, geometry):
    return {
        "geometry": geometry,
        "crs": cfg["crs"],
        "crsTransform": cfg["window_transform"],
        "maxPixels": cfg["max_pixels"],
        "tileScale": cfg["tile_scale"],
        "bestEffort": False,
    }


def _histogram_counts(image, cfg):
    hcfg = cfg["histogram"]
    nbins = int(hcfg["bins"])
    bmin = float(hcfg["min"])
    bmax = float(hcfg["max"])

    reducer = ee.Reducer.fixedHistogram(
        hcfg["min"], hcfg["max"], hcfg["bins"], False
    ).unweighted()

    info = image.reduceRegion(
        reducer=reducer,
        **_reduction_args(cfg, _window_rectangle(cfg)),
    ).getInfo()

    raw = None
    if isinstance(info, dict):
        if "VV" in info:
            raw = info["VV"]
        elif len(info) == 1:
            raw = next(iter(info.values()))
    elif info is not None:
        raw = info

    counts = [0] * nbins
    if raw is None or raw == []:
        return counts

    if not isinstance(raw, (list, tuple)):
        raise ValueError("malformed histogram result")

    if len(raw) == nbins and all(
        isinstance(v, (int, float)) and not isinstance(v, bool) for v in raw
    ):
        for i, value in enumerate(raw):
            fv = float(value)
            if not math.isfinite(fv) or fv < 0.0:
                raise ValueError("malformed histogram count")
            counts[i] = int(round(fv))
        return counts

    bin_width = (bmax - bmin) / float(nbins)
    for item in raw:
        if not isinstance(item, (list, tuple)) or len(item) != 2:
            raise ValueError("malformed histogram bin")
        left, count = item
        left = float(left)
        count = float(count)
        if (
            not math.isfinite(left)
            or not math.isfinite(count)
            or count < 0.0
        ):
            raise ValueError("malformed histogram value")

        idx = int(round((left - bmin) / bin_width))
        if idx < 0 or idx >= nbins:
            raise ValueError("histogram bin outside configured range")
        counts[idx] = int(round(count))

    return counts


def _empty_masked_image():
    return ee.Image(0).updateMask(ee.Image(0))


def main():
    cfg = json.loads(Path("task.json").read_text(encoding="utf-8"))

    inputs = rio.get_inputs()
    county = inputs["county_mask"]
    waterclass = inputs["jrc_waterclass"]
    valid_obs = inputs["jrc_valid_obs"]

    images = {}
    for date in ("pre", "post"):
        images[date] = (
            ee.Image(cfg[date + "_id"])
            .select("VV")
            .updateMask(county)
        )

    hcfg = cfg["histogram"]
    nbins = int(hcfg["bins"])
    bmin = float(hcfg["min"])
    bmax = float(hcfg["max"])
    bin_edges = [
        bmin + (bmax - bmin) * i / float(nbins)
        for i in range(nbins + 1)
    ]

    date_results = {}
    water = {}

    for date in ("pre", "post"):
        counts = _histogram_counts(images[date], cfg)
        split = kittler_split(counts, bin_edges, cfg["threshold_range"])
        counts_json = [int(c) for c in counts]

        if split["status"] == "OK":
            threshold = float(split["threshold"])
            date_results[date] = {
                "status": "OK",
                "split_index": int(split["split_index"]),
                "threshold": threshold,
                "criterion": float(split["criterion"]),
                "histogram_counts": counts_json,
            }
            water[date] = images[date].lt(threshold)
        else:
            date_results[date] = {
                "status": "NO_VALID_SPLIT",
                "split_index": None,
                "threshold": None,
                "criterion": None,
                "histogram_counts": counts_json,
            }
            water[date] = _empty_masked_image()

    known_waterclass = (
        waterclass.eq(1)
        .Or(waterclass.eq(2))
        .Or(waterclass.eq(3))
        .unmask(0)
    )
    known_masked_with_obs = (
        waterclass.mask()
        .eq(0)
        .And(valid_obs.gt(0))
        .unmask(0)
    )
    known = known_waterclass.Or(known_masked_with_obs).unmask(0)
    permanent = waterclass.eq(3).unmask(0)

    if (
        date_results["pre"]["status"] == "OK"
        and date_results["post"]["status"] == "OK"
    ):
        valid_both = (
            water["post"].mask()
            .And(water["pre"].mask())
        )
        flood = (
            water["post"]
            .And(water["pre"].Not())
            .And(permanent.Not())
            .updateMask(valid_both.And(known))
        )
    else:
        flood = _empty_masked_image()

    outputs = {
        "pre_water": rio.save_raster(water["pre"], "pre_water"),
        "post_water": rio.save_raster(water["post"], "post_water"),
        "flood": rio.save_raster(flood, "flood"),
    }

    dates_ok = all(
        date_results[date]["status"] == "OK"
        for date in ("pre", "post")
    )
    exports_ok = all(
        receipt.get("status") == "completed"
        for receipt in outputs.values()
    )
    top_status = "OK" if dates_ok and exports_ok else "NO_VALID_SPLIT"

    result = {
        "task_id": cfg["task_id"],
        "status": top_status,
        "pre": date_results["pre"],
        "post": date_results["post"],
        "outputs": outputs,
    }

    Path("result.json").write_text(
        json.dumps(result, ensure_ascii=False, allow_nan=False),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
