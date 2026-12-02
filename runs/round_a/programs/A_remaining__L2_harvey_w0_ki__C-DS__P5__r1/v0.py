"""L2 global Kittler pre/post flood workflow.

Reads task.json, reduces one fixed histogram per Sentinel-1 date over the frozen
window rectangle, applies a pure Kittler minimum-error-threshold split, derives
water/flood masks and exports the three allowed rasters through the runner
helper.  Importing this module performs no Earth Engine work.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

_NO_SPLIT = {
    "status": "NO_VALID_SPLIT",
    "split_index": None,
    "threshold": None,
    "criterion": None,
}


def kittler_split(counts, bin_edges, threshold_range):
    """Kittler minimum-error-threshold split over a fixed histogram (pure).

    counts         : B finite non-negative counts (fractional allowed)
    bin_edges      : B + 1 strictly increasing finite bin edges
    threshold_range: inclusive (lo, hi) candidate range on bin_edges[s + 1]

    Returns a dict with exactly status, split_index, threshold, criterion.
    """
    count_values = [float(c) for c in counts]
    edge_values = [float(e) for e in bin_edges]
    n_bins = len(count_values)

    if n_bins < 1 or len(edge_values) != n_bins + 1:
        raise ValueError("bin_edges must contain len(counts) + 1 entries")
    for c in count_values:
        if not math.isfinite(c) or c < 0.0:
            raise ValueError("counts must be finite and non-negative")
    for e in edge_values:
        if not math.isfinite(e):
            raise ValueError("bin edges must be finite")
    for i in range(n_bins):
        if not edge_values[i] < edge_values[i + 1]:
            raise ValueError("bin edges must be strictly increasing")
    if len(threshold_range) != 2:
        raise ValueError("threshold_range must provide two bounds")
    lo = float(threshold_range[0])
    hi = float(threshold_range[1])
    if not (math.isfinite(lo) and math.isfinite(hi)):
        raise ValueError("threshold bounds must be finite")

    total = math.fsum(count_values)
    if n_bins < 2 or total <= 0.0:
        return dict(_NO_SPLIT)

    centres = [(edge_values[i] + edge_values[i + 1]) / 2.0 for i in range(n_bins)]
    considered = []
    for s in range(n_bins - 1):
        boundary = edge_values[s + 1]
        if boundary < lo or boundary > hi:
            continue
        left = count_values[: s + 1]
        right = count_values[s + 1:]
        n0 = math.fsum(left)
        n1 = math.fsum(right)
        if n0 <= 0.0 or n1 <= 0.0:
            continue
        # A class has zero variance exactly when fewer than two of its bins
        # hold a positive count (population variance, no sample correction).
        if sum(1 for c in left if c > 0.0) < 2:
            continue
        if sum(1 for c in right if c > 0.0) < 2:
            continue
        mu0 = math.fsum(c * centres[i] for i, c in enumerate(left)) / n0
        mu1 = math.fsum(c * centres[s + 1 + i] for i, c in enumerate(right)) / n1
        var0 = math.fsum(c * (centres[i] - mu0) ** 2 for i, c in enumerate(left)) / n0
        var1 = math.fsum(c * (centres[s + 1 + i] - mu1) ** 2 for i, c in enumerate(right)) / n1
        if not (var0 > 0.0 and var1 > 0.0):
            continue
        p0 = n0 / total
        p1 = n1 / total
        criterion = (1.0
                     + 2.0 * (p0 * math.log(math.sqrt(var0)) + p1 * math.log(math.sqrt(var1)))
                     - 2.0 * (p0 * math.log(p0) + p1 * math.log(p1)))
        if not math.isfinite(criterion):
            continue
        considered.append((s, boundary, criterion))

    if not considered:
        return dict(_NO_SPLIT)

    best = min(c for _, _, c in considered)
    for s, boundary, criterion in considered:
        if criterion <= best + 1e-12:
            return {
                "status": "OK",
                "split_index": int(s),
                "threshold": float(boundary),
                "criterion": float(criterion),
            }
    return dict(_NO_SPLIT)


def _histogram_counts(raw, hist_min, hist_max, n_bins):
    """Turn a fixedHistogram payload into n_bins counts (missing bins -> 0)."""
    step = (hist_max - hist_min) / float(n_bins)
    counts = [0] * n_bins
    if raw is None:
        return counts
    if isinstance(raw, dict):
        if not raw:
            return counts
        raise ValueError("unexpected histogram payload")
    pairs = list(raw)
    if not pairs:
        return counts
    tolerance = abs(step) * 1e-3
    seen = set()
    for pair in pairs:
        if not isinstance(pair, (list, tuple)) or len(pair) != 2:
            raise ValueError("malformed histogram entry")
        left = float(pair[0])
        count = float(pair[1])
        if not math.isfinite(left) or not math.isfinite(count) or count < 0.0:
            raise ValueError("malformed histogram value")
        index = int(round((left - hist_min) / step))
        if index < 0 or index >= n_bins:
            raise ValueError("histogram bin outside the fixed range")
        if abs((hist_min + index * step) - left) > tolerance:
            raise ValueError("histogram bin edge mismatch")
        if index in seen:
            raise ValueError("duplicate histogram bin")
        seen.add(index)
        counts[index] = int(count) if count.is_integer() else count
    return counts


def _masks_all_false(ee):
    """A one-band image that is entirely masked."""
    return ee.Image(0).updateMask(ee.Image(0))


def main():
    import ee
    import runner_io_s24 as rio

    cfg = json.loads(Path("task.json").read_text(encoding="utf-8"))
    inputs = rio.get_inputs()
    county = inputs["county_mask"]
    waterclass = inputs["jrc_waterclass"]
    valid_obs = inputs["jrc_valid_obs"]

    crs = cfg["crs"]
    transform = [float(v) for v in cfg["window_transform"]]
    width = int(cfg["width"])
    height = int(cfg["height"])
    max_pixels = int(cfg.get("max_pixels", 100000000))
    tile_scale = cfg.get("tile_scale", cfg.get("tileScale", 4))
    tile_scale = int(tile_scale) if float(tile_scale).is_integer() else float(tile_scale)

    hist_cfg = cfg["histogram"]
    hist_min = float(hist_cfg["min"])
    hist_max = float(hist_cfg["max"])
    n_bins = int(hist_cfg["bins"])
    bin_edges = [hist_min + i * ((hist_max - hist_min) / float(n_bins))
                 for i in range(n_bins + 1)]
    lo = float(cfg["threshold_range"][0])
    hi = float(cfg["threshold_range"][1])

    a, b, c, d, e, f = transform
    xs = [c, c + a * width, c + b * height, c + a * width + b * height]
    ys = [f, f + d * width, f + e * height, f + d * width + e * height]
    rectangle = ee.Geometry.Rectangle(
        [min(xs), min(ys), max(xs), max(ys)],
        proj=ee.Projection(crs),
        geodesic=False,
    )

    reducer = ee.Reducer.fixedHistogram(hist_min, hist_max, n_bins, False).unweighted()

    images = {}
    histograms = {}
    date_results = {}
    for key in ("pre", "post"):
        scene = ee.Image(cfg[key + "_id"]).select("VV").toDouble()
        image = scene.updateMask(county)
        images[key] = image
        stats = image.reduceRegion(
            reducer=reducer,
            geometry=rectangle,
            crs=crs,
            crsTransform=transform,
            maxPixels=max_pixels,
            tileScale=tile_scale,
            bestEffort=False,
        ).getInfo()
        raw = stats.get("VV") if isinstance(stats, dict) else None
        counts = _histogram_counts(raw, hist_min, hist_max, n_bins)
        histograms[key] = counts
        date_results[key] = kittler_split(counts, bin_edges, (lo, hi))

    waters = {}
    for key in ("pre", "post"):
        result = date_results[key]
        if result["status"] == "OK":
            waters[key] = images[key].lt(float(result["threshold"])).rename(key + "_water")
        else:
            waters[key] = _masks_all_false(ee).rename(key + "_water")

    # JRC knownness / permanent water, kept as explicit 0/1 masks.
    in_class = (waterclass.eq(1).Or(waterclass.eq(2)).Or(waterclass.eq(3)).unmask(0))
    class_masked = waterclass.mask().unmask(0).eq(0)
    observed = valid_obs.gt(0).unmask(0)
    known = in_class.Or(class_masked.And(observed)).unmask(0).gt(0)
    permanent = waterclass.eq(3).unmask(0).gt(0)

    both_ok = (date_results["pre"]["status"] == "OK"
               and date_results["post"]["status"] == "OK")
    if both_ok:
        pre_water = waters["pre"].unmask(0).gt(0)
        post_water = waters["post"].unmask(0).gt(0)
        flood_values = (post_water
                        .And(pre_water.Not())
                        .And(permanent.Not()))
        domain = (images["pre"].mask().gt(0)
                  .And(images["post"].mask().gt(0))
                  .And(known))
        flood = flood_values.unmask(0).updateMask(domain).rename("flood")
    else:
        flood = _masks_all_false(ee).rename("flood")

    outputs = {
        "pre_water": rio.save_raster(waters["pre"], "pre_water"),
        "post_water": rio.save_raster(waters["post"], "post_water"),
        "flood": rio.save_raster(flood, "flood"),
    }

    def date_block(key):
        result = date_results[key]
        return {
            "status": result["status"],
            "split_index": None if result["split_index"] is None else int(result["split_index"]),
            "threshold": None if result["threshold"] is None else float(result["threshold"]),
            "criterion": None if result["criterion"] is None else float(result["criterion"]),
            "histogram_counts": list(histograms[key]),
        }

    exports_ok = all(
        isinstance(receipt, dict) and receipt.get("status") == "completed"
        for receipt in outputs.values()
    )
    status = "OK" if (both_ok and exports_ok) else "NO_VALID_SPLIT"

    result = {
        "task_id": cfg["task_id"],
        "status": status,
        "pre": date_block("pre"),
        "post": date_block("post"),
        "outputs": outputs,
    }
    Path("result.json").write_text(
        json.dumps(result, allow_nan=False, ensure_ascii=False), encoding="utf-8"
    )
    print("L2_DONE", cfg["task_id"], status)


if __name__ == "__main__":
    main()
