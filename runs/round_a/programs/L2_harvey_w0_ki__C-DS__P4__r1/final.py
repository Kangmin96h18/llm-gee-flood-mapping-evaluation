"""Task L2: global Kittler pre/post flood workflow (county-masked, frozen 10 m grid)."""

from __future__ import annotations

import json
import math
from pathlib import Path


# ---------------------------------------------------------------------------
# Pure Kittler split (no GEE, no I/O)
# ---------------------------------------------------------------------------
def kittler_split(counts, bin_edges, threshold_range):
    """Kittler minimum-error-threshold split for a fixed histogram.

    counts         : B finite non-negative counts (fractional allowed)
    bin_edges      : B+1 increasing finite bin edges
    threshold_range: inclusive [lo, hi] of admissible split boundaries

    Returns exactly: status, split_index, threshold, criterion.
    """
    try:
        n_bins = len(counts)
    except TypeError:
        raise ValueError("counts must be a sequence")
    try:
        n_edges = len(bin_edges)
    except TypeError:
        raise ValueError("bin_edges must be a sequence")

    if n_bins < 1:
        raise ValueError("at least one bin is required")
    if n_edges != n_bins + 1:
        raise ValueError("bin_edges must contain B+1 entries")

    values = []
    for c in counts:
        if isinstance(c, bool):
            raise ValueError("counts must be numeric, not boolean")
        fv = float(c)
        if not math.isfinite(fv) or fv < 0.0:
            raise ValueError("counts must be finite and non-negative")
        values.append(fv)

    edges = []
    for e in bin_edges:
        if isinstance(e, bool):
            raise ValueError("bin edges must be numeric, not boolean")
        fe = float(e)
        if not math.isfinite(fe):
            raise ValueError("bin edges must be finite")
        edges.append(fe)
    for i in range(1, n_edges):
        if edges[i] <= edges[i - 1]:
            raise ValueError("bin edges must be strictly increasing")

    lo = float(threshold_range[0])
    hi = float(threshold_range[1])

    no_result = {
        "status": "NO_VALID_SPLIT",
        "split_index": None,
        "threshold": None,
        "criterion": None,
    }

    total = math.fsum(values)
    if total <= 0.0:
        return dict(no_result)

    centres = [0.5 * (edges[i] + edges[i + 1]) for i in range(n_bins)]

    candidates = []  # (J, s) in increasing s
    for s in range(n_bins - 1):
        boundary = edges[s + 1]
        if boundary < lo or boundary > hi:
            continue

        c0 = math.fsum(values[0:s + 1])
        c1 = total - c0
        if c0 <= 0.0 or c1 <= 0.0:
            continue

        pos0 = 0
        for i in range(0, s + 1):
            if values[i] > 0.0:
                pos0 += 1
        pos1 = 0
        for i in range(s + 1, n_bins):
            if values[i] > 0.0:
                pos1 += 1
        if pos0 < 2 or pos1 < 2:
            continue

        mean0 = math.fsum(values[i] * centres[i] for i in range(0, s + 1)) / c0
        var0 = math.fsum(values[i] * (centres[i] - mean0) ** 2
                         for i in range(0, s + 1)) / c0
        mean1 = math.fsum(values[i] * centres[i] for i in range(s + 1, n_bins)) / c1
        var1 = math.fsum(values[i] * (centres[i] - mean1) ** 2
                         for i in range(s + 1, n_bins)) / c1
        if var0 <= 0.0 or var1 <= 0.0:
            continue

        p0 = c0 / total
        p1 = c1 / total
        criterion = (1.0
                     + 2.0 * (p0 * 0.5 * math.log(var0) + p1 * 0.5 * math.log(var1))
                     - 2.0 * (p0 * math.log(p0) + p1 * math.log(p1)))
        if not math.isfinite(criterion):
            continue
        candidates.append((criterion, s))

    if not candidates:
        return dict(no_result)

    j_min = min(item[0] for item in candidates)
    chosen = None
    for j, s in candidates:
        if j <= j_min + 1e-12:
            chosen = (j, s)
            break
    if chosen is None:
        chosen = min(candidates, key=lambda item: item[0])

    j, s = chosen
    return {
        "status": "OK",
        "split_index": int(s),
        "threshold": float(edges[s + 1]),
        "criterion": float(j),
    }


# ---------------------------------------------------------------------------
# Histogram transport helpers
# ---------------------------------------------------------------------------
def _to_count(value):
    if isinstance(value, bool):
        raise ValueError("malformed histogram: boolean count")
    if not isinstance(value, (int, float)):
        raise ValueError("malformed histogram: non-numeric count")
    fv = float(value)
    if not math.isfinite(fv):
        raise ValueError("malformed histogram: non-finite count")
    return fv


def _hist_counts(value, n_bins):
    """Convert an EE fixedHistogram payload into exactly n_bins counts."""
    if value is None:
        return [0] * n_bins
    if not isinstance(value, (list, tuple)):
        raise ValueError("malformed histogram payload")
    if len(value) == 0:
        return [0] * n_bins

    counts = []
    for item in value:
        if not isinstance(item, (list, tuple)) or len(item) != 2:
            raise ValueError("malformed histogram bin entry")
        counts.append(_to_count(item[1]))

    if len(counts) != n_bins:
        raise ValueError("malformed histogram: unexpected bin count")
    return counts


def _json_number(value):
    """JSON-safe number: integral values become ints, never NaN/Infinity."""
    fv = float(value)
    if not math.isfinite(fv):
        raise ValueError("non-finite numeric value")
    if fv.is_integer():
        return int(fv)
    return fv


# ---------------------------------------------------------------------------
# Main flow
# ---------------------------------------------------------------------------
def main():
    import ee
    import runner_io_s24

    task = json.loads(Path("task.json").read_text(encoding="utf-8"))

    inputs = runner_io_s24.get_inputs()
    county = inputs["county_mask"]
    waterclass = inputs["jrc_waterclass"]
    valid_obs = inputs["jrc_valid_obs"]

    crs = task["crs"]
    transform = [float(v) for v in task["window_transform"]]
    width = int(task["width"])
    height = int(task["height"])
    a, b, c, d, e, f = transform

    xs = [c, c + a * width, c + b * height, c + a * width + b * height]
    ys = [f, f + d * width, f + e * height, f + d * width + e * height]
    rect = ee.Geometry.Rectangle(
        [min(xs), min(ys), max(xs), max(ys)],
        proj=ee.Projection(crs),
        geodesic=False,
    )

    hist_cfg = task["histogram"]
    h_min = float(hist_cfg["min"])
    h_max = float(hist_cfg["max"])
    n_bins = int(hist_cfg["bins"])
    step = (h_max - h_min) / float(n_bins)
    bin_edges = [h_min + i * step for i in range(n_bins + 1)]
    threshold_range = task["threshold_range"]
    max_pixels = int(task["max_pixels"])
    tile_scale = float(task["tile_scale"])

    county_mask = county.mask()

    pre_vv = ee.Image(task["pre_id"]).select("VV")
    post_vv = ee.Image(task["post_id"]).select("VV")

    def histogram_counts(image):
        masked = image.updateMask(county_mask)
        reducer = ee.Reducer.fixedHistogram(h_min, h_max, n_bins, False).unweighted()
        reduced = masked.reduceRegion(
            reducer=reducer,
            geometry=rect,
            crs=crs,
            crsTransform=transform,
            maxPixels=max_pixels,
            tileScale=tile_scale,
            bestEffort=False,
        )
        info = reduced.getInfo()
        if info is None:
            return [0] * n_bins
        if not isinstance(info, dict):
            raise ValueError("unexpected reduceRegion payload")
        if "VV" in info:
            value = info["VV"]
        else:
            entries = list(info.values())
            if len(entries) != 1:
                raise ValueError("unexpected reduceRegion keys")
            value = entries[0]
        return _hist_counts(value, n_bins)

    pre_counts = histogram_counts(pre_vv)
    post_counts = histogram_counts(post_vv)

    pre_split = kittler_split(pre_counts, bin_edges, threshold_range)
    post_split = kittler_split(post_counts, bin_edges, threshold_range)

    empty = ee.Image.constant(0).updateMask(ee.Image.constant(0)).toInt()

    def water_image(image, split):
        if split["status"] != "OK":
            return empty.rename("water")
        return (image.lt(float(split["threshold"]))
                .updateMask(county_mask)
                .toInt()
                .rename("water"))

    pre_water = water_image(pre_vv, pre_split)
    post_water = water_image(post_vv, post_split)

    # JRC status on the raw, unaltered JRC layers.
    known_values = (waterclass.eq(1).Or(waterclass.eq(2)).Or(waterclass.eq(3)).unmask(0))
    masked_waterclass = waterclass.mask().eq(0)
    positive_obs = valid_obs.gt(0).unmask(0)
    jrc_known = (known_values
                 .Or(masked_waterclass.eq(1).And(positive_obs))
                 .unmask(0)
                 .toInt())
    permanent = waterclass.eq(3).unmask(0).gt(0)

    if pre_split["status"] == "OK" and post_split["status"] == "OK":
        pre_bool = pre_vv.lt(float(pre_split["threshold"]))
        post_bool = post_vv.lt(float(post_split["threshold"]))
        flood = (post_bool
                 .And(pre_bool.Not())
                 .And(permanent.Not())
                 .updateMask(county_mask)
                 .updateMask(jrc_known)
                 .toInt()
                 .rename("flood"))
    else:
        flood = empty.rename("flood")

    outputs = {}
    outputs["pre_water"] = runner_io_s24.save_raster(pre_water, "pre_water")
    outputs["post_water"] = runner_io_s24.save_raster(post_water, "post_water")
    outputs["flood"] = runner_io_s24.save_raster(flood, "flood")

    def date_block(split, counts):
        return {
            "status": split["status"],
            "split_index": (int(split["split_index"])
                            if split["split_index"] is not None else None),
            "threshold": (float(split["threshold"])
                          if split["threshold"] is not None else None),
            "criterion": (float(split["criterion"])
                          if split["criterion"] is not None else None),
            "histogram_counts": [_json_number(v) for v in counts],
        }

    exports_done = all(
        outputs[name].get("status") == "completed"
        for name in ("pre_water", "post_water", "flood")
    )
    both_ok = pre_split["status"] == "OK" and post_split["status"] == "OK"

    result = {
        "task_id": task["task_id"],
        "status": "OK" if (both_ok and exports_done) else "NO_VALID_SPLIT",
        "pre": date_block(pre_split, pre_counts),
        "post": date_block(post_split, post_counts),
        "outputs": {
            "pre_water": outputs["pre_water"],
            "post_water": outputs["post_water"],
            "flood": outputs["flood"],
        },
    }

    Path("result.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
