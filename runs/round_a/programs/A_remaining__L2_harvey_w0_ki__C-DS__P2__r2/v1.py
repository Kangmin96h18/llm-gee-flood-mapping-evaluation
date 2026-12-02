import json
import math
import time
from pathlib import Path

import ee
import runner_io_s24 as rio


def kittler_split(counts, bin_edges, threshold_range):
    """Pure Kittler split helper.

    Parameters are finite nonnegative bin counts, B+1 increasing bin edges,
    and an inclusive [lo, hi] threshold-candidate range.
    """
    counts = [float(v) for v in counts]
    edges = [float(v) for v in bin_edges]
    B = len(counts)

    no_result = {
        "status": "NO_VALID_SPLIT",
        "split_index": None,
        "threshold": None,
        "criterion": None,
    }

    if B < 1 or len(edges) != B + 1:
        return no_result

    total = sum(counts)
    if total <= 0.0:
        return no_result

    lo = float(threshold_range[0])
    hi = float(threshold_range[1])

    centres = [(edges[i] + edges[i + 1]) / 2.0 for i in range(B)]
    candidates = []

    for s in range(B - 1):
        boundary = edges[s + 1]
        if boundary < lo or boundary > hi:
            continue

        left_counts = counts[: s + 1]
        right_counts = counts[s + 1 :]

        n0 = sum(left_counts)
        n1 = sum(right_counts)
        if n0 <= 0.0 or n1 <= 0.0:
            continue

        # Explicit rule: zero variance exactly when fewer than two bins
        # in the class contain a positive count.
        if sum(1 for v in left_counts if v > 0.0) < 2:
            continue
        if sum(1 for v in right_counts if v > 0.0) < 2:
            continue

        mean0 = sum(left_counts[i] * centres[i] for i in range(s + 1)) / n0
        mean1 = (
            sum(
                right_counts[i] * centres[s + 1 + i]
                for i in range(B - s - 1)
            )
            / n1
        )

        var0 = (
            sum(
                left_counts[i] * (centres[i] - mean0) ** 2
                for i in range(s + 1)
            )
            / n0
        )
        var1 = (
            sum(
                right_counts[i] * (centres[s + 1 + i] - mean1) ** 2
                for i in range(B - s - 1)
            )
            / n1
        )

        sigma0 = math.sqrt(var0)
        sigma1 = math.sqrt(var1)

        p0 = n0 / total
        p1 = n1 / total

        criterion = (
            1.0
            + 2.0 * (p0 * math.log(sigma0) + p1 * math.log(sigma1))
            - 2.0 * (p0 * math.log(p0) + p1 * math.log(p1))
        )

        candidates.append((s, criterion, boundary))

    if not candidates:
        return no_result

    min_criterion = min(c[1] for c in candidates)
    for s, criterion, boundary in candidates:
        if criterion <= min_criterion + 1e-12:
            return {
                "status": "OK",
                "split_index": int(s),
                "threshold": float(boundary),
                "criterion": float(criterion),
            }

    return no_result


def _window_rectangle(cfg):
    a, b, c, d, e, f = cfg["window_transform"]
    width = cfg["width"]
    height = cfg["height"]

    xs = [c, c + a * width, c + b * height, c + a * width + b * height]
    ys = [f, f + d * width, f + e * height, f + d * width + e * height]

    return ee.Geometry.Rectangle(
        [min(xs), min(ys), max(xs), max(ys)],
        proj=ee.Projection(cfg["crs"]),
        geodesic=False,
    )


def _parse_histogram(raw, min_value, max_value, bins):
    counts = [0] * bins

    if raw is None:
        return counts
    if not isinstance(raw, list):
        raise ValueError("malformed non-empty histogram")
    if len(raw) == 0:
        return counts

    step = (float(max_value) - float(min_value)) / float(bins)

    for item in raw:
        if not isinstance(item, (list, tuple)) or len(item) != 2:
            raise ValueError("malformed histogram entry")
        left, count = item
        if left is None or count is None:
            raise ValueError("malformed histogram entry")

        left = float(left)
        count = float(count)
        if not math.isfinite(left) or not math.isfinite(count) or count < 0.0:
            raise ValueError("malformed histogram value")

        index = int(round((left - float(min_value)) / step))
        if index < 0 or index >= bins:
            raise ValueError("histogram bucket outside declared range")

        counts[index] = int(round(count))

    return counts


def _histogram_counts(image, rectangle, cfg):
    hist_cfg = cfg["histogram"]
    reducer = ee.Reducer.fixedHistogram(
        hist_cfg["min"],
        hist_cfg["max"],
        hist_cfg["bins"],
        False,
    ).unweighted()

    info = image.reduceRegion(
        reducer=reducer,
        geometry=rectangle,
        crs=cfg["crs"],
        crsTransform=cfg["window_transform"],
        maxPixels=cfg["max_pixels"],
        tileScale=cfg["tile_scale"],
        bestEffort=False,
    ).getInfo()

    if info is None:
        raw = None
    elif isinstance(info, dict):
        raw = info.get("VV")
    else:
        raise ValueError("malformed reduceRegion result")

    return _parse_histogram(
        raw,
        hist_cfg["min"],
        hist_cfg["max"],
        hist_cfg["bins"],
    )


def _empty_binary_image(name):
    return ee.Image(0).updateMask(ee.Image(0)).rename(name)


def _save_with_retry(image, name, attempts=8):
    last = None
    for i in range(attempts):
        try:
            return rio.save_raster(image, name)
        except Exception as exc:  # transient server/network errors
            last = exc
            try:
                time.sleep(min(3 * (i + 1), 25))
            except Exception:
                pass
    raise last


def main():
    cfg = json.loads(Path("task.json").read_text(encoding="utf-8"))

    inputs = rio.get_inputs()
    county = inputs["county_mask"]
    waterclass = inputs["jrc_waterclass"]
    valid_obs = inputs["jrc_valid_obs"]

    rectangle = _window_rectangle(cfg)

    pre_vv = ee.Image(cfg["pre_id"]).select("VV").updateMask(county)
    post_vv = ee.Image(cfg["post_id"]).select("VV").updateMask(county)

    pre_counts = _histogram_counts(pre_vv, rectangle, cfg)
    post_counts = _histogram_counts(post_vv, rectangle, cfg)

    hist_cfg = cfg["histogram"]
    edges = [
        hist_cfg["min"]
        + i * (hist_cfg["max"] - hist_cfg["min"]) / hist_cfg["bins"]
        for i in range(hist_cfg["bins"] + 1)
    ]

    pre_split = kittler_split(pre_counts, edges, cfg["threshold_range"])
    post_split = kittler_split(post_counts, edges, cfg["threshold_range"])

    pre_result = {
        "status": pre_split["status"],
        "split_index": pre_split["split_index"],
        "threshold": pre_split["threshold"],
        "criterion": pre_split["criterion"],
        "histogram_counts": pre_counts,
    }
    post_result = {
        "status": post_split["status"],
        "split_index": post_split["split_index"],
        "threshold": post_split["threshold"],
        "criterion": post_split["criterion"],
        "histogram_counts": post_counts,
    }

    if pre_split["status"] == "OK":
        pre_water = pre_vv.lt(float(pre_split["threshold"])).rename("pre_water")
    else:
        pre_water = _empty_binary_image("pre_water")

    if post_split["status"] == "OK":
        post_water = post_vv.lt(float(post_split["threshold"])).rename("post_water")
    else:
        post_water = _empty_binary_image("post_water")

    permanent = waterclass.eq(3).unmask(0)

    class_known = (
        waterclass.eq(1)
        .Or(waterclass.eq(2))
        .Or(waterclass.eq(3))
        .unmask(0)
    )
    masked_but_observed = (
        waterclass.mask()
        .Not()
        .And(valid_obs.gt(0).unmask(0))
        .unmask(0)
    )
    jrc_known = class_known.Or(masked_but_observed).unmask(0)

    both_ok = (
        pre_split["status"] == "OK"
        and post_split["status"] == "OK"
    )

    if both_ok:
        flood = (
            post_water.And(pre_water.Not())
            .And(permanent.Not())
            .updateMask(jrc_known)
            .rename("flood")
        )
    else:
        flood = _empty_binary_image("flood")

    outputs = {
        "pre_water": _save_with_retry(pre_water, "pre_water"),
        "post_water": _save_with_retry(post_water, "post_water"),
        "flood": _save_with_retry(flood, "flood"),
    }

    exports_completed = all(
        receipt.get("status") == "completed"
        for receipt in outputs.values()
    )

    top_status = (
        "OK"
        if both_ok and exports_completed
        else "NO_VALID_SPLIT"
    )

    result = {
        "task_id": cfg["task_id"],
        "status": top_status,
        "pre": pre_result,
        "post": post_result,
        "outputs": outputs,
    }

    Path("result.json").write_text(
        json.dumps(result, allow_nan=False),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
