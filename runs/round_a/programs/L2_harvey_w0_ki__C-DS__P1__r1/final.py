import json
import math
from pathlib import Path

import ee

import runner_io_s24


def kittler_split(counts, bin_edges, threshold_range):
    """Pure Kittler split computation (no GEE, no I/O).

    Parameters
    ----------
    counts : sequence of B finite non-negative numbers
    bin_edges : sequence of B+1 finite increasing numbers
    threshold_range : (lo, hi) inclusive candidate-threshold bounds

    Returns a dict with exactly: status, split_index, threshold, criterion.
    """
    no_result = {
        "status": "NO_VALID_SPLIT",
        "split_index": None,
        "threshold": None,
        "criterion": None,
    }

    try:
        B = len(counts)
        E = len(bin_edges)
    except TypeError:
        return no_result

    if B < 1 or E != B + 1:
        return no_result

    cnts = []
    for c in counts:
        v = float(c)
        if not math.isfinite(v) or v < 0.0:
            return no_result
        cnts.append(v)

    edges = []
    for e in bin_edges:
        v = float(e)
        if not math.isfinite(v):
            return no_result
        edges.append(v)

    lo = float(threshold_range[0])
    hi = float(threshold_range[1])

    total = 0.0
    for c in cnts:
        total += c
    if not math.isfinite(total) or total <= 0.0:
        return no_result

    centers = [(edges[i] + edges[i + 1]) * 0.5 for i in range(B)]

    results = []  # (s, J) in ascending s order

    for s in range(B - 1):
        # candidate boundary is bin_edges[s+1]
        if not (lo <= edges[s + 1] <= hi):
            continue

        # class 0 = bins 0..s ; class 1 = bins s+1..B-1
        w0 = 0.0
        n0 = 0
        for i in range(0, s + 1):
            w0 += cnts[i]
            if cnts[i] > 0.0:
                n0 += 1

        w1 = total - w0
        if w0 <= 0.0 or w1 <= 0.0:
            continue

        n1 = 0
        for i in range(s + 1, B):
            if cnts[i] > 0.0:
                n1 += 1

        # A class has zero variance exactly when fewer than two of its
        # bins have a positive count.
        if n0 < 2 or n1 < 2:
            continue

        m0 = 0.0
        for i in range(0, s + 1):
            m0 += cnts[i] * centers[i]
        m0 /= w0

        m1 = 0.0
        for i in range(s + 1, B):
            m1 += cnts[i] * centers[i]
        m1 /= w1

        v0 = 0.0
        for i in range(0, s + 1):
            d = centers[i] - m0
            v0 += cnts[i] * d * d
        v0 /= w0

        v1 = 0.0
        for i in range(s + 1, B):
            d = centers[i] - m1
            v1 += cnts[i] * d * d
        v1 /= w1

        if not (v0 > 0.0 and v1 > 0.0):
            continue

        sigma0 = math.sqrt(v0)
        sigma1 = math.sqrt(v1)

        P0 = w0 / total
        P1 = w1 / total

        J = (
            1.0
            + 2.0 * (P0 * math.log(sigma0) + P1 * math.log(sigma1))
            - 2.0 * (P0 * math.log(P0) + P1 * math.log(P1))
        )

        if not math.isfinite(J):
            continue

        results.append((s, J))

    if not results:
        return no_result

    J_min = results[0][1]
    for _, J in results:
        if J < J_min:
            J_min = J

    chosen_s = None
    chosen_J = None
    for s, J in results:
        if J <= J_min + 1e-12:
            chosen_s = s
            chosen_J = J
            break

    if chosen_s is None:
        return no_result

    return {
        "status": "OK",
        "split_index": int(chosen_s),
        "threshold": float(edges[chosen_s + 1]),
        "criterion": float(chosen_J),
    }


def _window_rectangle(task):
    """Axis-aligned window rectangle in the frozen affine grid."""
    a, b, c, d, e, f = (float(v) for v in task["window_transform"])
    width = float(task["width"])
    height = float(task["height"])

    xs = [c, c + a * width, c + b * height, c + a * width + b * height]
    ys = [f, f + d * width, f + e * height, f + d * width + e * height]

    coords = [min(xs), min(ys), max(xs), max(ys)]
    return ee.Geometry.Rectangle(
        coords,
        proj=ee.Projection(task["crs"]),
        geodesic=False,
    )


def _histogram_counts(image, rect, task, band_name):
    """Reduce one date over the window using the required fixed histogram."""
    bins = int(task["histogram"]["bins"])
    reducer = ee.Reducer.fixedHistogram(
        float(task["histogram"]["min"]),
        float(task["histogram"]["max"]),
        bins,
        False,
    ).unweighted()

    result = image.reduceRegion(
        reducer=reducer,
        geometry=rect,
        crs=task["crs"],
        crsTransform=task["window_transform"],
        maxPixels=task["max_pixels"],
        tileScale=task["tile_scale"],
        bestEffort=False,
    )

    info = result.getInfo()

    value = None
    if isinstance(info, dict):
        value = info.get(band_name)

    if value is None:
        return [0.0] * bins

    if not isinstance(value, (list, tuple)):
        raise ValueError("malformed non-empty histogram result")

    if len(value) == 0:
        return [0.0] * bins

    if len(value) != bins:
        raise ValueError("malformed histogram result length")

    out = []
    for pair in value:
        if not isinstance(pair, (list, tuple)) or len(pair) < 2:
            raise ValueError("malformed histogram pair")
        count = pair[1]
        if isinstance(count, bool) or not isinstance(count, (int, float)):
            raise ValueError("malformed histogram count")
        count = float(count)
        if not math.isfinite(count) or count < 0.0:
            raise ValueError("malformed histogram count")
        out.append(count)

    return out


def _empty_output():
    """A one-band image that is masked everywhere (unknown)."""
    return ee.Image.constant(0).updateMask(ee.Image.constant(0))


def main():
    task = json.loads(Path("task.json").read_text(encoding="utf-8"))

    inputs = runner_io_s24.get_inputs()
    county = inputs["county_mask"]
    jrc_wc = inputs["jrc_waterclass"]
    jrc_obs = inputs["jrc_valid_obs"]

    bins = int(task["histogram"]["bins"])
    h_min = float(task["histogram"]["min"])
    h_max = float(task["histogram"]["max"])
    bin_edges = [h_min + i * (h_max - h_min) / bins for i in range(bins + 1)]
    threshold_range = task["threshold_range"]

    rect = _window_rectangle(task)

    pre_img = ee.Image(task["pre_id"]).select("VV")
    post_img = ee.Image(task["post_id"]).select("VV")

    # Histogram domain: county AND the date's VV observation mask.
    pre_hist_img = pre_img.updateMask(county)
    post_hist_img = post_img.updateMask(county)

    pre_counts = _histogram_counts(pre_hist_img, rect, task, "VV")
    post_counts = _histogram_counts(post_hist_img, rect, task, "VV")

    pre_res = kittler_split(pre_counts, bin_edges, threshold_range)
    post_res = kittler_split(post_counts, bin_edges, threshold_range)

    pre_ok = pre_res["status"] == "OK"
    post_ok = post_res["status"] == "OK"

    county_bool = county.unmask(0).eq(1)

    if pre_ok:
        pre_w = pre_img.lt(float(pre_res["threshold"]))
        pre_water = pre_w.updateMask(county_bool)
    else:
        pre_w = None
        pre_water = _empty_output()

    if post_ok:
        post_w = post_img.lt(float(post_res["threshold"]))
        post_water = post_w.updateMask(county_bool)
    else:
        post_w = None
        post_water = _empty_output()

    if pre_ok and post_ok:
        # JRC known = waterClass in {1,2,3} OR (waterClass masked AND valid_obs > 0)
        wc_masked = jrc_wc.mask().eq(0)
        obs_positive = jrc_obs.gt(0).unmask(0)
        wc_known = jrc_wc.gte(1).And(jrc_wc.lte(3)).unmask(0)
        obs_known = wc_masked.And(obs_positive)
        known = wc_known.Or(obs_known)

        permanent = jrc_wc.eq(3).unmask(0)

        flood_value = (
            post_w.unmask(0).eq(1)
            .And(pre_w.unmask(0).eq(0))
            .And(permanent.eq(0))
        )

        flood_mask = (
            county_bool
            .And(pre_img.mask())
            .And(post_img.mask())
            .And(known)
        )

        flood = flood_value.updateMask(flood_mask)
    else:
        flood = _empty_output()

    r_pre = runner_io_s24.save_raster(pre_water, "pre_water")
    r_post = runner_io_s24.save_raster(post_water, "post_water")
    r_flood = runner_io_s24.save_raster(flood, "flood")

    def date_entry(res, counts):
        return {
            "status": res["status"],
            "split_index": res["split_index"],
            "threshold": res["threshold"],
            "criterion": res["criterion"],
            "histogram_counts": [int(round(c)) for c in counts],
        }

    exports_ok = (
        r_pre.get("status") == "completed"
        and r_post.get("status") == "completed"
        and r_flood.get("status") == "completed"
    )
    top_ok = pre_ok and post_ok and exports_ok

    result = {
        "task_id": task["task_id"],
        "status": "OK" if top_ok else "NO_VALID_SPLIT",
        "pre": date_entry(pre_res, pre_counts),
        "post": date_entry(post_res, post_counts),
        "outputs": {
            "pre_water": r_pre,
            "post_water": r_post,
            "flood": r_flood,
        },
    }

    Path("result.json").write_text(
        json.dumps(result, allow_nan=False),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
