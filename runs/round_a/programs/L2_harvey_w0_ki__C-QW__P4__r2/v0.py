"""L2 Kittler pre/post flood workflow (solution.py).

Importing this module is inert: it does not initialise Earth Engine and
performs no file/network I/O at import time.  The workflow runs only under
``if __name__ == "__main__":``.

The pure top-level function ``kittler_split(counts, bin_edges,
threshold_range)`` implements the Kittler-Illingworth minimum-error
criterion on a fixed histogram; the main flow feeds it the actual GEE
reduction results and uses its return values for the classification and
for result.json.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

_TIE = 1e-12


def kittler_split(counts, bin_edges, threshold_range):
    """Kittler-Illingworth minimum-error split of a fixed histogram.

    Parameters
    ----------
    counts : sequence of B finite nonnegative numbers (fractional allowed)
    bin_edges : sequence of B+1 strictly increasing finite numbers
    threshold_range : inclusive [lo, hi] range for candidate edges[s+1]

    Returns
    -------
    dict with exactly the keys status, split_index, threshold, criterion.
    "OK" carries the zero-based split index s (last bin of class 0),
    threshold = bin_edges[s+1] and criterion = J at that split;
    "NO_VALID_SPLIT" carries None for all three numerical fields.

    Pure: no Earth Engine calls, no file or network I/O.
    """
    c = [float(x) for x in counts]
    edges = [float(x) for x in bin_edges]
    B = len(c)
    if B < 1:
        raise ValueError("counts must contain at least one bin")
    if len(edges) != B + 1:
        raise ValueError("bin_edges must contain len(counts) + 1 values")
    for x in c:
        if not math.isfinite(x) or x < 0.0:
            raise ValueError("counts must be finite and nonnegative")
    for x in edges:
        if not math.isfinite(x):
            raise ValueError("bin_edges must be finite")
    for i in range(B):
        if edges[i + 1] <= edges[i]:
            raise ValueError("bin_edges must be increasing")

    lo = float(threshold_range[0])
    hi = float(threshold_range[1])

    centers = [(edges[i] + edges[i + 1]) * 0.5 for i in range(B)]
    total = math.fsum(c)

    candidates = []
    for s in range(B - 1):
        thr = edges[s + 1]
        if not (lo <= thr <= hi):
            continue
        c0 = c[: s + 1]
        c1 = c[s + 1:]
        x0 = centers[: s + 1]
        x1 = centers[s + 1:]
        n0 = math.fsum(c0)
        n1 = math.fsum(c1)
        if n0 <= 0.0 or n1 <= 0.0:
            continue  # empty class
        # A class has zero (non-positive) variance exactly when fewer than
        # two of its bins have a positive count; decide this combinatorially,
        # never by testing a floating-point variance against zero.
        if sum(1 for x in c0 if x > 0.0) < 2:
            continue
        if sum(1 for x in c1 if x > 0.0) < 2:
            continue
        P0 = n0 / total
        P1 = n1 / total
        m0 = math.fsum(ci * xi for ci, xi in zip(c0, x0)) / n0
        m1 = math.fsum(ci * xi for ci, xi in zip(c1, x1)) / n1
        # population variance (no sample-variance correction)
        v0 = math.fsum(ci * (xi - m0) ** 2 for ci, xi in zip(c0, x0)) / n0
        v1 = math.fsum(ci * (xi - m1) ** 2 for ci, xi in zip(c1, x1)) / n1
        if not (math.isfinite(v0) and math.isfinite(v1)) or v0 <= 0.0 or v1 <= 0.0:
            continue  # numerical underflow guard only; rule above decides
        sig0 = math.sqrt(v0)
        sig1 = math.sqrt(v1)
        J = (1.0
             + 2.0 * (P0 * math.log(sig0) + P1 * math.log(sig1))
             - 2.0 * (P0 * math.log(P0) + P1 * math.log(P1)))
        if not math.isfinite(J):
            continue
        candidates.append((s, thr, J))

    if not candidates:
        return {"status": "NO_VALID_SPLIT", "split_index": None,
                "threshold": None, "criterion": None}
    j_min = min(J for (_, _, J) in candidates)
    for (s, thr, J) in candidates:  # ascending s -> smallest s within tolerance
        if J <= j_min + _TIE:
            return {"status": "OK", "split_index": int(s),
                    "threshold": float(thr), "criterion": float(J)}
    return {"status": "NO_VALID_SPLIT", "split_index": None,
            "threshold": None, "criterion": None}


def _histogram_counts(payload, n_bins):
    """Extract per-bin counts from a reduceRegion fixedHistogram payload.

    Missing/null/empty reduction results yield n_bins zero counts; a
    malformed non-empty histogram raises ValueError.
    """
    zeros = [0.0] * n_bins
    data = payload
    if isinstance(data, dict):
        if len(data) == 0:
            return zeros
        if len(data) == 1:
            data = next(iter(data.values()))
        else:
            matches = [v for k, v in data.items() if "fixedHistogram" in k]
            if len(matches) != 1:
                raise ValueError("malformed histogram reduction result")
            data = matches[0]
    if data is None:
        return zeros
    if not isinstance(data, (list, tuple)):
        raise ValueError("malformed histogram payload")
    if len(data) == 0:
        return zeros
    if len(data) != n_bins:
        raise ValueError("malformed histogram: wrong number of rows")
    counts = []
    for row in data:
        if isinstance(row, (list, tuple)):
            if len(row) != 2:
                raise ValueError("malformed histogram row")
            counts.append(float(row[1]))
        elif isinstance(row, (int, float)) and not isinstance(row, bool):
            counts.append(float(row))
        else:
            raise ValueError("malformed histogram row")
    for x in counts:
        if not math.isfinite(x) or x < 0.0:
            raise ValueError("malformed histogram counts")
    return counts


def main():
    import ee
    import runner_io_s24

    task = json.loads(Path("task.json").read_text(encoding="utf-8"))

    # Must precede any other Earth Engine call; initialises the project.
    inputs = runner_io_s24.get_inputs()
    county = inputs["county_mask"]
    jrc_wc = inputs["jrc_waterclass"]
    jrc_obs = inputs["jrc_valid_obs"]

    hist_cfg = task["histogram"]
    n_bins = int(hist_cfg["bins"])
    hmin = float(hist_cfg["min"])
    hmax = float(hist_cfg["max"])
    bin_edges = [hmin + i * (hmax - hmin) / n_bins for i in range(n_bins + 1)]
    threshold_range = task["threshold_range"]

    # Window rectangle from the frozen affine grid (axis-aligned, exact).
    a, b, c0, d, e, f0 = [float(t) for t in task["window_transform"]]
    width = int(task["width"])
    height = int(task["height"])
    xs = [c0, c0 + a * width, c0 + b * height, c0 + a * width + b * height]
    ys = [f0, f0 + d * width, f0 + e * height, f0 + d * width + e * height]
    window_rect = ee.Geometry.Rectangle(
        [min(xs), min(ys), max(xs), max(ys)],
        proj=ee.Projection(task["crs"]), geodesic=False)

    reducer = ee.Reducer.fixedHistogram(
        hist_cfg["min"], hist_cfg["max"], n_bins, False).unweighted()
    county01 = county.mask()  # unmasked 0/1 image

    dates = {}
    for key, scene_id in (("pre", task["pre_id"]), ("post", task["post_id"])):
        vv = ee.Image(scene_id).select("VV")  # already dB; preserve its mask
        payload = vv.updateMask(county01).reduceRegion(
            reducer=reducer,
            geometry=window_rect,
            crs=task["crs"],
            crsTransform=task["window_transform"],
            maxPixels=task["max_pixels"],
            tileScale=task["tile_scale"],
            bestEffort=False,
        ).getInfo()
        counts = _histogram_counts(payload, n_bins)
        split = kittler_split(counts, bin_edges, threshold_range)
        dates[key] = {"vv": vv, "counts": counts, "split": split}
        print("[solution] {}: status={} split_index={} threshold={} criterion={}"
              .format(key, split["status"], split["split_index"],
                      split["threshold"], split["criterion"]))

    pre_ok = dates["pre"]["split"]["status"] == "OK"
    post_ok = dates["post"]["split"]["status"] == "OK"

    # JRC known = waterClass in {1,2,3} OR (waterClass masked AND valid_obs>0).
    # Explicit 0 and masked-without-observations remain unknown.
    explicit_known = jrc_wc.eq(1).Or(jrc_wc.eq(2)).Or(jrc_wc.eq(3)).unmask(0)
    obs_known = jrc_wc.mask().Not().And(jrc_obs.gt(0).unmask(0))
    jrc_known = explicit_known.Or(obs_known)   # unmasked 0/1
    permanent = jrc_wc.eq(3).unmask(0)         # unmasked 0/1, permanent water

    def masked_blank():
        return ee.Image.constant(0).updateMask(ee.Image.constant(0))

    def water_image(key):
        entry = dates[key]
        if entry["split"]["status"] != "OK":
            return masked_blank()  # entirely masked inside the county
        vv = entry["vv"]
        # water = VV < threshold (equality is non-water), defined on every
        # county pixel where this date's VV observation is valid.
        return vv.lt(entry["split"]["threshold"]).updateMask(vv.mask().And(county01))

    pre_water = water_image("pre")
    post_water = water_image("post")

    if pre_ok and post_ok:
        pre_vv = dates["pre"]["vv"]
        post_vv = dates["post"]["vv"]
        flood_mask = (county01.And(pre_vv.mask()).And(post_vv.mask())
                      .And(jrc_known))
        pre_lt = pre_vv.lt(dates["pre"]["split"]["threshold"])
        post_lt = post_vv.lt(dates["post"]["split"]["threshold"])
        flood_value = post_lt.And(pre_lt.Not()).And(permanent.Not()).unmask(0)
        flood = flood_value.updateMask(flood_mask)
    else:
        flood = masked_blank()

    receipts = {
        "pre_water": runner_io_s24.save_raster(pre_water, "pre_water"),
        "post_water": runner_io_s24.save_raster(post_water, "post_water"),
        "flood": runner_io_s24.save_raster(flood, "flood"),
    }

    def date_result(key):
        entry = dates[key]
        split = entry["split"]
        counts_out = []
        for x in entry["counts"]:
            x = float(x)
            counts_out.append(int(x) if x.is_integer() else x)
        return {
            "status": split["status"],
            "split_index": (None if split["split_index"] is None
                            else int(split["split_index"])),
            "threshold": (None if split["threshold"] is None
                          else float(split["threshold"])),
            "criterion": (None if split["criterion"] is None
                          else float(split["criterion"])),
            "histogram_counts": counts_out,
        }

    result = {
        "task_id": task["task_id"],
        "status": "OK" if (pre_ok and post_ok) else "NO_VALID_SPLIT",
        "pre": date_result("pre"),
        "post": date_result("post"),
        "outputs": receipts,
    }
    Path("result.json").write_text(
        json.dumps(result, allow_nan=False, indent=2) + "\n", encoding="utf-8")
    print("[solution] wrote result.json with top-level status", result["status"])


if __name__ == "__main__":
    main()
