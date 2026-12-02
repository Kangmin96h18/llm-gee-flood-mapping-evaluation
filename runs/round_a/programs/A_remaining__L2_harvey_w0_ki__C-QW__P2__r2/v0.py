import json
import math
from pathlib import Path


def kittler_split(counts, bin_edges, threshold_range):
    """Pure Kittler–Illingworth threshold selection. No GEE, no I/O.

    Parameters
    ----------
    counts : sequence of B finite non-negative numbers (fractional allowed).
    bin_edges : sequence of B+1 strictly increasing finite numbers.
    threshold_range : [lo, hi] inclusive candidate range for the split edge.

    Returns
    -------
    dict with keys status, split_index, threshold, criterion.
    """
    B = len(counts)
    lo, hi = threshold_range
    centres = [(bin_edges[i] + bin_edges[i + 1]) / 2.0 for i in range(B)]
    total = sum(counts)

    if total <= 0:
        return {"status": "NO_VALID_SPLIT", "split_index": None,
                "threshold": None, "criterion": None}

    valid = []  # list of (s, J)

    for s in range(B - 1):
        edge = bin_edges[s + 1]
        if edge < lo or edge > hi:
            continue

        sum0 = sum(counts[:s + 1])
        sum1 = sum(counts[s + 1:])

        if sum0 <= 0 or sum1 <= 0:
            continue

        # Variance validity: need >= 2 bins with positive count per class
        pos0 = sum(1 for i in range(s + 1) if counts[i] > 0)
        pos1 = sum(1 for i in range(s + 1, B) if counts[i] > 0)
        if pos0 < 2 or pos1 < 2:
            continue

        P0 = sum0 / total
        P1 = sum1 / total

        mean0 = sum(counts[i] * centres[i] for i in range(s + 1)) / sum0
        var0 = sum(counts[i] * (centres[i] - mean0) ** 2 for i in range(s + 1)) / sum0

        mean1 = sum(counts[i] * centres[i] for i in range(s + 1, B)) / sum1
        var1 = sum(counts[i] * (centres[i] - mean1) ** 2 for i in range(s + 1, B)) / sum1

        if var0 <= 0 or var1 <= 0:
            continue

        sigma0 = math.sqrt(var0)
        sigma1 = math.sqrt(var1)

        J = (1.0
             + 2.0 * (P0 * math.log(sigma0) + P1 * math.log(sigma1))
             - 2.0 * (P0 * math.log(P0) + P1 * math.log(P1)))

        valid.append((s, J))

    if not valid:
        return {"status": "NO_VALID_SPLIT", "split_index": None,
                "threshold": None, "criterion": None}

    J_min = min(j for _, j in valid)

    for s, J in valid:
        if J <= J_min + 1e-12:
            return {"status": "OK", "split_index": s,
                    "threshold": bin_edges[s + 1], "criterion": J}

    return {"status": "NO_VALID_SPLIT", "split_index": None,
            "threshold": None, "criterion": None}


if __name__ == "__main__":
    import ee
    import runner_io_s24 as rio

    task = json.loads(Path("task.json").read_text(encoding="utf-8"))
    inputs = rio.get_inputs()
    county = inputs["county_mask"]
    wc = inputs["jrc_waterclass"]
    obs = inputs["jrc_valid_obs"]

    # ---- window rectangle from the frozen affine grid ----
    tr = task["window_transform"]
    left = tr[2]
    top = tr[5]
    right = left + task["width"] * tr[0]
    bottom = top + task["height"] * tr[4]
    rect = ee.Geometry.Rectangle([left, bottom, right, top],
                                 proj=ee.Projection(task["crs"]),
                                 geodesic=False)

    # ---- reduction keywords (no scale, explicit crsTransform) ----
    red_kw = dict(
        geometry=rect,
        crs=task["crs"],
        crsTransform=task["window_transform"],
        maxPixels=task["max_pixels"],
        tileScale=task["tile_scale"],
        bestEffort=False,
    )

    h = task["histogram"]
    hist_reducer = (ee.Reducer
                    .fixedHistogram(h["min"], h["max"], h["bins"], False)
                    .unweighted())
    n_bins = h["bins"]
    bin_edges = [h["min"] + i * (h["max"] - h["min"]) / n_bins
                 for i in range(n_bins + 1)]

    # ---- per-date histogram + split ----
    results = {}
    water_images = {}

    for dk in ("pre", "post"):
        vv = ee.Image(task[dk + "_id"]).select("VV")
        masked_vv = vv.updateMask(county)

        raw = masked_vv.reduceRegion(reducer=hist_reducer, **red_kw).getInfo()
        raw_hist = raw.get("VV") if raw else None

        counts = [0] * n_bins
        if raw_hist:
            for pair in raw_hist:
                idx = int(round((pair[0] - h["min"]) * n_bins / (h["max"] - h["min"])))
                if 0 <= idx < n_bins:
                    counts[idx] = int(pair[1])

        split = kittler_split(counts, bin_edges, task["threshold_range"])

        results[dk] = {
            "status": split["status"],
            "split_index": split["split_index"],
            "threshold": split["threshold"],
            "criterion": split["criterion"],
            "histogram_counts": counts,
        }

        if split["status"] == "OK":
            water_images[dk] = vv.lt(split["threshold"]).updateMask(county).rename("water")
        else:
            water_images[dk] = ee.Image(0).updateMask(ee.Image(0)).rename("water")

    # ---- JRC known / permanent water ----
    wc_in_123 = wc.eq(1).Or(wc.eq(2)).Or(wc.eq(3))
    wc_masked_obs = wc.mask().Not().And(obs.gt(0))
    known = wc_in_123.unmask(0).Or(wc_masked_obs.unmask(0))
    permanent = wc.eq(3).unmask(0)

    # ---- flood ----
    if results["pre"]["status"] == "OK" and results["post"]["status"] == "OK":
        flood = (water_images["post"]
                 .And(water_images["pre"].Not())
                 .And(permanent.Not())
                 .updateMask(known)
                 .rename("flood"))
    else:
        flood = ee.Image(0).updateMask(ee.Image(0)).rename("flood")

    # ---- export all three rasters ----
    outputs = {}
    outputs["pre_water"] = rio.save_raster(water_images["pre"], "pre_water")
    outputs["post_water"] = rio.save_raster(water_images["post"], "post_water")
    outputs["flood"] = rio.save_raster(flood, "flood")

    # ---- top-level status ----
    all_ok = (results["pre"]["status"] == "OK"
              and results["post"]["status"] == "OK"
              and all(outputs[k].get("status") == "completed" for k in outputs))
    top_status = "OK" if all_ok else "NO_VALID_SPLIT"

    result = {
        "task_id": task["task_id"],
        "status": top_status,
        "pre": results["pre"],
        "post": results["post"],
        "outputs": outputs,
    }

    Path("result.json").write_text(
        json.dumps(result, allow_nan=False), encoding="utf-8")
    print("DONE", top_status)
