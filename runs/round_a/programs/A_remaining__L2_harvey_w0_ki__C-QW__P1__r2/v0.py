"""Solution for L2 global Kittler pre/post flood workflow."""
import json
import math


def kittler_split(counts, bin_edges, threshold_range):
    """Pure Kittler split on histogram counts. No GEE / I/O.

    Parameters
    ----------
    counts : sequence of B finite non-negative numbers (fractional ok)
    bin_edges : sequence of B+1 strictly increasing finite edges
    threshold_range : [lo, hi] inclusive candidate threshold window

    Returns dict with exactly status, split_index, threshold, criterion.
    """
    B = len(counts)
    lo, hi = threshold_range

    total = sum(counts)
    if total <= 0:
        return {"status": "NO_VALID_SPLIT", "split_index": None,
                "threshold": None, "criterion": None}

    # Bin centres
    centres = [(bin_edges[i] + bin_edges[i + 1]) / 2.0 for i in range(B)]

    # Prefix sums
    cum_n  = [0.0] * (B + 1)
    cum_wx = [0.0] * (B + 1)
    cum_wx2 = [0.0] * (B + 1)
    pos_pre = [0] * (B + 1)          # count of bins with positive count
    for i in range(B):
        cum_n[i + 1]   = cum_n[i]   + counts[i]
        cum_wx[i + 1]  = cum_wx[i]  + counts[i] * centres[i]
        cum_wx2[i + 1] = cum_wx2[i] + counts[i] * centres[i] * centres[i]
        pos_pre[i + 1] = pos_pre[i] + (1 if counts[i] > 0 else 0)

    valid = []  # (split_index, J) in ascending s order
    for s in range(B - 1):
        t = bin_edges[s + 1]
        if t < lo or t > hi:
            continue

        n0 = cum_n[s + 1]
        n1 = total - n0
        if n0 <= 0 or n1 <= 0:
            continue

        # non-positive variance ⟺ fewer than two positive-count bins in class
        if pos_pre[s + 1] < 2 or (pos_pre[B] - pos_pre[s + 1]) < 2:
            continue

        P0 = n0 / total
        P1 = n1 / total

        mu0 = cum_wx[s + 1] / n0
        var0 = cum_wx2[s + 1] / n0 - mu0 * mu0

        mu1 = (cum_wx[B] - cum_wx[s + 1]) / n1
        var1 = (cum_wx2[B] - cum_wx2[s + 1]) / n1 - mu1 * mu1

        if var0 <= 0 or var1 <= 0:
            continue

        sig0 = math.sqrt(var0)
        sig1 = math.sqrt(var1)

        J = (1.0
             + 2.0 * (P0 * math.log(sig0) + P1 * math.log(sig1))
             - 2.0 * (P0 * math.log(P0) + P1 * math.log(P1)))
        valid.append((s, J))

    if not valid:
        return {"status": "NO_VALID_SPLIT", "split_index": None,
                "threshold": None, "criterion": None}

    J_min = min(j for _, j in valid)
    for s, J in valid:                       # ascending s ⇒ first hit is smallest
        if J <= J_min + 1e-12:
            return {"status": "OK", "split_index": s,
                    "threshold": bin_edges[s + 1], "criterion": J}

    return {"status": "NO_VALID_SPLIT", "split_index": None,
            "threshold": None, "criterion": None}


# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import runner_io_s24

    task = json.loads(open("task.json", encoding="utf-8").read())
    inputs = runner_io_s24.get_inputs()

    import ee  # already initialised by get_inputs

    county   = inputs["county_mask"]
    jrc_wc   = inputs["jrc_waterclass"]
    jrc_obs  = inputs["jrc_valid_obs"]

    # ---- Sentinel-1 VV (dB), preserve native masks ----
    pre_img  = ee.Image(task["pre_id"]).select("VV")
    post_img = ee.Image(task["post_id"]).select("VV")

    # ---- frozen window rectangle ----
    crs = task["crs"]
    wt  = task["window_transform"]          # [a, b, c, d, e, f]
    W   = task["width"]
    H   = task["height"]
    xmin = wt[2]
    ymax = wt[5]
    xmax = wt[2] + wt[0] * W
    ymin = wt[5] + wt[4] * H
    rect = ee.Geometry.Rectangle([[xmin, ymin], [xmax, ymax]],
                                 proj=ee.Projection(crs), geodesic=False)

    # ---- histogram reducer ----
    hmin  = task["histogram"]["min"]        # -40
    hmax  = task["histogram"]["max"]        #  10
    nbins = task["histogram"]["bins"]       # 256
    hist_reducer = ee.Reducer.fixedHistogram(hmin, hmax, nbins, False).unweighted()

    reduce_kw = dict(
        geometry=rect,
        crs=crs,
        crsTransform=wt,
        maxPixels=task["max_pixels"],
        tileScale=task["tile_scale"],
        bestEffort=False,
    )

    pre_hist_raw  = pre_img.updateMask(county).reduceRegion(
        reducer=hist_reducer, **reduce_kw)
    post_hist_raw = post_img.updateMask(county).reduceRegion(
        reducer=hist_reducer, **reduce_kw)

    # ---- extract 256 counts from EE result ----
    def _extract_counts(raw, band="VV", n=256):
        info = raw.getInfo()
        if info is None:
            return [0.0] * n
        bd = info.get(band)
        if bd is None or (isinstance(bd, list) and len(bd) == 0):
            return [0.0] * n
        if not isinstance(bd, list):
            raise ValueError("unexpected histogram payload type")
        if isinstance(bd[0], (list, tuple)):
            if len(bd[0]) < 2:
                raise ValueError("malformed histogram entry")
            counts = [float(p[1]) for p in bd]
        else:
            counts = [float(x) for x in bd]
        if len(counts) != n:
            raise ValueError(f"malformed histogram: {len(counts)} bins, expected {n}")
        return counts

    pre_counts  = _extract_counts(pre_hist_raw,  "VV", nbins)
    post_counts = _extract_counts(post_hist_raw, "VV", nbins)

    bin_width = (hmax - hmin) / nbins
    bin_edges = [hmin + i * bin_width for i in range(nbins + 1)]

    thr_range   = task["threshold_range"]   # [-30, -5]
    pre_result  = kittler_split(pre_counts,  bin_edges, thr_range)
    post_result = kittler_split(post_counts, bin_edges, thr_range)

    # ---- JRC derived layers ----
    wc_unmasked  = jrc_wc.unmask(0)
    permanent    = wc_unmasked.eq(3)
    wc_in_123    = wc_unmasked.eq(1).Or(wc_unmasked.eq(2)).Or(wc_unmasked.eq(3))
    wc_is_masked = jrc_wc.mask().Not()
    obs_gt0      = jrc_obs.unmask(0).gt(0)
    jrc_known    = wc_in_123.Or(wc_is_masked.And(obs_gt0))

    # ---- water / flood images ----
    fully_masked = ee.Image.constant(0).updateMask(ee.Image.constant(0))

    if pre_result["status"] == "OK":
        pre_water = pre_img.lt(pre_result["threshold"]).updateMask(county)
    else:
        pre_water = fully_masked

    if post_result["status"] == "OK":
        post_water = post_img.lt(post_result["threshold"]).updateMask(county)
    else:
        post_water = fully_masked

    if pre_result["status"] == "OK" and post_result["status"] == "OK":
        flood = (post_water
                 .And(pre_water.Not())
                 .And(permanent.Not())
                 .updateMask(jrc_known))
    else:
        flood = fully_masked

    # ---- export three rasters ----
    receipts = {}
    receipts["pre_water"]  = runner_io_s24.save_raster(pre_water,  "pre_water")
    receipts["post_water"] = runner_io_s24.save_raster(post_water, "post_water")
    receipts["flood"]      = runner_io_s24.save_raster(flood,      "flood")

    # ---- result.json ----
    def _jn(v):
        """Numpy-safe JSON number."""
        import numpy as np
        if isinstance(v, (np.integer,)):
            return int(v)
        if isinstance(v, (np.floating,)):
            fv = float(v)
            return int(fv) if fv == int(fv) else fv
        if isinstance(v, float) and v == int(v) and abs(v) < 2**53:
            return int(v)
        return v

    def _date_block(res, counts):
        if res["status"] == "OK":
            return {
                "status": "OK",
                "split_index": int(res["split_index"]),
                "threshold": float(res["threshold"]),
                "criterion": float(res["criterion"]),
                "histogram_counts": [_jn(c) for c in counts],
            }
        return {
            "status": "NO_VALID_SPLIT",
            "split_index": None,
            "threshold": None,
            "criterion": None,
            "histogram_counts": [_jn(c) for c in counts],
        }

    both_ok = (pre_result["status"] == "OK" and post_result["status"] == "OK")

    result = {
        "task_id": task["task_id"],
        "status": "OK" if both_ok else "NO_VALID_SPLIT",
        "pre":  _date_block(pre_result,  pre_counts),
        "post": _date_block(post_result, post_counts),
        "outputs": {
            "pre_water":  receipts["pre_water"],
            "post_water": receipts["post_water"],
            "flood":      receipts["flood"],
        },
    }

    with open("result.json", "w", encoding="utf-8") as fh:
        json.dump(result, fh, indent=2)
