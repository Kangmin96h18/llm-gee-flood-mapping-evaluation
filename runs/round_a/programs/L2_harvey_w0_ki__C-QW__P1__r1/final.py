"""solution.py – L2 global Kittler pre/post flood workflow."""

import json
import math
from pathlib import Path


def kittler_split(counts, bin_edges, threshold_range):
    """Pure Kittler global-threshold split.  No GEE calls, no I/O.

    Parameters
    ----------
    counts : sequence of B finite non-negative numbers (fractional allowed).
    bin_edges : sequence of B+1 strictly increasing finite edges.
    threshold_range : [lo, hi] inclusive candidate boundary range.

    Returns
    -------
    dict with exactly the keys *status*, *split_index*, *threshold*, *criterion*.
    """
    B = len(counts)
    lo, hi = float(threshold_range[0]), float(threshold_range[1])

    def _no():
        return {"status": "NO_VALID_SPLIT", "split_index": None,
                "threshold": None, "criterion": None}

    # ---- input validation ------------------------------------------------
    if B < 1 or len(bin_edges) != B + 1:
        return _no()
    for c in counts:
        if not math.isfinite(c) or c < 0:
            return _no()
    for e in bin_edges:
        if not math.isfinite(e):
            return _no()
    for i in range(B):
        if bin_edges[i] >= bin_edges[i + 1]:
            return _no()

    total = float(sum(counts))
    if total <= 0.0:
        return _no()

    # ---- precompute bin centres and prefix sums --------------------------
    centres = [(bin_edges[i] + bin_edges[i + 1]) / 2.0 for i in range(B)]

    pfx_n   = [0.0] * (B + 1)
    pfx_cx  = [0.0] * (B + 1)
    pfx_cx2 = [0.0] * (B + 1)
    pfx_pos = [0]   * (B + 1)
    for i in range(B):
        ci = float(counts[i])
        xi = centres[i]
        pfx_n[i + 1]   = pfx_n[i]   + ci
        pfx_cx[i + 1]  = pfx_cx[i]  + ci * xi
        pfx_cx2[i + 1] = pfx_cx2[i] + ci * xi * xi
        pfx_pos[i + 1] = pfx_pos[i] + (1 if ci > 0 else 0)

    # ---- first pass: find J_min ------------------------------------------
    J_min = None
    for s in range(B - 1):
        t = bin_edges[s + 1]
        if t < lo or t > hi:
            continue
        pos0 = pfx_pos[s + 1]
        pos1 = pfx_pos[B] - pfx_pos[s + 1]
        if pos0 < 2 or pos1 < 2:
            continue
        n0 = pfx_n[s + 1]
        n1 = pfx_n[B] - pfx_n[s + 1]
        if n0 <= 0.0 or n1 <= 0.0:
            continue
        P0 = n0 / total
        P1 = n1 / total
        mu0 = pfx_cx[s + 1] / n0
        mu1 = (pfx_cx[B] - pfx_cx[s + 1]) / n1
        var0 = pfx_cx2[s + 1] / n0 - mu0 * mu0
        var1 = (pfx_cx2[B] - pfx_cx2[s + 1]) / n1 - mu1 * mu1
        if var0 <= 0.0 or var1 <= 0.0:
            continue
        sg0 = math.sqrt(var0)
        sg1 = math.sqrt(var1)
        J = (1.0
             + 2.0 * (P0 * math.log(sg0) + P1 * math.log(sg1))
             - 2.0 * (P0 * math.log(P0) + P1 * math.log(P1)))
        if J_min is None or J < J_min:
            J_min = J

    if J_min is None:
        return _no()

    # ---- second pass: smallest s with J(s) <= J_min + 1e-12 --------------
    for s in range(B - 1):
        t = bin_edges[s + 1]
        if t < lo or t > hi:
            continue
        pos0 = pfx_pos[s + 1]
        pos1 = pfx_pos[B] - pfx_pos[s + 1]
        if pos0 < 2 or pos1 < 2:
            continue
        n0 = pfx_n[s + 1]
        n1 = pfx_n[B] - pfx_n[s + 1]
        if n0 <= 0.0 or n1 <= 0.0:
            continue
        P0 = n0 / total
        P1 = n1 / total
        mu0 = pfx_cx[s + 1] / n0
        mu1 = (pfx_cx[B] - pfx_cx[s + 1]) / n1
        var0 = pfx_cx2[s + 1] / n0 - mu0 * mu0
        var1 = (pfx_cx2[B] - pfx_cx2[s + 1]) / n1 - mu1 * mu1
        if var0 <= 0.0 or var1 <= 0.0:
            continue
        sg0 = math.sqrt(var0)
        sg1 = math.sqrt(var1)
        J = (1.0
             + 2.0 * (P0 * math.log(sg0) + P1 * math.log(sg1))
             - 2.0 * (P0 * math.log(P0) + P1 * math.log(P1)))
        if J <= J_min + 1e-12:
            return {
                "status": "OK",
                "split_index": s,
                "threshold": bin_edges[s + 1],
                "criterion": J,
            }

    return _no()


# ======================================================================== #
#  Main flow – only executed as a script, never on import.                  #
# ======================================================================== #
if __name__ == "__main__":
    import ee
    import runner_io_s24

    # ---- read task parameters --------------------------------------------
    task = json.loads(Path("task.json").read_text(encoding="utf-8"))

    crs       = task["crs"]
    transform = task["window_transform"]
    width     = task["width"]
    height    = task["height"]
    hmin      = task["histogram"]["min"]
    hmax      = task["histogram"]["max"]
    nbins     = task["histogram"]["bins"]
    thr_lo    = task["threshold_range"][0]
    thr_hi    = task["threshold_range"][1]

    # ---- initialise GEE via the supplied helper --------------------------
    inputs        = runner_io_s24.get_inputs()
    county_mask   = inputs["county_mask"]
    jrc_waterclass = inputs["jrc_waterclass"]
    jrc_valid_obs  = inputs["jrc_valid_obs"]

    # ---- window rectangle on the frozen affine grid ----------------------
    xmin = transform[2]
    ymax = transform[5]
    xmax = xmin + transform[0] * width
    ymin = ymax + transform[4] * height

    window_rect = ee.Geometry.Rectangle(
        [[xmin, ymin], [xmax, ymax]],
        proj=ee.Projection(crs),
        geodesic=False,
    )

    # ---- load Sentinel-1 scenes, select VV (already dB) ------------------
    pre_vv  = ee.Image(task["pre_id"]).select("VV").updateMask(county_mask)
    post_vv = ee.Image(task["post_id"]).select("VV").updateMask(county_mask)

    # ---- histogram reducer (fixed) ---------------------------------------
    hist_reducer = ee.Reducer.fixedHistogram(hmin, hmax, nbins, False).unweighted()

    reduce_kw = dict(
        geometry=window_rect,
        crs=crs,
        crsTransform=transform,
        maxPixels=task["max_pixels"],
        tileScale=task["tile_scale"],
        bestEffort=False,
    )

    def _extract_counts(raw):
        """Return a list of 256 float counts from a raw histogram value."""
        if raw is None:
            return [0.0] * nbins
        if isinstance(raw, list) and len(raw) == 0:
            return [0.0] * nbins
        # unwrap accidental single-element nesting
        if (isinstance(raw, list) and len(raw) == 1
                and isinstance(raw[0], list) and len(raw[0]) != 3):
            raw = raw[0]
        if not isinstance(raw, list) or len(raw) == 0:
            return [0.0] * nbins
        if isinstance(raw[0], (list, tuple)):
            counts = [float(item[-1]) for item in raw]
        else:
            counts = [float(x) for x in raw]
        if len(counts) != nbins:
            raise ValueError(
                f"Malformed histogram: expected {nbins} bins, got {len(counts)}")
        return counts

    def _get_histogram(img):
        result = img.reduceRegion(reducer=hist_reducer, **reduce_kw).getInfo()
        if result is None:
            return [0.0] * nbins
        raw = result.get("VV")
        return _extract_counts(raw)

    pre_counts  = _get_histogram(pre_vv)
    post_counts = _get_histogram(post_vv)

    # ---- bin edges -------------------------------------------------------
    step = (hmax - hmin) / nbins
    bin_edges = [hmin + i * step for i in range(nbins + 1)]

    # ---- Kittler split ---------------------------------------------------
    pre_result  = kittler_split(pre_counts,  bin_edges, [thr_lo, thr_hi])
    post_result = kittler_split(post_counts, bin_edges, [thr_lo, thr_hi])

    pre_ok  = pre_result["status"]  == "OK"
    post_ok = post_result["status"] == "OK"

    # ---- JRC layers ------------------------------------------------------
    wc_unmasked  = jrc_waterclass.unmask(-1)
    wc_in_123    = wc_unmasked.gte(1).And(wc_unmasked.lte(3))
    wc_is_masked = jrc_waterclass.mask().eq(0)
    vo_positive  = jrc_valid_obs.gt(0).unmask(0)
    jrc_known    = wc_in_123.Or(wc_is_masked.And(vo_positive))
    permanent    = wc_unmasked.eq(3)

    # ---- water / flood images --------------------------------------------
    entirely_masked = ee.Image.constant(0).updateMask(ee.Image.constant(0))

    if pre_ok:
        pre_water = pre_vv.lt(pre_result["threshold"])
    else:
        pre_water = entirely_masked

    if post_ok:
        post_water = post_vv.lt(post_result["threshold"])
    else:
        post_water = entirely_masked

    if pre_ok and post_ok:
        flood = (post_water
                 .And(pre_water.Not())
                 .And(permanent.Not())
                 .updateMask(jrc_known))
    else:
        flood = entirely_masked

    # ---- export rasters ---------------------------------------------------
    receipts = {}
    receipts["pre_water"]  = runner_io_s24.save_raster(pre_water,  "pre_water")
    receipts["post_water"] = runner_io_s24.save_raster(post_water, "post_water")
    receipts["flood"]      = runner_io_s24.save_raster(flood,      "flood")

    # ---- build result.json ------------------------------------------------
    def _counts_json(counts):
        out = []
        for c in counts:
            ic = int(round(c))
            out.append(ic if abs(c - ic) < 1e-9 else c)
        return out

    def _date_entry(res, counts):
        return {
            "status":           res["status"],
            "split_index":      res["split_index"],
            "threshold":        res["threshold"],
            "criterion":        res["criterion"],
            "histogram_counts": _counts_json(counts),
        }

    top_status = "OK" if (pre_ok and post_ok) else "NO_VALID_SPLIT"

    result = {
        "task_id": task["task_id"],
        "status":  top_status,
        "pre":     _date_entry(pre_result,  pre_counts),
        "post":    _date_entry(post_result, post_counts),
        "outputs": receipts,
    }

    # ---- sanitise (no NaN / Infinity, proper types) -----------------------
    def _sanitise(obj):
        if isinstance(obj, float):
            if math.isnan(obj) or math.isinf(obj):
                raise ValueError(f"Non-finite value in result: {obj}")
            return obj
        if isinstance(obj, dict):
            return {k: _sanitise(v) for k, v in obj.items()}
        if isinstance(obj, (list, tuple)):
            return [_sanitise(v) for v in obj]
        return obj

    result = _sanitise(result)

    Path("result.json").write_text(
        json.dumps(result, indent=2), encoding="utf-8")
