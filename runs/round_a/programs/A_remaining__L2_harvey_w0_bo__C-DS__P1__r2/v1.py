import json
import math
import os
import sys


# ----------------------------------------------------------------------------
# Pure function (no GEE, no I/O)
# ----------------------------------------------------------------------------
def bmax_otsu(payload):
    edges = [float(x) for x in payload["bin_edges"]]
    if len(edges) < 2:
        raise ValueError("at least one histogram bin is required")
    for x in edges:
        if not math.isfinite(x):
            raise ValueError("bin edges must be finite")
    for i in range(len(edges) - 1):
        if not edges[i] < edges[i + 1]:
            raise ValueError("bin edges must be strictly increasing")
    B = len(edges) - 1
    centers = [(edges[i] + edges[i + 1]) / 2.0 for i in range(B)]

    tiles = list(payload["tiles"])
    if not tiles:
        raise ValueError("non-empty tile list is required")

    cutoff = float(payload["bmax_cutoff"])
    if not (0.0 < cutoff < 1.0):
        raise ValueError("bmax_cutoff must be in (0, 1)")

    tr = payload["threshold_range"]
    lo = float(tr[0])
    hi = float(tr[1])
    if not (lo <= hi):
        raise ValueError("threshold_range must satisfy lo <= hi")

    candidates = [s for s in range(B - 1) if lo <= edges[s + 1] <= hi]

    def eta_map(counts):
        if len(counts) != B:
            raise ValueError("count vector length mismatch")
        for c in counts:
            if not math.isfinite(c):
                raise ValueError("non-finite count")
            if c < 0.0:
                raise ValueError("negative count")
        total = math.fsum(counts)
        if not (total > 0.0):
            return None
        positive = 0
        for c in counts:
            if c > 0.0:
                positive += 1
        if positive < 2:
            return None

        pref_n = [0.0] * (B + 1)
        pref_s = [0.0] * (B + 1)
        for i in range(B):
            pref_n[i + 1] = pref_n[i] + counts[i]
            pref_s[i + 1] = pref_s[i] + counts[i] * centers[i]

        mean_t = pref_s[B] / total
        var_t = 0.0
        for i in range(B):
            if counts[i] != 0.0:
                d = centers[i] - mean_t
                var_t += counts[i] * d * d
        var_t /= total
        if not (var_t > 0.0):
            return None

        out = {}
        s_tot = pref_s[B]
        for s in candidates:
            n0 = pref_n[s + 1]
            n1 = total - n0
            if not (n0 > 0.0 and n1 > 0.0):
                continue
            m0 = pref_s[s + 1] / n0
            m1 = (s_tot - pref_s[s + 1]) / n1
            p0 = n0 / total
            p1 = n1 / total
            out[s] = p0 * p1 * (m0 - m1) ** 2 / var_t
        return out

    tile_bmax = []
    pooled = [0.0] * B
    selected = []

    for idx, tile in enumerate(tiles):
        counts = [float(c) for c in tile["counts"]]
        vp = tile["valid_pixels"]
        tp = tile["tile_pixels"]
        if not isinstance(vp, (int, float)) or isinstance(vp, bool):
            raise ValueError("valid_pixels must be numeric")
        if not isinstance(tp, (int, float)) or isinstance(tp, bool):
            raise ValueError("tile_pixels must be numeric")
        if tp <= 0:
            raise ValueError("tile_pixels must be positive")
        if vp < 0 or vp > tp:
            raise ValueError("valid_pixels out of range")
        if float(vp) != math.floor(float(vp)):
            raise ValueError("valid_pixels must be an integer")

        bmax = None
        if 2 * float(vp) >= float(tp):
            em = eta_map(counts)
            if em:
                bmax = max(em.values())
        tile_bmax.append(bmax)

        if bmax is not None and bmax > cutoff:
            selected.append(idx)
            for i in range(B):
                pooled[i] += counts[i]

    empty = {
        "status": "NO_BIMODAL_TILE",
        "tile_bmax": tile_bmax,
        "selected_tiles": [],
        "split_index": None,
        "threshold": None,
        "criterion": None,
        "pooled_histogram_counts": [0.0] * B,
    }

    if not selected:
        return empty

    em = eta_map(pooled)
    if not em:
        return empty

    best = max(em.values())
    chosen = None
    for s in sorted(em.keys()):
        if em[s] >= best - 1e-12:
            chosen = s
            break
    if chosen is None:
        return empty

    return {
        "status": "OK",
        "tile_bmax": tile_bmax,
        "selected_tiles": [int(s) for s in selected],
        "split_index": int(chosen),
        "threshold": float(edges[chosen + 1]),
        "criterion": float(em[chosen]),
        "pooled_histogram_counts": [float(v) for v in pooled],
    }


# ----------------------------------------------------------------------------
# helpers for the main flow
# ----------------------------------------------------------------------------
def _load_task():
    with open("task.json", "r", encoding="utf-8") as fh:
        return json.load(fh)


def _unpack_inputs(obj):
    if isinstance(obj, dict):
        for keys in (("county_mask", "jrc_waterclass", "jrc_valid_obs"),
                     ("county", "waterclass", "valid_obs")):
            if all(k in obj for k in keys):
                return obj[keys[0]], obj[keys[1]], obj[keys[2]]
        values = [v for v in obj.values()]
        if len(values) >= 3:
            return values[0], values[1], values[2]
        raise RuntimeError("unexpected runner inputs")
    seq = list(obj)
    if len(seq) < 3:
        raise RuntimeError("unexpected runner inputs")
    return seq[0], seq[1], seq[2]


def _extract(res):
    """Return (raw_histogram, count) from a reduceRegion result dict."""
    hist = None
    cnt = None
    if not res:
        return hist, cnt
    for _k, v in res.items():
        if v is None:
            continue
        if isinstance(v, dict):
            try:
                ordered = [v[kk] for kk in sorted(v.keys(), key=lambda s: float(s))]
            except Exception:
                continue
            hist = ordered
        elif isinstance(v, (list, tuple)):
            hist = list(v)
        elif isinstance(v, bool):
            continue
        elif isinstance(v, (int, float)):
            cnt = v
    return hist, cnt


def _parse_hist(raw, B):
    if raw is None:
        return [0.0] * B
    arr = list(raw)
    if len(arr) == 0:
        return [0.0] * B
    counts = []
    first = arr[0]
    if isinstance(first, (list, tuple)):
        for item in arr:
            if not isinstance(item, (list, tuple)) or len(item) < 2:
                raise RuntimeError("malformed histogram")
            counts.append(float(item[1]))
    elif isinstance(first, dict):
        for item in arr:
            vals = list(item.values())
            if not vals:
                raise RuntimeError("malformed histogram")
            counts.append(float(vals[-1]))
    elif isinstance(first, (int, float)) and not isinstance(first, bool):
        counts = [float(v) for v in arr]
    else:
        raise RuntimeError("malformed histogram")
    if len(counts) != B:
        raise RuntimeError("malformed histogram length")
    return counts


def _clean_number(v):
    if v is None:
        return None
    f = float(v)
    if not math.isfinite(f):
        return None
    return f


def _clean_count(v):
    f = float(v)
    if not math.isfinite(f):
        raise RuntimeError("non-finite count")
    if f == math.floor(f):
        return int(round(f))
    return f


# ----------------------------------------------------------------------------
# main flow
# ----------------------------------------------------------------------------
def main():
    import ee
    import runner_io_main

    task = _load_task()

    inputs = runner_io_main.get_inputs()
    county_mask, jrc_wc, jrc_vo = _unpack_inputs(inputs)

    crs = str(task["crs"])
    tf = [float(v) for v in task["window_transform"]]
    a, b, c, d, e, f = tf
    width = int(task["width"])
    height = int(task["height"])

    hist_cfg = task["histogram"]
    hmin = float(hist_cfg["min"])
    hmax = float(hist_cfg["max"])
    hbins = int(hist_cfg["bins"])
    if hbins < 1:
        raise RuntimeError("histogram must have at least one bin")

    max_pixels = int(task["max_pixels"])
    tile_scale = int(task["tile_scale"])
    tr = task["threshold_range"]
    tr_lo = float(tr[0])
    tr_hi = float(tr[1])
    tile_size = int(task["tile_size"])
    cutoff = float(task["bmax_cutoff"])
    pre_id = str(task["pre_id"])
    post_id = str(task["post_id"])

    bin_edges = [hmin + (hmax - hmin) * i / float(hbins) for i in range(hbins + 1)]

    proj = ee.Projection(crs)
    n_rows = height // tile_size
    n_cols = width // tile_size
    if n_rows < 1 or n_cols < 1:
        raise RuntimeError("invalid tiling")

    tile_rects = []
    for i in range(n_rows):
        for j in range(n_cols):
            r0 = i * tile_size
            r1 = r0 + tile_size
            c0 = j * tile_size
            c1 = c0 + tile_size
            xs = []
            ys = []
            for cc in (c0, c1):
                for rr in (r0, r1):
                    xs.append(a * cc + b * rr + c)
                    ys.append(d * cc + e * rr + f)
            tile_rects.append(
                ee.Geometry.Rectangle(
                    [min(xs), min(ys), max(xs), max(ys)],
                    proj=proj,
                    geodesic=False,
                )
            )

    hist_red = ee.Reducer.fixedHistogram(hmin, hmax, hbins, False).unweighted()
    cnt_red = ee.Reducer.count().unweighted()
    combo_red = cnt_red.combine(hist_red, None, True)

    def date_stats(scene_id):
        vv = ee.Image(scene_id).select("VV").updateMask(county_mask)
        tile_payloads = []
        valid_list = []
        tpx = tile_size * tile_size
        for rect in tile_rects:
            try:
                res = vv.reduceRegion(
                    reducer=combo_red,
                    geometry=rect,
                    crs=crs,
                    crsTransform=tf,
                    maxPixels=max_pixels,
                    tileScale=tile_scale,
                    bestEffort=False,
                ).getInfo()
            except Exception:
                raise
            raw_hist, raw_cnt = _extract(res)
            if raw_hist is None:
                res2 = vv.reduceRegion(
                    reducer=hist_red,
                    geometry=rect,
                    crs=crs,
                    crsTransform=tf,
                    maxPixels=max_pixels,
                    tileScale=tile_scale,
                    bestEffort=False,
                ).getInfo()
                raw_hist, _ = _extract(res2)
            if raw_cnt is None:
                res3 = vv.reduceRegion(
                    reducer=cnt_red,
                    geometry=rect,
                    crs=crs,
                    crsTransform=tf,
                    maxPixels=max_pixels,
                    tileScale=tile_scale,
                    bestEffort=False,
                ).getInfo()
                _, raw_cnt = _extract(res3)

            counts = _parse_hist(raw_hist, hbins)
            if raw_cnt is None:
                vp = 0
            else:
                vp = int(round(float(raw_cnt)))
            if vp < 0:
                vp = 0
            if vp > tpx:
                vp = tpx
            tile_payloads.append(
                {"counts": counts, "valid_pixels": vp, "tile_pixels": tpx}
            )
            valid_list.append(vp)

        payload = {
            "bin_edges": bin_edges,
            "tiles": tile_payloads,
            "bmax_cutoff": cutoff,
            "threshold_range": [tr_lo, tr_hi],
        }
        return vv, valid_list, bmax_otsu(payload)

    pre_vv, pre_valid, pre_out = date_stats(pre_id)
    post_vv, post_valid, post_out = date_stats(post_id)

    def make_entry(valid_list, out):
        return {
            "status": str(out["status"]),
            "tile_valid_pixels": [int(v) for v in valid_list],
            "tile_bmax": [_clean_number(v) for v in out["tile_bmax"]],
            "selected_tiles": [int(s) for s in out["selected_tiles"]],
            "split_index": (
                None if out["split_index"] is None else int(out["split_index"])
            ),
            "threshold": _clean_number(out["threshold"]),
            "criterion": _clean_number(out["criterion"]),
            "pooled_histogram_counts": [
                _clean_count(v) for v in out["pooled_histogram_counts"]
            ],
        }

    pre_entry = make_entry(pre_valid, pre_out)
    post_entry = make_entry(post_valid, post_out)

    def blank_image():
        z = county_mask.multiply(0)
        return z.updateMask(ee.Image.constant(0))

    def water_image(vv, out):
        if out["status"] != "OK" or out["threshold"] is None:
            return blank_image()
        w = vv.lt(float(out["threshold"]))
        return w.updateMask(county_mask)

    pre_water = water_image(pre_vv, pre_out)
    post_water = water_image(post_vv, post_out)

    both_ok = pre_out["status"] == "OK" and post_out["status"] == "OK"
    if both_ok:
        wc = jrc_wc
        vo = jrc_vo

        wc_present = wc.mask().unmask(0).gt(0)
        in_class = wc.gte(1).And(wc.lte(3)).unmask(0).gt(0)
        has_obs = vo.gt(0).unmask(0).gt(0)
        known = in_class.Or(wc_present.Not().And(has_obs))
        permanent = wc.eq(3).unmask(0).gt(0)

        pre_w = pre_vv.lt(float(pre_out["threshold"]))
        post_w = post_vv.lt(float(post_out["threshold"]))
        flood = post_w.And(pre_w.Not()).And(permanent.Not())
        flood = flood.updateMask(county_mask).updateMask(known)
    else:
        flood = blank_image()

    outputs = {}
    exports_ok = True
    for name, img in (("pre_water", pre_water),
                      ("post_water", post_water),
                      ("flood", flood)):
        try:
            receipt = runner_io_main.save_raster(img, name)
        except Exception:
            outputs[name] = None
            exports_ok = False
            continue
        outputs[name] = receipt

    top_status = "OK" if (both_ok and exports_ok) else "NO_BIMODAL_TILE"

    result = {
        "status": top_status,
        "pre": pre_entry,
        "post": post_entry,
        "outputs": outputs,
    }

    with open("result.json", "w", encoding="utf-8") as fh:
        json.dump(result, fh, allow_nan=False)
        fh.write("\n")

    return 0


if __name__ == "__main__":
    sys.exit(main())
