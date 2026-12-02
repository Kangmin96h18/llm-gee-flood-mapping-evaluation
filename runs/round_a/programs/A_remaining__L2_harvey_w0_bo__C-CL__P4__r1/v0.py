import json, math
import numpy as np


def _eta_all(counts, x, edges, lo, hi):
    B = len(counts)
    total = float(counts.sum())
    res = {}
    if total <= 0 or int((counts > 0).sum()) < 2:
        return res
    mu = float((counts * x).sum()) / total
    var = float((counts * (x - mu) ** 2).sum()) / total
    if not var > 0:
        return res
    for s in range(0, B - 1):
        t = edges[s + 1]
        if not (lo <= t <= hi):
            continue
        c0 = float(counts[:s + 1].sum())
        c1 = total - c0
        if c0 <= 0 or c1 <= 0:
            continue
        m0 = float((counts[:s + 1] * x[:s + 1]).sum()) / c0
        m1 = float((counts[s + 1:] * x[s + 1:]).sum()) / c1
        p0 = c0 / total
        p1 = c1 / total
        res[s] = p0 * p1 * (m0 - m1) ** 2 / var
    return res


def bmax_otsu(payload):
    edges = [float(e) for e in payload["bin_edges"]]
    tiles = payload["tiles"]
    cutoff = float(payload["bmax_cutoff"])
    lo, hi = payload["threshold_range"]
    lo = float(lo); hi = float(hi)
    e = np.array(edges, dtype=float)
    x = (e[:-1] + e[1:]) / 2.0
    B = len(x)
    tile_bmax = []
    selected = []
    pooled = np.zeros(B, dtype=float)
    for k, t in enumerate(tiles):
        c = np.array([float(v) for v in t["counts"]], dtype=float)
        bm = None
        if 2 * int(t["valid_pixels"]) >= int(t["tile_pixels"]):
            et = _eta_all(c, x, edges, lo, hi)
            if et:
                bm = float(max(et.values()))
        tile_bmax.append(bm)
        if bm is not None and bm > cutoff:
            selected.append(k)
            pooled += c
    if not selected:
        return {"status": "NO_BIMODAL_TILE", "tile_bmax": tile_bmax,
                "selected_tiles": [], "split_index": None,
                "threshold": None, "criterion": None}
    et = _eta_all(pooled, x, edges, lo, hi)
    if not et:
        return {"status": "NO_BIMODAL_TILE", "tile_bmax": tile_bmax,
                "selected_tiles": [], "split_index": None,
                "threshold": None, "criterion": None}
    mx = max(et.values())
    s = min(k for k, v in et.items() if v >= mx - 1e-12)
    return {"status": "OK", "tile_bmax": tile_bmax, "selected_tiles": selected,
            "split_index": int(s), "threshold": float(edges[s + 1]),
            "criterion": float(et[s])}


def _get(inp, key):
    if isinstance(inp, dict):
        return inp[key]
    return getattr(inp, key)


def main():
    import ee
    import runner_io_main
    from concurrent.futures import ThreadPoolExecutor
    task = json.load(open("task.json", encoding="utf-8"))
    inp = runner_io_main.get_inputs()
    county = _get(inp, "county_mask")
    wc = _get(inp, "jrc_waterclass")
    vo = _get(inp, "jrc_valid_obs")

    crs = task["crs"]
    T = task["window_transform"]
    ts = task["tile_size"]
    H = task["histogram"]
    nb = H["bins"]
    edges = [H["min"] + i * ((H["max"] - H["min"]) / nb) for i in range(nb + 1)]
    lo, hi = task["threshold_range"]
    proj = ee.Projection(crs)

    def rect(i, j):
        x0 = T[2] + T[0] * ts * j
        x1 = x0 + T[0] * ts
        y0 = T[5] + T[4] * ts * i
        y1 = y0 + T[4] * ts
        return ee.Geometry.Rectangle([min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1)],
                                     proj=proj, geodesic=False)

    reducer = ee.Reducer.fixedHistogram(-40, 10, 256, False).unweighted().combine(
        ee.Reducer.count().unweighted(), sharedInputs=True)

    def vv_of(sid):
        return ee.Image(sid).select("VV")

    def tile_stats(vvm, k):
        i, j = divmod(k, 8)
        for attempt in range(4):
            try:
                d = vvm.reduceRegion(reducer=reducer, geometry=rect(i, j), crs=crs,
                                     crsTransform=T, maxPixels=task["max_pixels"],
                                     tileScale=task["tile_scale"], bestEffort=False).getInfo()
                break
            except Exception:
                if attempt == 3:
                    raise
        hist = None
        cnt = 0
        for key, v in (d or {}).items():
            if key.endswith("histogram"):
                hist = v
            elif key.endswith("count"):
                cnt = v
        if hist is None:
            counts = [0.0] * nb
        else:
            counts = [float(r[1]) for r in hist]
            if len(counts) != nb:
                raise ValueError("malformed histogram")
        return counts, int(round(cnt or 0))

    def process(sid):
        vvm = vv_of(sid).updateMask(county)
        with ThreadPoolExecutor(12) as ex:
            stats = list(ex.map(lambda k: tile_stats(vvm, k), range(64)))
        tiles = [{"counts": c, "valid_pixels": v, "tile_pixels": ts * ts} for c, v in stats]
        r = bmax_otsu({"bin_edges": edges, "tiles": tiles,
                       "bmax_cutoff": task["bmax_cutoff"],
                       "threshold_range": [lo, hi]})
        pooled = [0.0] * nb
        for k in r["selected_tiles"]:
            for b in range(nb):
                pooled[b] += stats[k][0][b]
        pooled = [int(round(v)) for v in pooled]
        out = {"status": r["status"],
               "tile_valid_pixels": [int(v) for _, v in stats],
               "tile_bmax": r["tile_bmax"],
               "selected_tiles": r["selected_tiles"],
               "split_index": r["split_index"],
               "threshold": r["threshold"],
               "criterion": r["criterion"],
               "pooled_histogram_counts": pooled}
        return out

    pre = process(task["pre_id"])
    post = process(task["post_id"])

    def water(sid, res):
        if res["status"] == "OK":
            return vv_of(sid).lt(res["threshold"]).updateMask(county).rename("water")
        return ee.Image(0).updateMask(ee.Image(0)).rename("water")

    pw = water(task["pre_id"], pre)
    qw = water(task["post_id"], post)
    both = pre["status"] == "OK" and post["status"] == "OK"
    if both:
        known = wc.gte(1).And(wc.lte(3)).unmask(0).Or(
            wc.mask().Not().And(vo.unmask(0).gt(0)))
        known = known.Or(wc.unmask(-1).gte(1).And(wc.unmask(-1).lte(3)))
        perm = wc.eq(3).unmask(0)
        fl = qw.And(pw.Not()).And(perm.Not()).updateMask(known).updateMask(county).rename("flood")
    else:
        fl = ee.Image(0).updateMask(ee.Image(0)).rename("flood")

    outputs = {}
    ok = True
    for name, img in (("pre_water", pw), ("post_water", qw), ("flood", fl)):
        try:
            outputs[name] = runner_io_main.save_raster(img, name)
        except Exception as e:
            ok = False
            outputs[name] = {"status": "ERROR", "error": str(e)}
    status = "OK" if (both and ok) else "NO_BIMODAL_TILE"
    res = {"status": status, "pre": pre, "post": post, "outputs": outputs}
    with open("result.json", "w", encoding="utf-8") as f:
        json.dump(res, f, allow_nan=False, default=str)


if __name__ == "__main__":
    main()
