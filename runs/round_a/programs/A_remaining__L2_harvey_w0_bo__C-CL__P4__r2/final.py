import json, math
import numpy as np


def _eta(counts, centres, cand_idx):
    total = float(counts.sum())
    if not total > 0 or int((counts > 0).sum()) < 2:
        return None, {}
    mu = float((counts * centres).sum()) / total
    var = float((counts * (centres - mu) ** 2).sum()) / total
    if not var > 0:
        return None, {}
    cc = np.cumsum(counts)
    cm = np.cumsum(counts * centres)
    tm = float((counts * centres).sum())
    res = {}
    for s in cand_idx:
        n0 = float(cc[s]); n1 = total - n0
        if not (n0 > 0 and n1 > 0):
            continue
        m0 = float(cm[s]) / n0
        m1 = (tm - float(cm[s])) / n1
        p0 = n0 / total; p1 = n1 / total
        res[s] = p0 * p1 * (m0 - m1) ** 2 / var
    return True, res


def bmax_otsu(payload):
    edges = np.asarray(payload["bin_edges"], dtype=float)
    B = len(edges) - 1
    centres = (edges[:-1] + edges[1:]) / 2.0
    lo, hi = payload["threshold_range"]
    cutoff = payload["bmax_cutoff"]
    cand = [s for s in range(0, B - 1) if lo <= edges[s + 1] <= hi]
    tiles = payload["tiles"]
    tile_bmax = []
    selected = []
    pooled = np.zeros(B, dtype=float)
    for k, t in enumerate(tiles):
        bm = None
        if 2 * t["valid_pixels"] >= t["tile_pixels"]:
            c = np.asarray(t["counts"], dtype=float)
            ok, res = _eta(c, centres, cand)
            if ok and res:
                bm = float(max(res.values()))
        tile_bmax.append(bm)
        if bm is not None and bm > cutoff:
            selected.append(k)
            pooled += np.asarray(t["counts"], dtype=float)
    if not selected:
        return {"status": "NO_BIMODAL_TILE", "tile_bmax": tile_bmax,
                "selected_tiles": [], "split_index": None,
                "threshold": None, "criterion": None,
                "pooled": [float(x) for x in pooled]}
    ok, res = _eta(pooled, centres, cand)
    if not ok or not res:
        return {"status": "NO_BIMODAL_TILE", "tile_bmax": tile_bmax,
                "selected_tiles": [], "split_index": None,
                "threshold": None, "criterion": None,
                "pooled": [float(x) for x in pooled]}
    mx = max(res.values())
    s = min(k for k, v in res.items() if v >= mx - 1e-12)
    return {"status": "OK", "tile_bmax": tile_bmax, "selected_tiles": selected,
            "split_index": int(s), "threshold": float(edges[s + 1]),
            "criterion": float(res[s]), "pooled": [float(x) for x in pooled]}


def _parse_hist(h):
    if h is None:
        return [0.0] * 256
    if isinstance(h, dict):
        h = h.get("histogram", h)
    if h is None or len(h) == 0:
        return [0.0] * 256
    out = []
    for r in h:
        if not isinstance(r, (list, tuple)) or len(r) != 2:
            raise ValueError("malformed histogram")
        out.append(float(r[1]))
    if len(out) != 256:
        raise ValueError("malformed histogram")
    return out


def _num(x):
    x = float(x)
    return int(round(x)) if x == int(x) else x


def main():
    import ee
    import runner_io_main as rio
    task = json.load(open("task.json", encoding="utf-8"))
    inp = rio.get_inputs()
    if isinstance(inp, dict):
        county = inp["county_mask"]; wc = inp["jrc_waterclass"]; vo = inp["jrc_valid_obs"]
    else:
        county, wc, vo = inp[0], inp[1], inp[2]
    crs = task["crs"]
    tr = task["window_transform"]
    x0, y1 = tr[2], tr[5]
    ts = task["tile_size"]
    px = tr[0]
    edges = [-40 + i * (50 / 256) for i in range(257)]
    rng = task["threshold_range"]

    def rect(c0, r0, w, h):
        xa = x0 + c0 * px; xb = x0 + (c0 + w) * px
        yt = y1 - r0 * px; yb = y1 - (r0 + h) * px
        return ee.Geometry.Rectangle([xa, yb, xb, yt], proj=ee.Projection(crs), geodesic=False)

    reducer = ee.Reducer.fixedHistogram(-40, 10, 256, False).unweighted()

    def vv_of(i):
        return ee.Image(i).select("VV")

    def stats(vv):
        img = vv.updateMask(county)
        hs = []; cs = []
        for i in range(8):
            for j in range(8):
                g = rect(j * ts, i * ts, ts, ts)
                hs.append(img.reduceRegion(reducer=reducer, geometry=g, crs=crs,
                          crsTransform=tr, maxPixels=task["max_pixels"],
                          tileScale=task["tile_scale"], bestEffort=False).get("VV"))
                cs.append(img.reduceRegion(reducer=ee.Reducer.count(), geometry=g, crs=crs,
                          crsTransform=tr, maxPixels=task["max_pixels"],
                          tileScale=task["tile_scale"], bestEffort=False).get("VV"))
        return ee.Dictionary({"h": hs, "c": cs}).getInfo()

    def run(i):
        vv = vv_of(i)
        r = stats(vv)
        tiles = []; vp = []
        for k in range(64):
            c = r["c"][k]
            c = int(c) if c is not None else 0
            vp.append(c)
            tiles.append({"counts": _parse_hist(r["h"][k]), "valid_pixels": c,
                          "tile_pixels": ts * ts})
        res = bmax_otsu({"bin_edges": edges, "tiles": tiles,
                         "bmax_cutoff": task["bmax_cutoff"],
                         "threshold_range": rng})
        return vv, vp, res

    vv_pre, vp_pre, r_pre = run(task["pre_id"])
    vv_post, vp_post, r_post = run(task["post_id"])

    masked = ee.Image(0).updateMask(ee.Image(0))

    def water(vv, r):
        if r["status"] != "OK":
            return masked
        return vv.lt(r["threshold"]).updateMask(county)

    w_pre = water(vv_pre, r_pre)
    w_post = water(vv_post, r_post)
    wcu = wc.unmask(0)
    known = (wcu.gte(1).And(wcu.lte(3))).Or(wc.mask().Not().And(vo.unmask(0).gt(0)))
    perm = wcu.eq(3)
    if r_pre["status"] == "OK" and r_post["status"] == "OK":
        flood = w_post.And(w_pre.Not()).And(perm.Not()).updateMask(known).updateMask(county)
    else:
        flood = masked

    outputs = {}
    outputs["pre_water"] = rio.save_raster(w_pre, "pre_water")
    outputs["post_water"] = rio.save_raster(w_post, "post_water")
    outputs["flood"] = rio.save_raster(flood, "flood")

    def pack(vp, r):
        return {"status": r["status"], "tile_valid_pixels": [int(v) for v in vp],
                "tile_bmax": r["tile_bmax"], "selected_tiles": r["selected_tiles"],
                "split_index": r["split_index"], "threshold": r["threshold"],
                "criterion": r["criterion"],
                "pooled_histogram_counts": [_num(x) for x in r["pooled"]]}

    ok = r_pre["status"] == "OK" and r_post["status"] == "OK"
    out = {"status": "OK" if ok else "NO_BIMODAL_TILE",
           "pre": pack(vp_pre, r_pre), "post": pack(vp_post, r_post),
           "outputs": outputs}
    with open("result.json", "w", encoding="utf-8") as f:
        json.dump(out, f, allow_nan=False)


if __name__ == "__main__":
    main()
