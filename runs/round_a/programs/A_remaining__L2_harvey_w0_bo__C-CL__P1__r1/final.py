import json
import math
import numpy as np


def _eta_all(counts, centers, cand):
    c = np.asarray(counts, dtype=float)
    tot = c.sum()
    if tot <= 0 or np.count_nonzero(c > 0) < 2:
        return {}
    mean = (c * centers).sum() / tot
    var = (c * (centers - mean) ** 2).sum() / tot
    if var <= 0:
        return {}
    out = {}
    cc = np.cumsum(c)
    cs = np.cumsum(c * centers)
    for s in cand:
        n0 = cc[s]
        n1 = tot - n0
        if n0 <= 0 or n1 <= 0:
            continue
        m0 = cs[s] / n0
        m1 = (cs[-1] - cs[s]) / n1
        p0 = n0 / tot
        p1 = n1 / tot
        out[s] = p0 * p1 * (m0 - m1) ** 2 / var
    return out


def bmax_otsu(payload):
    edges = np.asarray(payload["bin_edges"], dtype=float)
    B = len(edges) - 1
    centers = (edges[:-1] + edges[1:]) / 2
    lo, hi = payload["threshold_range"]
    cutoff = payload["bmax_cutoff"]
    cand = [s for s in range(B - 1) if lo <= edges[s + 1] <= hi]
    tile_bmax = []
    selected = []
    pooled = np.zeros(B)
    for k, t in enumerate(payload["tiles"]):
        bm = None
        if 2 * t["valid_pixels"] >= t["tile_pixels"]:
            e = _eta_all(t["counts"], centers, cand)
            if e:
                bm = float(max(e.values()))
        tile_bmax.append(bm)
        if bm is not None and bm > cutoff:
            selected.append(k)
            pooled += np.asarray(t["counts"], dtype=float)
    if not selected:
        return {"status": "NO_BIMODAL_TILE", "tile_bmax": tile_bmax,
                "selected_tiles": [], "split_index": None,
                "threshold": None, "criterion": None}
    e = _eta_all(pooled, centers, cand)
    if not e:
        return {"status": "NO_BIMODAL_TILE", "tile_bmax": tile_bmax,
                "selected_tiles": [], "split_index": None,
                "threshold": None, "criterion": None}
    m = max(e.values())
    s = min(k for k, v in e.items() if v >= m - 1e-12)
    return {"status": "OK", "tile_bmax": tile_bmax, "selected_tiles": selected,
            "split_index": int(s), "threshold": float(edges[s + 1]),
            "criterion": float(e[s])}


def main():
    import ee
    import runner_io_main as R
    task = json.load(open("task.json"))
    inp = R.get_inputs()
    if isinstance(inp, dict):
        county = inp["county_mask"]
        waterclass = inp["jrc_waterclass"]
        validobs = inp["jrc_valid_obs"]
    else:
        county, waterclass, validobs = inp
    crs = task["crs"]
    tr = task["window_transform"]
    W = task["width"]
    H = task["height"]
    ts = task["tile_size"]
    nt = W // ts
    TP = ts * ts
    proj = ee.Projection(crs)

    def grid(img):
        return img.reproject(crs=crs, crsTransform=tr)

    cmask = ee.Image(county).select(0).mask().gt(0) if False else ee.Image(county).select(0)
    cm = cmask.mask()

    def vv_of(i):
        return ee.Image(i).select("VV")

    vvs = {}
    for k in ("pre", "post"):
        vvs[k] = vv_of(task[k + "_id"])

    edges = [-40 + i * (50.0 / 256) for i in range(257)]
    reducer = ee.Reducer.fixedHistogram(-40, 10, 256, False).unweighted()

    def rect(i, j):
        x0 = tr[2] + tr[0] * ts * j
        x1 = x0 + tr[0] * ts
        y0 = tr[5] + tr[4] * ts * i
        y1 = y0 + tr[4] * ts
        return ee.Geometry.Rectangle([min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1)],
                                     proj=proj, geodesic=False)

    def reg(img, red, geom):
        return img.reduceRegion(reducer=red, geometry=geom, crs=crs, crsTransform=tr,
                                maxPixels=task["max_pixels"], tileScale=task["tile_scale"],
                                bestEffort=False)

    res = {}
    for k in ("pre", "post"):
        vv = vvs[k].updateMask(cm)
        cnt_img = vv.rename("VV")
        tiles = []
        valids = []
        for i in range(nt):
            for j in range(nt):
                g = rect(i, j)
                h = reg(cnt_img, reducer, g).get("VV")
                n = reg(cnt_img, ee.Reducer.count(), g).get("VV")
                hv, nv = ee.List([h, n]).getInfo()
                if not hv:
                    counts = [0.0] * 256
                else:
                    if isinstance(hv, dict):
                        hv = hv.get("histogram", hv)
                    arr = np.asarray(hv, dtype=float)
                    if arr.ndim == 2 and arr.shape[1] == 2:
                        counts = arr[:, 1].tolist()
                    else:
                        counts = arr.tolist()
                    if len(counts) != 256:
                        raise ValueError("malformed histogram")
                nv = int(nv or 0)
                valids.append(nv)
                tiles.append({"counts": counts, "valid_pixels": nv, "tile_pixels": TP})
        out = bmax_otsu({"bin_edges": edges, "tiles": tiles,
                         "bmax_cutoff": task["bmax_cutoff"],
                         "threshold_range": task["threshold_range"]})
        pooled = [0.0] * 256
        for t in out["selected_tiles"]:
            for b in range(256):
                pooled[b] += tiles[t]["counts"][b]
        pooled = [int(x) if float(x).is_integer() else x for x in pooled]
        res[k] = {"status": out["status"], "tile_valid_pixels": valids,
                  "tile_bmax": out["tile_bmax"], "selected_tiles": out["selected_tiles"],
                  "split_index": out["split_index"], "threshold": out["threshold"],
                  "criterion": out["criterion"], "pooled_histogram_counts": pooled}

    def water(k):
        vv = vvs[k]
        if res[k]["status"] == "OK":
            return vv.lt(res[k]["threshold"]).rename("w")
        return ee.Image(0).updateMask(ee.Image(0)).rename("w")

    pre_w = water("pre")
    post_w = water("post")
    wc = ee.Image(waterclass).select(0)
    vo = ee.Image(validobs).select(0)
    known = wc.eq(1).Or(wc.eq(2)).Or(wc.eq(3)).unmask(0).Or(
        wc.mask().Not().And(vo.unmask(0).gt(0)))
    perm = wc.eq(3).unmask(0)
    both_ok = res["pre"]["status"] == "OK" and res["post"]["status"] == "OK"
    if both_ok:
        flood = post_w.And(pre_w.Not()).And(perm.Not()).rename("flood")
        flood = flood.updateMask(known)
    else:
        flood = ee.Image(0).updateMask(ee.Image(0)).rename("flood")

    outputs = {}
    outputs["pre_water"] = R.save_raster(pre_w, "pre_water")
    outputs["post_water"] = R.save_raster(post_w, "post_water")
    outputs["flood"] = R.save_raster(flood, "flood")
    status = "OK" if both_ok else "NO_BIMODAL_TILE"
    with open("result.json", "w", encoding="utf-8") as f:
        json.dump({"status": status, "pre": res["pre"], "post": res["post"],
                   "outputs": outputs}, f, allow_nan=False, default=str)


if __name__ == "__main__":
    main()
