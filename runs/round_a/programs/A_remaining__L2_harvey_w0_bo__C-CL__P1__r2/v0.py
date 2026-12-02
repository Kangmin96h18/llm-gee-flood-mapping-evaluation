import json, math
from concurrent.futures import ThreadPoolExecutor


def _eta_all(counts, centers, lo_edge_ok):
    pass


def bmax_otsu(payload):
    edges = [float(e) for e in payload["bin_edges"]]
    tiles = payload["tiles"]
    cutoff = float(payload["bmax_cutoff"])
    lo, hi = payload["threshold_range"]
    B = len(edges) - 1
    x = [(edges[i] + edges[i + 1]) / 2.0 for i in range(B)]
    splits = [s for s in range(B - 1) if lo <= edges[s + 1] <= hi]

    def etas(counts):
        c = [float(v) for v in counts]
        tot = sum(c)
        if tot <= 0 or sum(1 for v in c if v > 0) < 2:
            return {}
        mu = sum(ci * xi for ci, xi in zip(c, x)) / tot
        var = sum(ci * (xi - mu) ** 2 for ci, xi in zip(c, x)) / tot
        if var <= 0:
            return {}
        out = {}
        cum = 0.0
        cumx = 0.0
        pre = []
        for i in range(B):
            cum += c[i]
            cumx += c[i] * x[i]
            pre.append((cum, cumx))
        for s in splits:
            n0, sx0 = pre[s]
            n1 = tot - n0
            if n0 <= 0 or n1 <= 0:
                continue
            m0 = sx0 / n0
            m1 = (cumx - sx0) / n1
            p0 = n0 / tot
            p1 = n1 / tot
            out[s] = p0 * p1 * (m0 - m1) ** 2 / var
        return out

    tile_bmax = []
    selected = []
    pooled = [0.0] * B
    for k, t in enumerate(tiles):
        b = None
        if 2 * int(t["valid_pixels"]) >= int(t["tile_pixels"]):
            e = etas(t["counts"])
            if e:
                b = max(e.values())
        tile_bmax.append(b)
        if b is not None and b > cutoff:
            selected.append(k)
            for i in range(B):
                pooled[i] += float(t["counts"][i])
    if not selected:
        return {"status": "NO_BIMODAL_TILE", "tile_bmax": tile_bmax,
                "selected_tiles": [], "split_index": None,
                "threshold": None, "criterion": None}
    e = etas(pooled)
    if not e:
        return {"status": "NO_BIMODAL_TILE", "tile_bmax": tile_bmax,
                "selected_tiles": [], "split_index": None,
                "threshold": None, "criterion": None}
    emax = max(e.values())
    s = min(k for k, v in e.items() if v >= emax - 1e-12)
    return {"status": "OK", "tile_bmax": tile_bmax, "selected_tiles": selected,
            "split_index": int(s), "threshold": edges[s + 1],
            "criterion": e[s]}


def main():
    import ee
    import runner_io_main as rio
    task = json.load(open("task.json", encoding="utf-8"))
    inputs = rio.get_inputs()
    county = inputs["county_mask"]
    waterclass = inputs["jrc_waterclass"]
    valid_obs = inputs["jrc_valid_obs"]

    crs = task["crs"]
    tr = task["window_transform"]
    W = task["width"]
    ts = task["tile_size"]
    nt = W // ts
    hmin, hmax, hb = task["histogram"]["min"], task["histogram"]["max"], task["histogram"]["bins"]
    edges = [hmin + i * ((hmax - hmin) / hb) for i in range(hb + 1)]

    def vv_of(i):
        return ee.Image(i).select("VV")

    vv = {"pre": vv_of(task["pre_id"]), "post": vv_of(task["post_id"])}
    cmask = county.select("b1") if hasattr(county, "select") else county
    cm = ee.Image(cmask)
    vvm = {k: v.updateMask(cm) for k, v in vv.items()}

    reducer = ee.Reducer.fixedHistogram(hmin, hmax, hb).unweighted()
    cnt_reducer = ee.Reducer.count().unweighted()
    ones_valid = {k: v.mask().rename("v").updateMask(v.mask()).updateMask(cm) for k, v in vv.items()}

    def rect(i, j):
        x0 = tr[2] + tr[0] * (j * ts)
        x1 = tr[2] + tr[0] * ((j + 1) * ts)
        y0 = tr[5] + tr[4] * (i * ts)
        y1 = tr[5] + tr[4] * ((i + 1) * ts)
        return ee.Geometry.Rectangle([min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1)],
                                     proj=ee.Projection(crs), geodesic=False)

    def reduce(img, red, geom):
        return img.reduceRegion(reducer=red, geometry=geom, crs=crs, crsTransform=tr,
                                maxPixels=task["max_pixels"], tileScale=task["tile_scale"],
                                bestEffort=False).getInfo()

    def job(args):
        d, idx = args
        i, j = divmod(idx, nt)
        g = rect(i, j)
        h = reduce(vvm[d], reducer, g)
        c = reduce(vvm[d], cnt_reducer, g)
        return d, idx, h, c

    jobs = [(d, k) for d in ("pre", "post") for k in range(nt * nt)]
    with ThreadPoolExecutor(8) as ex:
        res = list(ex.map(job, jobs))

    def parse_hist(h):
        v = None
        if h:
            v = h.get("VV")
            if v is None and len(h) == 1:
                v = list(h.values())[0]
        if not v:
            return [0.0] * hb
        arr = []
        for row in v:
            arr.append(float(row[1]) if isinstance(row, (list, tuple)) else float(row))
        if len(arr) != hb:
            raise ValueError("malformed histogram")
        return arr

    def parse_cnt(c):
        if not c:
            return 0
        v = c.get("VV")
        return int(v) if v is not None else 0

    data = {"pre": [None] * 64, "post": [None] * 64}
    for d, idx, h, c in res:
        data[d][idx] = (parse_hist(h), parse_cnt(c))

    out = {}
    for d in ("pre", "post"):
        tiles = [{"counts": data[d][k][0], "valid_pixels": data[d][k][1],
                  "tile_pixels": ts * ts} for k in range(nt * nt)]
        r = bmax_otsu({"bin_edges": edges, "tiles": tiles,
                       "bmax_cutoff": task["bmax_cutoff"],
                       "threshold_range": task["threshold_range"]})
        pooled = [0.0] * hb
        for k in r["selected_tiles"]:
            for b in range(hb):
                pooled[b] += tiles[k]["counts"][b]
        pooled = [int(p) if float(p).is_integer() else p for p in pooled]
        out[d] = {"status": r["status"],
                  "tile_valid_pixels": [int(t["valid_pixels"]) for t in tiles],
                  "tile_bmax": r["tile_bmax"],
                  "selected_tiles": r["selected_tiles"],
                  "split_index": r["split_index"],
                  "threshold": r["threshold"],
                  "criterion": r["criterion"],
                  "pooled_histogram_counts": pooled}

    def water(d):
        if out[d]["status"] == "OK":
            w = vv[d].lt(out[d]["threshold"]).updateMask(vv[d].mask())
        else:
            w = ee.Image.constant(0).updateMask(ee.Image.constant(0))
        return w.updateMask(cm).rename("water")

    wc = ee.Image(waterclass).select(0)
    vo = ee.Image(valid_obs).select(0)
    known = wc.eq(1).Or(wc.eq(2)).Or(wc.eq(3)).unmask(0).Or(
        wc.mask().Not().And(vo.unmask(0).gt(0)))
    permanent = wc.eq(3).unmask(0)

    pre_w = water("pre")
    post_w = water("post")
    both_ok = out["pre"]["status"] == "OK" and out["post"]["status"] == "OK"
    if both_ok:
        fl = post_w.And(pre_w.Not()).And(permanent.Not())
        fl = fl.updateMask(pre_w.mask()).updateMask(post_w.mask()).updateMask(known).updateMask(cm)
    else:
        fl = ee.Image.constant(0).updateMask(ee.Image.constant(0)).updateMask(cm)
    fl = fl.rename("flood")

    receipts = {}
    ok = True
    for name, img in (("pre_water", pre_w), ("post_water", post_w), ("flood", fl)):
        try:
            receipts[name] = rio.save_raster(img, name)
        except Exception as e:
            ok = False
            receipts[name] = {"error": str(e)}
    status = "OK" if (both_ok and ok) else "NO_BIMODAL_TILE"
    result = {"status": status, "pre": out["pre"], "post": out["post"], "outputs": receipts}
    with open("result.json", "w", encoding="utf-8") as f:
        json.dump(result, f, allow_nan=False, default=str)


if __name__ == "__main__":
    main()
