import json, math
import numpy as np


def kittler_split(counts, bin_edges, threshold_range):
    c = np.asarray(counts, dtype=float)
    e = np.asarray(bin_edges, dtype=float)
    B = len(c)
    lo, hi = float(threshold_range[0]), float(threshold_range[1])
    nores = {"status": "NO_VALID_SPLIT", "split_index": None, "threshold": None, "criterion": None}
    if B < 2 or len(e) != B + 1 or c.sum() <= 0:
        return nores
    x = (e[:-1] + e[1:]) / 2.0
    tot = c.sum()
    best = []
    for s in range(B - 1):
        if not (lo <= e[s + 1] <= hi):
            continue
        c0, c1 = c[:s + 1], c[s + 1:]
        if (c0 > 0).sum() < 2 or (c1 > 0).sum() < 2:
            continue
        n0, n1 = c0.sum(), c1.sum()
        m0 = (c0 * x[:s + 1]).sum() / n0
        m1 = (c1 * x[s + 1:]).sum() / n1
        v0 = (c0 * (x[:s + 1] - m0) ** 2).sum() / n0
        v1 = (c1 * (x[s + 1:] - m1) ** 2).sum() / n1
        if not (v0 > 0 and v1 > 0):
            continue
        p0, p1 = n0 / tot, n1 / tot
        J = 1 + 2 * (p0 * math.log(math.sqrt(v0)) + p1 * math.log(math.sqrt(v1))) \
            - 2 * (p0 * math.log(p0) + p1 * math.log(p1))
        if math.isfinite(J):
            best.append((s, J))
    if not best:
        return nores
    jm = min(j for _, j in best)
    for s, j in best:
        if j <= jm + 1e-12:
            return {"status": "OK", "split_index": int(s), "threshold": float(e[s + 1]), "criterion": float(j)}
    return nores


def main():
    import ee
    import runner_io_s24 as rio
    task = json.load(open("task.json", encoding="utf-8"))
    inp = rio.get_inputs()
    county = inp["county_mask"]
    wc = inp["jrc_waterclass"]
    obs = inp["jrc_valid_obs"]
    crs = task["crs"]
    tr = task["window_transform"]
    x0 = tr[2]; y1 = tr[5]
    x1 = x0 + tr[0] * task["width"]
    y0 = y1 + tr[4] * task["height"]
    rect = ee.Geometry.Rectangle([x0, y0, x1, y1], proj=ee.Projection(crs), geodesic=False)
    reducer = ee.Reducer.fixedHistogram(-40, 10, 256, False).unweighted()
    edges = [-40 + i * (50 / 256) for i in range(257)]

    def vv_of(i):
        return ee.Image(i).select("VV")

    def hist(vv):
        img = vv.updateMask(county)
        r = img.reduceRegion(reducer=reducer, geometry=rect, crs=crs, crsTransform=tr,
                             maxPixels=task["max_pixels"], tileScale=task["tile_scale"],
                             bestEffort=False).getInfo()
        h = None
        if r:
            h = r.get("VV")
            if h is None and len(r) > 0:
                h = list(r.values())[0]
        if not h:
            return [0.0] * 256
        arr = np.asarray(h, dtype=float)
        if arr.ndim != 2 or arr.shape != (256, 2):
            raise ValueError("malformed histogram")
        return [float(v) for v in arr[:, 1]]

    def num(v):
        return int(v) if float(v).is_integer() else float(v)

    res = {}
    water = {}
    for key, i in (("pre", task["pre_id"]), ("post", task["post_id"])):
        vv = vv_of(i)
        counts = hist(vv)
        out = kittler_split(counts, edges, task["threshold_range"])
        res[key] = (out, counts)
        if out["status"] == "OK":
            water[key] = vv.lt(out["threshold"]).updateMask(county).rename("water")
        else:
            water[key] = ee.Image(0).updateMask(ee.Image(0)).rename("water")
    both = res["pre"][0]["status"] == "OK" and res["post"][0]["status"] == "OK"
    if both:
        known = wc.gte(1).And(wc.lte(3)).unmask(0).Or(wc.mask().Not().And(obs.unmask(0).gt(0)))
        perm = wc.eq(3).unmask(0)
        flood = (water["post"].And(water["pre"].Not()).And(perm.Not())
                 .updateMask(known).updateMask(county).rename("flood"))
    else:
        flood = ee.Image(0).updateMask(ee.Image(0)).rename("flood")
    receipts = {}
    ok = True
    for name, img in (("pre_water", water["pre"]), ("post_water", water["post"]), ("flood", flood)):
        try:
            receipts[name] = rio.save_raster(img, name)
        except Exception as ex:
            ok = False
            receipts[name] = {"name": name, "status": "failed", "error": str(ex)}

    def fmt(k):
        o, c = res[k]
        return {"status": o["status"], "split_index": o["split_index"], "threshold": o["threshold"],
                "criterion": o["criterion"], "histogram_counts": [num(v) for v in c]}
    result = {"task_id": task["task_id"],
              "status": "OK" if (both and ok) else "NO_VALID_SPLIT",
              "pre": fmt("pre"), "post": fmt("post"), "outputs": receipts}
    with open("result.json", "w", encoding="utf-8") as f:
        json.dump(result, f, allow_nan=False)


if __name__ == "__main__":
    main()
