import json, math
import numpy as np


def kittler_split(counts, bin_edges, threshold_range):
    c = np.asarray(counts, dtype=float)
    e = np.asarray(bin_edges, dtype=float)
    B = len(c)
    nores = {"status": "NO_VALID_SPLIT", "split_index": None, "threshold": None, "criterion": None}
    if B < 2 or len(e) != B + 1 or c.sum() <= 0:
        return nores
    lo, hi = threshold_range
    x = (e[:-1] + e[1:]) / 2.0
    total = c.sum()
    best = []
    for s in range(B - 1):
        t = e[s + 1]
        if not (lo <= t <= hi):
            continue
        c0, c1 = c[:s + 1], c[s + 1:]
        if np.count_nonzero(c0 > 0) < 2 or np.count_nonzero(c1 > 0) < 2:
            continue
        n0, n1 = c0.sum(), c1.sum()
        P0, P1 = n0 / total, n1 / total
        m0 = (c0 * x[:s + 1]).sum() / n0
        m1 = (c1 * x[s + 1:]).sum() / n1
        v0 = (c0 * (x[:s + 1] - m0) ** 2).sum() / n0
        v1 = (c1 * (x[s + 1:] - m1) ** 2).sum() / n1
        if not (v0 > 0 and v1 > 0 and P0 > 0 and P1 > 0):
            continue
        J = 1 + 2 * (P0 * math.log(math.sqrt(v0)) + P1 * math.log(math.sqrt(v1))) \
            - 2 * (P0 * math.log(P0) + P1 * math.log(P1))
        if math.isfinite(J):
            best.append((s, J))
    if not best:
        return nores
    jmin = min(j for _, j in best)
    for s, J in best:
        if J <= jmin + 1e-12:
            return {"status": "OK", "split_index": int(s), "threshold": float(e[s + 1]), "criterion": float(J)}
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
    t = task["window_transform"]
    W, H = task["width"], task["height"]
    x0, y1 = t[2], t[5]
    x1, y0 = x0 + t[0] * W, y1 + t[4] * H
    rect = ee.Geometry.Rectangle([x0, y0, x1, y1], proj=ee.Projection(crs), geodesic=False)
    edges = [-40 + i * (50 / 256) for i in range(257)]

    def vv_of(id_):
        return ee.Image(id_).select("VV").updateMask(county)

    def hist(img):
        r = img.reduceRegion(reducer=ee.Reducer.fixedHistogram(-40, 10, 256, False).unweighted(),
                             geometry=rect, crs=crs, crsTransform=t,
                             maxPixels=task["max_pixels"], tileScale=task["tile_scale"],
                             bestEffort=False).getInfo()
        h = (r or {}).get("VV")
        if not h:
            return [0] * 256
        if len(h) != 256:
            raise ValueError("malformed histogram")
        out = []
        for row in h:
            v = float(row[1])
            out.append(int(round(v)) if abs(v - round(v)) < 1e-9 else v)
        return out

    vvs = {"pre": vv_of(task["pre_id"]), "post": vv_of(task["post_id"])}
    res, cnts = {}, {}
    for k in ("pre", "post"):
        cnts[k] = hist(vvs[k])
        res[k] = kittler_split(cnts[k], edges, task["threshold_range"])

    masked = ee.Image(0).updateMask(ee.Image(0)).rename("VV")
    water = {}
    for k in ("pre", "post"):
        if res[k]["status"] == "OK":
            water[k] = vvs[k].lt(res[k]["threshold"]).rename("water")
        else:
            water[k] = masked
    both_ok = res["pre"]["status"] == "OK" and res["post"]["status"] == "OK"
    if both_ok:
        known = wc.eq(1).Or(wc.eq(2)).Or(wc.eq(3)).unmask(0).Or(
            wc.mask().Not().And(obs.unmask(0).gt(0)))
        perm = wc.eq(3).unmask(0)
        flood = water["post"].And(water["pre"].Not()).And(perm.Not()).updateMask(known).updateMask(county).rename("flood")
    else:
        flood = masked

    outputs = {}
    ok_exports = True
    for name, img in (("pre_water", water["pre"]), ("post_water", water["post"]), ("flood", flood)):
        try:
            outputs[name] = rio.save_raster(img, name)
        except Exception as ex:
            ok_exports = False
            outputs[name] = {"name": name, "status": "failed", "error": str(ex)}

    def d(k):
        r = res[k]
        return {"status": r["status"], "split_index": r["split_index"], "threshold": r["threshold"],
                "criterion": r["criterion"], "histogram_counts": cnts[k]}
    top = "OK" if (both_ok and ok_exports) else "NO_VALID_SPLIT"
    out = {"task_id": task["task_id"], "status": top, "pre": d("pre"), "post": d("post"), "outputs": outputs}
    with open("result.json", "w", encoding="utf-8") as f:
        json.dump(out, f, allow_nan=False)


if __name__ == "__main__":
    main()
