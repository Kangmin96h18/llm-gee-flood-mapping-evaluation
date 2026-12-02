import json
import math


def kittler_split(counts, bin_edges, threshold_range):
    B = len(counts)
    nores = {"status": "NO_VALID_SPLIT", "split_index": None, "threshold": None, "criterion": None}
    if B < 2 or len(bin_edges) != B + 1:
        return nores
    lo, hi = threshold_range
    c = [float(v) for v in counts]
    x = [(bin_edges[i] + bin_edges[i + 1]) / 2.0 for i in range(B)]
    total = sum(c)
    if not total > 0:
        return nores
    Js = []
    for s in range(B - 1):
        t = bin_edges[s + 1]
        if not (lo <= t <= hi):
            continue
        c0 = c[:s + 1]
        c1 = c[s + 1:]
        if sum(1 for v in c0 if v > 0) < 2 or sum(1 for v in c1 if v > 0) < 2:
            continue
        n0 = sum(c0)
        n1 = sum(c1)
        P0 = n0 / total
        P1 = n1 / total
        m0 = sum(c0[i] * x[i] for i in range(s + 1)) / n0
        m1 = sum(c1[i] * x[s + 1 + i] for i in range(len(c1))) / n1
        v0 = sum(c0[i] * (x[i] - m0) ** 2 for i in range(s + 1)) / n0
        v1 = sum(c1[i] * (x[s + 1 + i] - m1) ** 2 for i in range(len(c1))) / n1
        if not (v0 > 0 and v1 > 0):
            continue
        J = (1 + 2 * (P0 * math.log(math.sqrt(v0)) + P1 * math.log(math.sqrt(v1)))
             - 2 * (P0 * math.log(P0) + P1 * math.log(P1)))
        if not math.isfinite(J):
            continue
        Js.append((s, J))
    if not Js:
        return nores
    jmin = min(j for _, j in Js)
    for s, J in Js:
        if J <= jmin + 1e-12:
            return {"status": "OK", "split_index": int(s),
                    "threshold": float(bin_edges[s + 1]), "criterion": float(J)}
    return nores


def main():
    import ee
    import runner_io_s24 as rio
    task = json.load(open("task.json", encoding="utf-8"))
    inp = rio.get_inputs()
    county = inp["county_mask"]
    jrc = inp["jrc_waterclass"]
    obs = inp["jrc_valid_obs"]
    crs = task["crs"]
    tr = task["window_transform"]
    W, H = task["width"], task["height"]
    x0, y0 = tr[2], tr[5]
    x1, y1 = x0 + tr[0] * W, y0 + tr[4] * H
    rect = ee.Geometry.Rectangle([min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1)],
                                 proj=ee.Projection(crs), geodesic=False)
    nb = 256
    edges = [-40 + i * (50 / nb) for i in range(nb + 1)]

    def vv(i):
        return ee.Image(i).select("VV")

    def hist(img):
        img = img.updateMask(county)
        r = img.reduceRegion(reducer=ee.Reducer.fixedHistogram(-40, 10, 256, False).unweighted(),
                             geometry=rect, crs=crs, crsTransform=tr,
                             maxPixels=task["max_pixels"], tileScale=task["tile_scale"],
                             bestEffort=False).get("VV").getInfo()
        if not r:
            return [0] * nb
        if len(r) != nb:
            raise ValueError("malformed histogram")
        out = []
        for row in r:
            v = float(row[1])
            out.append(int(round(v)) if abs(v - round(v)) < 1e-9 else v)
        return out

    pre = vv(task["pre_id"])
    post = vv(task["post_id"])
    res = {}
    for k, img in (("pre", pre), ("post", post)):
        counts = hist(img)
        res[k] = (counts, kittler_split(counts, edges, task["threshold_range"]))

    def empty():
        return ee.Image(0).rename("w").updateMask(ee.Image(0)).updateMask(county)

    def water(img, r):
        if r["status"] != "OK":
            return empty()
        valid = img.mask()
        w = img.lt(r["threshold"]).unmask(0)
        return w.updateMask(valid).updateMask(county).rename("w")

    pw = water(pre, res["pre"][1])
    qw = water(post, res["post"][1])
    known = jrc.unmask(-1)
    known = known.eq(1).Or(known.eq(2)).Or(known.eq(3)).Or(
        known.eq(-1).And(obs.unmask(0).gt(0)))
    perm = jrc.unmask(0).eq(3)
    both = res["pre"][1]["status"] == "OK" and res["post"][1]["status"] == "OK"
    if both:
        pre_valid = pre.mask()
        post_valid = post.mask()
        fv = (qw.unmask(0).And(pw.unmask(0).Not()).And(perm.Not()))
        flood = (fv.updateMask(pre_valid).updateMask(post_valid)
                 .updateMask(known).updateMask(county).rename("f"))
    else:
        flood = empty()
    outs = {}
    ok = True
    for name, im in (("pre_water", pw), ("post_water", qw), ("flood", flood)):
        try:
            outs[name] = rio.save_raster(im, name)
        except Exception as e:
            ok = False
            outs[name] = {"name": name, "status": "failed", "error": str(e)}

    def d(k):
        c, r = res[k]
        return {"status": r["status"], "split_index": r["split_index"], "threshold": r["threshold"],
                "criterion": r["criterion"], "histogram_counts": c}

    status = "OK" if (both and ok) else "NO_VALID_SPLIT"
    json.dump({"task_id": task["task_id"], "status": status, "pre": d("pre"), "post": d("post"),
               "outputs": outs}, open("result.json", "w", encoding="utf-8"), allow_nan=False)


if __name__ == "__main__":
    main()
