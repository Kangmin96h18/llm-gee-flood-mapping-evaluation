import json
import math


def kittler_split(counts, bin_edges, threshold_range):
    B = len(counts)
    c = [float(v) for v in counts]
    lo, hi = threshold_range
    none = {"status": "NO_VALID_SPLIT", "split_index": None, "threshold": None, "criterion": None}
    if B < 2 or sum(c) <= 0:
        return none
    x = [(bin_edges[i] + bin_edges[i + 1]) / 2.0 for i in range(B)]
    total = sum(c)
    best = []
    for s in range(B - 1):
        t = bin_edges[s + 1]
        if not (lo <= t <= hi):
            continue
        c0, c1 = c[:s + 1], c[s + 1:]
        if sum(1 for v in c0 if v > 0) < 2 or sum(1 for v in c1 if v > 0) < 2:
            continue
        n0, n1 = sum(c0), sum(c1)
        P0, P1 = n0 / total, n1 / total
        m0 = sum(a * b for a, b in zip(c0, x[:s + 1])) / n0
        m1 = sum(a * b for a, b in zip(c1, x[s + 1:])) / n1
        v0 = sum(a * (b - m0) ** 2 for a, b in zip(c0, x[:s + 1])) / n0
        v1 = sum(a * (b - m1) ** 2 for a, b in zip(c1, x[s + 1:])) / n1
        if not (v0 > 0 and v1 > 0):
            continue
        J = (1 + 2 * (P0 * math.log(math.sqrt(v0)) + P1 * math.log(math.sqrt(v1)))
             - 2 * (P0 * math.log(P0) + P1 * math.log(P1)))
        if math.isfinite(J):
            best.append((s, J))
    if not best:
        return none
    jm = min(j for _, j in best)
    for s, J in best:
        if J <= jm + 1e-12:
            return {"status": "OK", "split_index": int(s),
                    "threshold": float(bin_edges[s + 1]), "criterion": float(J)}
    return none


def main():
    import ee
    import runner_io_s24 as rio
    task = json.load(open("task.json", encoding="utf-8"))
    inp = rio.get_inputs()
    county = inp["county_mask"]
    wc = inp["jrc_waterclass"]
    vo = inp["jrc_valid_obs"]
    crs = task["crs"]
    tr = task["window_transform"]
    W, H = task["width"], task["height"]
    x0, y0 = tr[2], tr[5]
    x1, y1 = x0 + tr[0] * W, y0 + tr[4] * H
    rect = ee.Geometry.Rectangle([x0, y1, x1, y0], proj=ee.Projection(crs), geodesic=False)
    B = 256
    edges = [-40 + i * (50.0 / B) for i in range(B + 1)]

    def vv(i):
        return ee.Image(i).select("VV")

    pre, post = vv(task["pre_id"]), vv(task["post_id"])
    reducer = ee.Reducer.fixedHistogram(-40, 10, 256, False).unweighted()

    def hist(img):
        im = img.updateMask(county)
        r = im.reduceRegion(reducer=reducer, geometry=rect, crs=crs, crsTransform=tr,
                            maxPixels=task["max_pixels"], tileScale=task["tile_scale"],
                            bestEffort=False).get("VV").getInfo()
        if not r:
            return [0.0] * B
        if len(r) != B or any(len(p) != 2 for p in r):
            raise ValueError("malformed histogram")
        return [float(p[1]) for p in r]

    res = {}
    for k, img in (("pre", pre), ("post", post)):
        h = hist(img)
        r = kittler_split(h, edges, task["threshold_range"])
        res[k] = (r, h)

    def water(img, r):
        if r["status"] != "OK":
            return ee.Image(0).updateMask(ee.Image(0)).rename("w").updateMask(county.mask().Not().Not().And(ee.Image(0)))
        return img.lt(r["threshold"]).rename("w").updateMask(county)

    pw = water(pre, res["pre"][0])
    qw = water(post, res["post"][0])
    known = wc.eq(1).Or(wc.eq(2)).Or(wc.eq(3)).Or(wc.mask().Not().And(vo.unmask(0).gt(0)))
    known = known.unmask(0)
    perm = wc.eq(3).unmask(0)
    both = res["pre"][0]["status"] == "OK" and res["post"][0]["status"] == "OK"
    if both:
        fl = qw.And(pw.Not()).And(perm.Not()).rename("f")
        fl = fl.updateMask(known.And(pw.mask()).And(qw.mask()))
        fl = fl.updateMask(county)
    else:
        fl = ee.Image(0).rename("f").updateMask(ee.Image(0))
    receipts = {}
    receipts["pre_water"] = rio.save_raster(pw, "pre_water")
    receipts["post_water"] = rio.save_raster(qw, "post_water")
    receipts["flood"] = rio.save_raster(fl, "flood")

    def d(k):
        r, h = res[k]
        return {"status": r["status"], "split_index": r["split_index"],
                "threshold": r["threshold"], "criterion": r["criterion"],
                "histogram_counts": [int(v) if float(v).is_integer() else v for v in h]}

    out = {"task_id": task["task_id"], "status": "OK" if both else "NO_VALID_SPLIT",
           "pre": d("pre"), "post": d("post"), "outputs": receipts}
    with open("result.json", "w", encoding="utf-8") as f:
        json.dump(out, f, allow_nan=False)


if __name__ == "__main__":
    main()
