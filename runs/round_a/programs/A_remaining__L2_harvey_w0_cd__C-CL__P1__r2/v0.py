import json, math
import ee
import runner_io_main


def cd_threshold(n, sum_d, sum_d2, k):
    n = int(n)
    if n <= 0:
        return {"status": "NO_VALID_PIXELS", "mean": None, "std": None, "threshold": None}
    mean = sum_d / n
    var = sum_d2 / n - mean ** 2
    std = math.sqrt(max(var, 0.0))
    return {"status": "OK", "mean": mean, "std": std, "threshold": mean - k * std}


def main():
    task = json.load(open("task.json", encoding="utf-8"))
    inp = runner_io_main.get_inputs()
    if isinstance(inp, dict):
        county = inp["county_mask"]
        wc = inp["jrc_waterclass"]
        vo = inp["jrc_valid_obs"]
    else:
        county, wc, vo = inp[0], inp[1], inp[2]

    crs = task["crs"]
    tr = task["window_transform"]
    W, H = task["width"], task["height"]
    k = float(task["k"])

    def rp(img):
        return img.reproject(ee.Projection(crs, tr))

    pre = rp(ee.Image(task["pre_id"]).select("VV").toDouble())
    post = rp(ee.Image(task["post_id"]).select("VV").toDouble())
    cty = rp(county.select(0) if True else county)
    wcr = rp(wc)
    vor = rp(vo)

    cmask = cty.mask().And(cty.eq(1))
    valid = pre.mask().And(post.mask())
    D = post.subtract(pre)
    dom = cmask.And(valid)

    # rectangle in CRS coords
    x0, y0 = tr[2], tr[5]
    x1, y1 = x0 + tr[0] * W, y0 + tr[4] * H
    rect = ee.Geometry.Rectangle([min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1)],
                                 proj=ee.Projection(crs), geodesic=False)

    Dm = D.updateMask(dom)
    stack = ee.Image.cat([Dm.rename("d"), Dm.multiply(Dm).rename("d2")])
    reducer = (ee.Reducer.count().combine(ee.Reducer.sum(), sharedInputs=True))
    res = stack.select(["d"]).reduceRegion(
        reducer=reducer, geometry=rect, crs=crs, crsTransform=tr,
        maxPixels=task["max_pixels"], tileScale=task["tile_scale"], bestEffort=False).getInfo()
    res2 = stack.select(["d2"]).reduceRegion(
        reducer=ee.Reducer.sum(), geometry=rect, crs=crs, crsTransform=tr,
        maxPixels=task["max_pixels"], tileScale=task["tile_scale"], bestEffort=False).getInfo()
    n = int(res.get("d_count") or 0)
    sd = float(res.get("d_sum") or 0.0)
    sd2 = float(res2.get("d2") or 0.0)
    if n == 0:
        sd = 0.0
        sd2 = 0.0

    out = cd_threshold(n, sd, sd2, k)

    outputs = {}
    if out["status"] == "OK":
        T = out["threshold"]
        known = wcr.mask().And(wcr.gte(1).And(wcr.lte(3))).Or(
            wcr.mask().Not().And(vor.unmask(0).gt(0)))
        perm = wcr.unmask(-1).eq(3)
        flood = D.lt(T).unmask(0)
        flood = flood.where(perm, 0)
        final = flood.updateMask(dom.And(known)).toUint8().rename("flood")
    else:
        final = ee.Image.constant(0).updateMask(ee.Image.constant(0)).toUint8().rename("flood")
    outputs["flood"] = runner_io_main.save_raster(final, "flood")

    result = {"status": out["status"], "n": n, "sum_d": sd, "sum_d2": sd2,
              "mean": out["mean"], "std": out["std"], "threshold": out["threshold"],
              "outputs": outputs}
    with open("result.json", "w", encoding="utf-8") as f:
        json.dump(result, f, allow_nan=False)


if __name__ == "__main__":
    main()
