import json, math
import runner_io_main as rio


def cd_threshold(n, sum_d, sum_d2, k):
    n = int(n)
    if n <= 0:
        return {"status": "NO_VALID_PIXELS", "mean": None, "std": None, "threshold": None}
    mean = sum_d / n
    var = sum_d2 / n - mean ** 2
    std = math.sqrt(max(var, 0.0))
    return {"status": "OK", "mean": mean, "std": std, "threshold": mean - k * std}


if __name__ == "__main__":
    import ee
    task = json.load(open("task.json"))
    inp = rio.get_inputs()
    g = (lambda k: inp[k]) if isinstance(inp, dict) else (lambda k: getattr(inp, k))
    county = g("county_mask")
    wc = g("jrc_waterclass")
    vo = g("jrc_valid_obs")
    crs = task["crs"]
    tr = task["window_transform"]
    W, H = task["width"], task["height"]
    x0, y1 = tr[2], tr[5]
    x1, y0 = x0 + tr[0] * W, y1 + tr[4] * H
    geom = ee.Geometry.Rectangle([x0, y0, x1, y1], proj=ee.Projection(crs), geodesic=False)

    def vv(i):
        return ee.Image(i).select("VV").toDouble()
    pre = vv(task["pre_id"])
    post = vv(task["post_id"])
    D = post.subtract(pre)
    cm = ee.Image(county).select("b1").mask().gt(0) if False else ee.Image(county).select(0)
    valid = pre.mask().And(post.mask()).And(cm.mask())
    Dm = D.updateMask(valid)
    stack = ee.Image.cat([Dm.rename("d"), Dm.pow(2).rename("d2")])
    red = ee.Reducer.count().combine(ee.Reducer.sum(), sharedInputs=False)
    # separate bands: count of d, sum of d, sum of d2
    r = Dm.rename("d").addBands(Dm.pow(2).rename("d2")).reduceRegion(
        reducer=ee.Reducer.count().forEach(["d"]).combine(ee.Reducer.sum().forEach(["d", "d2"]), "", False)
        if False else None, geometry=geom) if False else None
    cnt = Dm.rename("d").reduceRegion(
        reducer=ee.Reducer.count(), geometry=geom, crs=crs, crsTransform=tr,
        maxPixels=task["max_pixels"], tileScale=task["tile_scale"], bestEffort=False)
    sums = stack.reduceRegion(
        reducer=ee.Reducer.sum(), geometry=geom, crs=crs, crsTransform=tr,
        maxPixels=task["max_pixels"], tileScale=task["tile_scale"], bestEffort=False)
    out = ee.Dictionary({"n": cnt.get("d"), "s": sums.get("d"), "s2": sums.get("d2")}).getInfo()
    n = int(out["n"] or 0)
    s = float(out["s"] or 0.0)
    s2 = float(out["s2"] or 0.0)
    if n == 0:
        s = s2 = 0.0
    res = cd_threshold(n, s, s2, task["k"])
    result = {"status": res["status"], "n": n, "sum_d": s, "sum_d2": s2,
              "mean": res["mean"], "std": res["std"], "threshold": res["threshold"],
              "outputs": {}}
    wcu = ee.Image(wc).unmask(-1)
    known = wcu.gte(1).And(wcu.lte(3)).Or(wcu.eq(-1).And(ee.Image(vo).unmask(0).gt(0)))
    perm = wcu.eq(3)
    okmask = valid.And(known)
    if res["status"] == "OK":
        flood = Dm.lt(ee.Number(res["threshold"])).unmask(0)
        img = ee.Image(flood).where(perm, 0)
        img = img.updateMask(okmask).rename("flood").toUint8()
    else:
        img = ee.Image(0).updateMask(ee.Image(0)).rename("flood").toUint8()
    receipt = rio.save_raster(img, "flood")
    result["outputs"] = {"flood": receipt}
    with open("result.json", "w", encoding="utf-8") as f:
        json.dump(result, f, allow_nan=False)
