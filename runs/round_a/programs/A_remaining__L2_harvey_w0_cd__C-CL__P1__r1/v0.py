import json, math


def cd_threshold(n, sum_d, sum_d2, k):
    n = int(n)
    if n <= 0:
        return {"status": "NO_VALID_PIXELS", "mean": None, "std": None, "threshold": None}
    mean = float(sum_d) / n
    var = float(sum_d2) / n - mean ** 2
    std = math.sqrt(max(var, 0.0))
    return {"status": "OK", "mean": mean, "std": std, "threshold": mean - float(k) * std}


def main():
    import ee
    import runner_io_main as R
    cfg = json.load(open("task.json", encoding="utf-8"))
    inp = R.get_inputs()
    if isinstance(inp, dict):
        county = inp["county_mask"]
        wc = inp["jrc_waterclass"]
        vo = inp["jrc_valid_obs"]
    else:
        county, wc, vo = inp
    crs = cfg["crs"]
    tr = cfg["window_transform"]
    W, H = cfg["width"], cfg["height"]
    x0, y0 = tr[2], tr[5]
    x1 = x0 + tr[0] * W
    y1 = y0 + tr[4] * H
    rect = ee.Geometry.Rectangle([min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1)],
                                 proj=ee.Projection(crs), geodesic=False)

    pre = ee.Image(cfg["pre_id"]).select("VV").toDouble()
    post = ee.Image(cfg["post_id"]).select("VV").toDouble()
    d = post.subtract(pre).rename("D")
    cm = county.mask().And(county.eq(1)) if False else county
    both = pre.mask().And(post.mask())
    dom = d.updateMask(both).updateMask(cm)
    comb = ee.Image.cat([dom.rename("n"), dom.rename("s"), dom.pow(2).rename("s2")])
    red = (ee.Reducer.count().forEach(["n"])
           .combine(ee.Reducer.sum().forEach(["s", "s2"]), sharedInputs=False))
    res = comb.reduceRegion(reducer=red, geometry=rect, crs=crs, crsTransform=tr,
                            maxPixels=cfg["max_pixels"], tileScale=cfg["tile_scale"],
                            bestEffort=False).getInfo()
    n = int(res.get("n") or 0)
    sd = float(res.get("s") or 0) if n > 0 else 0
    sd2 = float(res.get("s2") or 0) if n > 0 else 0
    r = cd_threshold(n, sd, sd2, cfg["k"])

    known = wc.eq(1).Or(wc.eq(2)).Or(wc.eq(3)).unmask(0).Or(
        wc.mask().Not().And(vo.unmask(0).gt(0)))
    known = known.And(wc.mask().Not().Or(wc.gte(1)).Or(wc.mask().Not()))
    # explicit 0 is unknown: handled since known only true for 1,2,3 or masked+obs
    perm = wc.eq(3).unmask(0)
    if r["status"] == "OK":
        flood = d.lt(ee.Number(r["threshold"])).And(perm.Not())
        img = flood.rename("flood").toUint8()
        valid = both.And(known)
    else:
        img = ee.Image.constant(0).toUint8().rename("flood")
        valid = ee.Image.constant(0)
    img = img.updateMask(valid.And(county.mask())).updateMask(valid)
    img = img.unmask(0).updateMask(valid)
    img = img.updateMask(county.mask())
    receipt = R.save_raster(img, "flood")
    out = {"status": r["status"], "n": n, "sum_d": sd if n > 0 else 0,
           "sum_d2": sd2 if n > 0 else 0, "mean": r["mean"], "std": r["std"],
           "threshold": r["threshold"], "outputs": {"flood": receipt}}
    with open("result.json", "w", encoding="utf-8") as f:
        json.dump(out, f, allow_nan=False)


if __name__ == "__main__":
    main()
