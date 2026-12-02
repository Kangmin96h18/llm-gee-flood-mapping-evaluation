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
    both = pre.mask().And(post.mask()).unmask(0)
    cmask = county.mask().unmask(0)
    dom = d.updateMask(both).updateMask(cmask)
    comb = ee.Image.cat([dom.rename("n"), dom.rename("s"), dom.pow(2).rename("s2")])
    red = (ee.Reducer.count().unweighted().forEach(["n"])
           .combine(ee.Reducer.sum().unweighted().forEach(["s", "s2"]), sharedInputs=False))
    res = comb.reduceRegion(reducer=red, geometry=rect, crs=crs, crsTransform=tr,
                            maxPixels=cfg["max_pixels"], tileScale=cfg["tile_scale"],
                            bestEffort=False).getInfo()
    n = int(res.get("n") or 0)
    sd = float(res.get("s") or 0) if n > 0 else 0
    sd2 = float(res.get("s2") or 0) if n > 0 else 0
    r = cd_threshold(n, sd, sd2, cfg["k"])

    inset = wc.eq(1).Or(wc.eq(2)).Or(wc.eq(3)).unmask(0)
    wmasked = wc.mask().Not().unmask(0)
    known = inset.Or(wmasked.And(vo.unmask(0).gt(0)))
    perm = wc.eq(3).unmask(0)
    if r["status"] == "OK":
        flood = d.lt(ee.Number(r["threshold"])).unmask(0).And(perm.Not())
        img = flood.rename("flood").toUint8()
        valid = both.And(known).And(cmask)
    else:
        img = ee.Image.constant(0).toUint8().rename("flood")
        valid = ee.Image.constant(0)
    img = img.updateMask(valid)
    receipt = R.save_raster(img, "flood")
    out = {"status": r["status"], "n": n, "sum_d": sd if n > 0 else 0,
           "sum_d2": sd2 if n > 0 else 0, "mean": r["mean"], "std": r["std"],
           "threshold": r["threshold"], "outputs": {"flood": receipt}}
    with open("result.json", "w", encoding="utf-8") as f:
        json.dump(out, f, allow_nan=False)


if __name__ == "__main__":
    main()
