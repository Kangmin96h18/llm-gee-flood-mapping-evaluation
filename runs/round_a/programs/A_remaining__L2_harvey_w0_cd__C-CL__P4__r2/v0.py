import json, math
import runner_io_main
import ee


def cd_threshold(n, sum_d, sum_d2, k):
    n = int(n)
    if n <= 0:
        return {"status": "NO_VALID_PIXELS", "mean": None, "std": None, "threshold": None}
    mean = sum_d / n
    var = sum_d2 / n - mean ** 2
    std = math.sqrt(max(var, 0.0))
    return {"status": "OK", "mean": mean, "std": std, "threshold": mean - k * std}


def _get(inp, name):
    if isinstance(inp, dict):
        return inp[name]
    return getattr(inp, name)


if __name__ == "__main__":
    task = json.load(open("task.json", encoding="utf-8"))
    inp = runner_io_main.get_inputs()
    county = _get(inp, "county_mask")
    wc = _get(inp, "jrc_waterclass")
    vo = _get(inp, "jrc_valid_obs")

    pre = ee.Image(task["pre_id"]).select("VV").toDouble()
    post = ee.Image(task["post_id"]).select("VV").toDouble()
    d = post.subtract(pre).rename("d")
    dom = d.updateMask(county.mask().And(county.gt(-1e9)).And(county.eq(1)) if False else county)
    dom = dom.updateMask(pre.mask()).updateMask(post.mask())
    stats_img = dom.addBands(dom.pow(2).rename("d2"))

    crs = task["crs"]
    tr = task["window_transform"]
    W, H = task["width"], task["height"]
    x0, y0 = tr[2], tr[5]
    x1, y1 = x0 + tr[0] * W, y0 + tr[4] * H
    rect = ee.Geometry.Rectangle([x0, y1, x1, y0], proj=ee.Projection(crs), geodesic=False)
    reducer = ee.Reducer.count().combine(ee.Reducer.sum(), sharedInputs=True)
    res = stats_img.reduceRegion(
        reducer=reducer, geometry=rect, crs=crs, crsTransform=tr,
        maxPixels=task["max_pixels"], tileScale=task["tile_scale"], bestEffort=False
    ).getInfo()
    n = int(res.get("d_count") or 0)
    sd = float(res.get("d_sum") or 0.0) if n > 0 else 0
    sd2 = float(res.get("d2_sum") or 0.0) if n > 0 else 0
    r = cd_threshold(n, sd, sd2, task["k"])

    if r["status"] == "OK":
        T = r["threshold"]
        w = wc.unmask(-1)
        known = w.gte(1).And(w.lte(3)).Or(w.eq(-1).And(vo.unmask(0).gt(0)))
        perm = w.eq(3)
        valid = pre.mask().And(post.mask()).And(known)
        out = d.unmask(0).lt(T).where(perm, 0).toUint8()
        out = out.updateMask(valid).updateMask(county)
    else:
        out = ee.Image.constant(0).toUint8().updateMask(ee.Image.constant(0))
    receipt = runner_io_main.save_raster(out, "flood")

    result = {
        "status": r["status"], "n": n, "sum_d": sd, "sum_d2": sd2,
        "mean": r["mean"], "std": r["std"], "threshold": r["threshold"],
        "outputs": {"flood": receipt},
    }
    with open("result.json", "w", encoding="utf-8") as f:
        json.dump(result, f, allow_nan=False)
