import ee, json
try:
    ee.Initialize()
except Exception:
    ee.Initialize(project="YOUR_EE_PROJECT")
red = ee.Reducer.fixedHistogram(-40, 10, 256, False).unweighted()
comb = red.combine(ee.Reducer.count(), None, True)
geom = ee.Geometry.Rectangle([0.0, 0.0, 0.01, 0.01], proj=ee.Projection("EPSG:4326"), geodesic=False)
ct = [0.001, 0, 0, 0, -0.001, 0]
img = ee.Image.constant(-12.5)
r1 = img.reduceRegion(reducer=comb, geometry=geom, crs="EPSG:4326", crsTransform=ct, maxPixels=100000000, tileScale=4, bestEffort=False)
mimg = ee.Image.constant(0).updateMask(ee.Image.constant(0))
r2 = mimg.reduceRegion(reducer=comb, geometry=geom, crs="EPSG:4326", crsTransform=ct, maxPixels=100000000, tileScale=4, bestEffort=False)
batch = ee.Dictionary({"a": r1, "b": r2})
out = batch.getInfo()

def summ(d):
    if d is None:
        return {"is_none": True}
    info = {}
    for k in sorted(d.keys()):
        v = d[k]
        if isinstance(v, list):
            nz = [[i, e] for i, e in enumerate(v) if ((isinstance(e, list) and len(e) >= 2 and e[1] != 0) or (not isinstance(e, list) and e != 0))]
            info[k] = {"len": len(v), "first": v[0] if v else None, "nonzero_head": nz[:6]}
        else:
            info[k] = v
    return info

print(json.dumps({"a": summ(out.get("a")), "b": summ(out.get("b")), "keys": sorted(out.keys())}, default=str))
