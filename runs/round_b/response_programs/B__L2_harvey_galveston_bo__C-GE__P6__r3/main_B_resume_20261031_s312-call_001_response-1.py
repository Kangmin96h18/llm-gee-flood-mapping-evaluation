import ee, json
ee.Initialize(project="YOUR_EE_PROJECT")
crs = "EPSG:5070"
tr = [10, 0, 70330, 0, -10, 721860]
county = ee.Image("projects/YOUR_EE_PROJECT/assets/s24_20261027_harvey_galveston_county_10m").select("b1")
county = county.updateMask(county.eq(1)).rename("county")
pre = ee.Image("COPERNICUS/S1_GRD/S1B_IW_GRDH_1SDV_20170818T122205_20170818T122235_006994_00C525_B566").select("VV").toDouble().updateMask(county)

def region(row, col, size=512):
    left, top = tr[2] + col * 10, tr[5] - row * 10
    return ee.Geometry.Rectangle([left, top - size * 10, left + size * 10, top], proj=ee.Projection(crs), geodesic=False)

feats = []
for i in range(8):
    for j in range(8):
        tid = 8 * i + j
        feats.append(ee.Feature(region(i*512, j*512, 512), {"tid": tid}))
fc = ee.FeatureCollection(feats)

comb = ee.Reducer.fixedHistogram(-40, 10, 256, False).unweighted().combine(
    ee.Reducer.count().unweighted(), sharedInputs=True
)
res = pre.reduceRegions(
    collection=fc,
    reducer=comb,
    crs=crs,
    crsTransform=tr,
    tileScale=4
).getInfo()

# Compare with single reduceRegion on tile 0 and 35
r0 = pre.reduceRegion(
    reducer=comb,
    geometry=region(0, 0, 512),
    crs=crs,
    crsTransform=tr,
    maxPixels=100000000,
    tileScale=4,
    bestEffort=False
).getInfo()
print("r0:", r0.keys(), r0.get("VV_count"))
p0 = [f["properties"] for f in res["features"] if f["properties"]["tid"] == 0][0]
print("p0:", p0.keys(), p0.get("count"))
print("match count:", r0.get("VV_count") == p0.get("count"))
print("match hist:", r0.get("VV_histogram") == p0.get("histogram"))
