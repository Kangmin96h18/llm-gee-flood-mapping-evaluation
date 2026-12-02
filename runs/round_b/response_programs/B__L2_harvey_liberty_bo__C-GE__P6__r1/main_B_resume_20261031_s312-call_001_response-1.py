import ee
import json

ee.Initialize(project="YOUR_EE_PROJECT")
crs = "EPSG:5070"
tr = [10, 0, 95930, 0, -10, 829380]
county_raw = ee.Image("projects/YOUR_EE_PROJECT/assets/s24_20261027_harvey_liberty_county_10m").select("b1")
county = county_raw.updateMask(county_raw.eq(1)).rename("county")
pre = ee.Image("COPERNICUS/S1_GRD/S1B_IW_GRDH_1SDV_20170818T122205_20170818T122235_006994_00C525_B566").select("VV").updateMask(county)

def region(row, col, size=512):
    left, top = tr[2] + col * 10, tr[5] - row * 10
    return ee.Geometry.Rectangle([left, top - size * 10, left + size * 10, top],
                                 proj=ee.Projection(crs), geodesic=False)

feats = []
for i in range(8):
    for j in range(8):
        tid = 8 * i + j
        feats.append(ee.Feature(region(i * 512, j * 512, 512), {"tid": tid}))
fc = ee.FeatureCollection(feats)

# Compare reduceRegions vs single reduceRegion on tile 0 and tile 35
comb = ee.Reducer.fixedHistogram(-40, 10, 256, False).unweighted().combine(
    ee.Reducer.count().unweighted(), sharedInputs=True
)
res_fc = pre.reduceRegions(
    collection=fc,
    reducer=comb,
    crs=crs,
    crsTransform=tr,
    tileScale=4
).getInfo()

r0_single = pre.reduceRegion(
    reducer=comb,
    geometry=region(0, 0, 512),
    crs=crs,
    crsTransform=tr,
    maxPixels=100000000,
    tileScale=4,
    bestEffort=False
).getInfo()

r35_single = pre.reduceRegion(
    reducer=comb,
    geometry=region(4 * 512, 3 * 512, 512),
    crs=crs,
    crsTransform=tr,
    maxPixels=100000000,
    tileScale=4,
    bestEffort=False
).getInfo()

f0 = [f["properties"] for f in res_fc["features"] if f["properties"]["tid"] == 0][0]
f35 = [f["properties"] for f in res_fc["features"] if f["properties"]["tid"] == 35][0]
print("tile 0 match:", f0["count"] == r0_single["VV_count"], f0["histogram"] == r0_single["VV_histogram"])
print("tile 35 match:", f35["count"] == r35_single["VV_count"], f35["histogram"] == r35_single["VV_histogram"])
