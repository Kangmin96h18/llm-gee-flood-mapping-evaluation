import ee
import json

ee.Initialize(project="YOUR_EE_PROJECT")
county = ee.Image("projects/YOUR_EE_PROJECT/assets/s24_20261027_harvey_galveston_county_10m").select("b1")
county = county.updateMask(county.eq(1)).rename("county")
pre = ee.Image("COPERNICUS/S1_GRD/S1B_IW_GRDH_1SDV_20170818T122205_20170818T122235_006994_00C525_B566").select("VV").updateMask(county)

crs = "EPSG:5070"
tr = [10, 0, 70330, 0, -10, 721860]

features = []
for i in range(8):
    for j in range(8):
        tid = 8 * i + j
        row = 512 * i
        col = 512 * j
        left = tr[2] + col * 10
        top = tr[5] - row * 10
        rect = ee.Geometry.Rectangle([left, top - 512 * 10, left + 512 * 10, top], proj=ee.Projection(crs), geodesic=False)
        features.append(ee.Feature(rect, {"tid": tid}))

fc = ee.FeatureCollection(features)
reducer = ee.Reducer.fixedHistogram(-40, 10, 256, False).unweighted().combine(
    ee.Reducer.count().unweighted(), sharedInputs=True
)
res = pre.reduceRegions(collection=fc, reducer=reducer, crs=crs, crsTransform=tr, tileScale=4).getInfo()
f0 = res["features"][0]["properties"]
print("f0 keys:", f0.keys(), "count:", f0.get("count"))
# compare with single reduceRegion on tile 0 and tile 35
t35 = [f["properties"] for f in res["features"] if f["properties"]["tid"] == 35][0]
r35_geom = features[35].geometry()
r35 = pre.reduceRegion(reducer=reducer, geometry=r35_geom, crs=crs, crsTransform=tr, maxPixels=100000000, tileScale=4, bestEffort=False).getInfo()
print("t35 eq:", t35.get("count") == r35.get("VV_count"), t35.get("histogram") == r35.get("VV_histogram"))
