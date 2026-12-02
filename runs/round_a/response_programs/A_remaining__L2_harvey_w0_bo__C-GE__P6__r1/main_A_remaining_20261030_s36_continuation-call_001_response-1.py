import ee
import json

crs = "EPSG:5070"
tr = [10, 0, 49850, 0, -10, 788420]
pre_id = "COPERNICUS/S1_GRD/S1B_IW_GRDH_1SDV_20170818T122205_20170818T122235_006994_00C525_B566"
county_id = "projects/YOUR_EE_PROJECT/assets/main_study_s12a_20261021/harris_county_parent_10m_sample"

county = ee.Image(county_id).select("b1")
img = ee.Image(pre_id).select("VV").toDouble().updateMask(county)
comb = ee.Image.cat(img.rename("VV"), img.multiply(0).add(1).rename("valid"))

feats = []
for i in range(8):
    for j in range(8):
        row, col = i * 512, j * 512
        left, top = tr[2] + col * 10, tr[5] - row * 10
        geom = ee.Geometry.Rectangle([left, top - 5120, left + 5120, top], proj=ee.Projection(crs), geodesic=False)
        feats.append(ee.Feature(geom, {"tid": 8 * i + j}))

fc = ee.FeatureCollection(feats)
reducer = ee.Reducer.fixedHistogram(-40, 10, 256, False).unweighted().forEachBand(comb.select(["VV"])).combine(
    ee.Reducer.sum().unweighted().forEachBand(comb.select(["valid"])), sharedInputs=False
)
res = comb.reduceRegions(collection=fc, reducer=reducer, crs=crs, crsTransform=tr, tileScale=4).getInfo()

# Compare tile 0 with reduceRegion
g0 = feats[0].geometry()
r0_hist = img.reduceRegion(reducer=ee.Reducer.fixedHistogram(-40, 10, 256, False).unweighted(), geometry=g0, crs=crs, crsTransform=tr, maxPixels=100000000, tileScale=4, bestEffort=False).getInfo()
r0_val = comb.select("valid").reduceRegion(reducer=ee.Reducer.sum().unweighted(), geometry=g0, crs=crs, crsTransform=tr, maxPixels=100000000, tileScale=4, bestEffort=False).getInfo()

f0 = [f["properties"] for f in res["features"] if f["properties"]["tid"] == 0][0]
print("Equal hist:", f0.get("VV") == r0_hist.get("VV"))
print("Equal valid:", f0.get("valid") == r0_val.get("valid"))
print("Sample valid:", f0.get("valid"))
