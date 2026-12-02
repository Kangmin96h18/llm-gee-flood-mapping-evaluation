import json
import ee

crs = "EPSG:5070"
tr = [10, 0, 95930, 0, -10, 829380]
county_raw = ee.Image("projects/YOUR_EE_PROJECT/assets/s24_20261027_harvey_liberty_county_10m").select("b1")
county = county_raw.updateMask(county_raw.eq(1)).rename("county")
pre_img = ee.Image("COPERNICUS/S1_GRD/S1B_IW_GRDH_1SDV_20170818T122205_20170818T122235_006994_00C525_B566").select("VV").toDouble().updateMask(county)

features = []
for i in range(8):
    for j in range(8):
        tid = 8 * i + j
        row = 512 * i
        col = 512 * j
        left = tr[2] + col * 10
        top = tr[5] - row * 10
        geom = ee.Geometry.Rectangle([left, top - 512 * 10, left + 512 * 10, top], proj=ee.Projection(crs), geodesic=False)
        features.append(ee.Feature(geom, {"tid": tid}))
fc = ee.FeatureCollection(features)

comb_reducer = ee.Reducer.fixedHistogram(-40, 10, 256, False).unweighted().combine(
    reducer2=ee.Reducer.count().unweighted(), sharedInputs=True
)
res = pre_img.reduceRegions(
    collection=fc,
    reducer=comb_reducer,
    crs=crs,
    crsTransform=tr,
    tileScale=4
).getInfo()

t0_geom = ee.Feature(features[35]).geometry()
r0 = pre_img.reduceRegion(
    reducer=comb_reducer,
    geometry=t0_geom,
    crs=crs,
    crsTransform=tr,
    maxPixels=100000000,
    tileScale=4,
    bestEffort=False
).getInfo()

f0 = [f["properties"] for f in res["features"] if f["properties"]["tid"] == 35][0]
print("t35 reduceRegion:", r0.get("VV_count"), len(r0.get("VV_histogram") or []))
print("t35 reduceRegions:", f0.get("count"), len(f0.get("histogram") or []))
print("matches:", r0.get("VV_count") == f0.get("count") and r0.get("VV_histogram") == f0.get("histogram"))
