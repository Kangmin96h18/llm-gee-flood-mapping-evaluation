import ee, json

crs = "EPSG:5070"
tr = [10, 0, 70330, 0, -10, 721860]
county_id = "projects/YOUR_EE_PROJECT/assets/s24_20261027_harvey_galveston_county_10m"
pre_id = "COPERNICUS/S1_GRD/S1B_IW_GRDH_1SDV_20170818T122205_20170818T122235_006994_00C525_B566"

raw_county = ee.Image(county_id).select("b1")
county = raw_county.updateMask(raw_county.eq(1)).rename("county")
pre_img = ee.Image(pre_id).select("VV").toDouble().updateMask(county)

features = []
for i in range(8):
    for j in range(8):
        row = i * 512
        col = j * 512
        left = tr[2] + col * tr[0]
        top = tr[5] + row * tr[4]
        right = left + 512 * tr[0]
        bottom = top + 512 * tr[4]
        geom = ee.Geometry.Rectangle([left, bottom, right, top], proj=ee.Projection(crs), geodesic=False)
        features.append(ee.Feature(geom, {"tile_id": 8 * i + j}))

fc = ee.FeatureCollection(features)
comb_reducer = ee.Reducer.fixedHistogram(-40, 10, 256, False).unweighted().combine(
    ee.Reducer.count().unweighted(), sharedInputs=True
)

res_rr = pre_img.reduceRegions(
    collection=fc,
    reducer=comb_reducer,
    crs=crs,
    crsTransform=tr,
    tileScale=4
).getInfo()

# Compare tile 27 with reduceRegion
t_id = 27
i, j = divmod(t_id, 8)
left = tr[2] + (j * 512) * tr[0]
top = tr[5] + (i * 512) * tr[4]
geom27 = ee.Geometry.Rectangle([left, top - 512 * 10, left + 512 * 10, top], proj=ee.Projection(crs), geodesic=False)
res_single = pre_img.reduceRegion(
    reducer=comb_reducer,
    geometry=geom27,
    crs=crs,
    crsTransform=tr,
    maxPixels=100000000,
    tileScale=4,
    bestEffort=False
).getInfo()

feat27 = [f["properties"] for f in res_rr["features"] if f["properties"]["tile_id"] == 27][0]
print("Single keys:", res_single.keys())
print("RR keys:", feat27.keys())
print("Count match:", res_single.get("VV_count") == feat27.get("count") or res_single.get("VV_count") == feat27.get("VV_count"))
print("Single count:", res_single.get("VV_count"))
print("RR props:", {k: v for k, v in feat27.items() if k != "VV_histogram" and k != "histogram"})
print("Hist match:", res_single.get("VV_histogram") == feat27.get("VV_histogram") or res_single.get("VV_histogram") == feat27.get("histogram"))
