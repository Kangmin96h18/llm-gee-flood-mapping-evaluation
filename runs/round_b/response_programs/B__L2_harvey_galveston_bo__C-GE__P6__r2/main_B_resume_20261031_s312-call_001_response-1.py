ee.Initialize(project="YOUR_EE_PROJECT")
county_raw = ee.Image("projects/YOUR_EE_PROJECT/assets/s24_20261027_harvey_galveston_county_10m").select("b1")
county = county_raw.updateMask(county_raw.eq(1)).rename("county")
pre_img = ee.Image("COPERNICUS/S1_GRD/S1B_IW_GRDH_1SDV_20170818T122205_20170818T122235_006994_00C525_B566").select("VV").toDouble().updateMask(county)

tr = [10, 0, 70330, 0, -10, 721860]
crs = "EPSG:5070"
feats = []
for i in range(8):
    for j in range(8):
        row = i * 512
        col = j * 512
        left = tr[2] + col * 10
        top = tr[5] - row * 10
        rect = ee.Geometry.Rectangle([left, top - 5120, left + 5120, top], proj=ee.Projection(crs), geodesic=False)
        feats.append(ee.Feature(rect, {"tile_id": i * 8 + j}))

fc = ee.FeatureCollection(feats)
comb = ee.Reducer.fixedHistogram(-40, 10, 256, False).unweighted().combine(
    ee.Reducer.count().unweighted(), sharedInputs=True
)
res = pre_img.reduceRegions(
    collection=fc,
    reducer=comb,
    crs=crs,
    crsTransform=tr,
    tileScale=4
).getInfo()

r0 = pre_img.reduceRegion(
    reducer=comb,
    geometry=feats[0].geometry(),
    crs=crs,
    crsTransform=tr,
    maxPixels=100000000,
    tileScale=4,
    bestEffort=False
).getInfo()

print("fc_0:", res["features"][0]["properties"])
print("r0:", r0)
