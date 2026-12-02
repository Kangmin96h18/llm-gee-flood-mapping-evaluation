import ee, json, time
t0 = time.time()
ee.Initialize(project="YOUR_EE_PROJECT")
crs = "EPSG:5070"
tr = [10, 0, 95930, 0, -10, 829380]
raw = ee.Image("projects/YOUR_EE_PROJECT/assets/s24_20261027_harvey_liberty_county_10m").select("b1")
county = raw.updateMask(raw.eq(1)).rename("county")
pre = ee.Image("COPERNICUS/S1_GRD/S1B_IW_GRDH_1SDV_20170818T122205_20170818T122235_006994_00C525_B566").select("VV").toDouble().updateMask(county)

def region(row, col, size=512):
    left, top = tr[2] + col * 10, tr[5] - row * 10
    return ee.Geometry.Rectangle([left, top - size * 10, left + size * 10, top],
                                 proj=ee.Projection(crs), geodesic=False)

img = ee.Image.cat(pre.rename("VV"), pre.multiply(0).add(1).rename("valid"))
reducer = ee.Reducer.fixedHistogram(-40, 10, 256, False).unweighted().forEachBand(img.select("VV")).combine(
    ee.Reducer.count().unweighted().forEachBand(img.select("valid")), sharedInputs=False
)
# Test 1 tile
r0 = img.reduceRegion(reducer=reducer, geometry=region(0, 0), crs=crs, crsTransform=tr, maxPixels=100000000, tileScale=4, bestEffort=False).getInfo()
print("1 tile time:", time.time() - t0, "keys:", list(r0.keys()), "valid:", r0.get("valid"))
