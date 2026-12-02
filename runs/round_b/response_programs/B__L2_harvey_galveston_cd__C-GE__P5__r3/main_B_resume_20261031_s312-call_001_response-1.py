import ee, json

ee.Initialize(project="YOUR_EE_PROJECT")
crs = "EPSG:5070"
tr = [10, 0, 70330, 0, -10, 721860]
width = 4096
height = 4096
left, top = tr[2], tr[5]
rect = ee.Geometry.Rectangle([left, top - height * 10, left + width * 10, top], proj=ee.Projection(crs), geodesic=False)

raw_county = ee.Image("projects/YOUR_EE_PROJECT/assets/s24_20261027_harvey_galveston_county_10m").select("b1")
county = raw_county.updateMask(raw_county.eq(1)).rename("county")

pre = ee.Image("COPERNICUS/S1_GRD/S1B_IW_GRDH_1SDV_20170818T122205_20170818T122235_006994_00C525_B566").select("VV").toDouble()
post = ee.Image("COPERNICUS/S1_GRD/S1B_IW_GRDH_1SDV_20170830T122203_20170830T122232_007169_00CA2C_E7BF").select("VV").toDouble()

d = post.subtract(pre).updateMask(county).rename("d")
d2 = d.multiply(d).rename("d2")
comb = ee.Image.cat([d, d2])

res = comb.reduceRegion(
    reducer=ee.Reducer.count().combine(ee.Reducer.sum(), sharedInputs=True).unweighted(),
    geometry=rect,
    crs=crs,
    crsTransform=tr,
    maxPixels=100000000,
    tileScale=4,
    bestEffort=False
).getInfo()
print(json.dumps(res))
