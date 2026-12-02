import ee

ee.Initialize(project="YOUR_EE_PROJECT")

county_raw = ee.Image("projects/YOUR_EE_PROJECT/assets/s24_20261027_harvey_liberty_county_10m").select("b1")
county = county_raw.updateMask(county_raw.eq(1)).rename("county")

pre = ee.Image("COPERNICUS/S1_GRD/S1B_IW_GRDH_1SDV_20170818T122205_20170818T122235_006994_00C525_B566").select("VV").toDouble()
post = ee.Image("COPERNICUS/S1_GRD/S1B_IW_GRDH_1SDV_20170830T122203_20170830T122232_007169_00CA2C_E7BF").select("VV").toDouble()

d = post.subtract(pre).toDouble().updateMask(county).rename("d")
d2 = d.multiply(d).toDouble().rename("d2")

crs = "EPSG:5070"
tr = [10, 0, 95930, 0, -10, 829380]
width, height = 4096, 4096
left, top = tr[2], tr[5]
geom = ee.Geometry.Rectangle([left, top - height * 10, left + width * 10, top], proj=ee.Projection(crs), geodesic=False)

reducer = ee.Reducer.count().unweighted().combine(ee.Reducer.sum().unweighted(), sharedInputs=True)
stats = ee.Image.cat(d, d2).reduceRegion(
    reducer=reducer,
    geometry=geom,
    crs=crs,
    crsTransform=tr,
    maxPixels=100000000,
    tileScale=4,
    bestEffort=False
).getInfo()

print(stats)
