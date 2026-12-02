import ee, json

crs = "EPSG:5070"
tr = [10, 0, 70330, 0, -10, 721860]
width, height = 4096, 4096
left, top = tr[2], tr[5]
geom = ee.Geometry.Rectangle([left, top - height * 10, left + width * 10, top], proj=ee.Projection(crs), geodesic=False)

raw = ee.Image("projects/YOUR_EE_PROJECT/assets/s24_20261027_harvey_galveston_county_10m").select("b1")
county = raw.updateMask(raw.eq(1)).rename("county")

pre = ee.Image("COPERNICUS/S1_GRD/S1B_IW_GRDH_1SDV_20170818T122205_20170818T122235_006994_00C525_B566").select("VV").toDouble().updateMask(county)
post = ee.Image("COPERNICUS/S1_GRD/S1B_IW_GRDH_1SDV_20170830T122203_20170830T122232_007169_00CA2C_E7BF").select("VV").toDouble().updateMask(county)

d = post.subtract(pre).toDouble().rename("d")
d2 = d.multiply(d).toDouble().rename("d2")

reducer = ee.Reducer.count().combine(ee.Reducer.sum().unweighted(), sharedInputs=True)
stats = ee.Image.cat(d, d2).reduceRegion(
    reducer=reducer,
    geometry=geom,
    crs=crs,
    crsTransform=tr,
    maxPixels=100000000,
    tileScale=4,
    bestEffort=False
).getInfo()
print(json.dumps(stats))
