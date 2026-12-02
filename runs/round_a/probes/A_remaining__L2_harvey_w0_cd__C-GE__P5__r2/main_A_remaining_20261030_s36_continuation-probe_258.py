import ee
import json

crs = "EPSG:5070"
tr = [10, 0, 49850, 0, -10, 788420]
width = 4096
height = 4096
left, top = tr[2], tr[5]
rect = ee.Geometry.Rectangle([left, top - height * 10, left + width * 10, top], proj=ee.Projection(crs), geodesic=False)

county = ee.Image("projects/YOUR_EE_PROJECT/assets/main_study_s12a_20261021/harris_county_parent_10m_sample").select("b1")
pre = ee.Image("COPERNICUS/S1_GRD/S1B_IW_GRDH_1SDV_20170818T122205_20170818T122235_006994_00C525_B566").select("VV").toDouble()
post = ee.Image("COPERNICUS/S1_GRD/S1B_IW_GRDH_1SDV_20170830T122203_20170830T122232_007169_00CA2C_E7BF").select("VV").toDouble()

d = post.subtract(pre).rename("D").updateMask(county).updateMask(pre.mask()).updateMask(post.mask())
d2 = d.multiply(d).rename("D2")
comb = d.addBands(d2)

stats = comb.reduceRegion(
    reducer=ee.Reducer.count().combine(ee.Reducer.sum(), sharedInputs=True).unweighted(),
    geometry=rect,
    crs=crs,
    crsTransform=tr,
    maxPixels=100000000,
    tileScale=4,
    bestEffort=False
).getInfo()
print(json.dumps(stats))
