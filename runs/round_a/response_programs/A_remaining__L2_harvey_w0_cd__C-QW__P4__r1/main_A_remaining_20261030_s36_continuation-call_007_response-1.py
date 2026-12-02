
import ee
crs = "EPSG:5070"
wt = [10, 0, 49850, 0, -10, 788420]
geom = ee.Geometry.Rectangle([60050, 777460, 62610, 780020], proj=ee.Projection(crs), geodesic=False)
red = ee.Reducer.count().combine(ee.Reducer.sum(), sharedInputs=True).combine(ee.Reducer.minMax(), sharedInputs=True)
county = ee.Image("projects/YOUR_EE_PROJECT/assets/main_study_s12a_20261021/harris_county_parent_10m_sample").select("b1")
pre = ee.Image("COPERNICUS/S1_GRD/S1B_IW_GRDH_1SDV_20170818T122205_20170818T122235_006994_00C525_B566").select("VV").toDouble()
post = ee.Image("COPERNICUS/S1_GRD/S1B_IW_GRDH_1SDV_20170830T122203_20170830T122232_007169_00CA2C_E7BF").select("VV").toDouble()
D = post.subtract(pre)
A = ee.Image.constant(1.0).rename("A").updateMask(county)
B = county.rename("B")
C = ee.Image.constant(1.0).rename("C").updateMask(D)
img = A.addBands(B).addBands(C)
out = img.reduceRegion(reducer=red, geometry=geom, crs=crs, crsTransform=wt, bestEffort=False, maxPixels=100000000, tileScale=4).getInfo()
for k in sorted(out):
    print(k, out[k])
