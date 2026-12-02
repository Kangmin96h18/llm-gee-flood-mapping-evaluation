import ee
a = ee.Image("COPERNICUS/S1_GRD/S1B_IW_GRDH_1SDV_20170818T122205_20170818T122235_006994_00C525_B566").select("VV").toDouble()
b = ee.Image("COPERNICUS/S1_GRD/S1B_IW_GRDH_1SDV_20170830T122203_20170830T122232_007169_00CA2C_E7BF").select("VV").toDouble()
rect = ee.Geometry.Rectangle([[49850,747460],[90810,788420]], proj=ee.Projection("EPSG:5070"), geodesic=False)
TF=[10,0,49850,0,-10,788420]
PR = ee.Projection("EPSG:5070", TF)
def stats(d, m):
    img = ee.Image.cat([d.rename("d"), d.multiply(d).rename("d2")]).updateMask(m)
    red = ee.Reducer.count().combine(ee.Reducer.sum(), sharedInputs=True)
    return img.reduceRegion(reducer=red, geometry=rect, crs="EPSG:5070", crsTransform=TF, maxPixels=100000000, tileScale=4, bestEffort=False).getInfo()
m = a.mask().And(b.mask())
print("default post-pre", stats(b.subtract(a), m))
print("default pre-post", stats(a.subtract(b), m))
print("reproj both then sub", stats(b.reproject(PR).subtract(a.reproject(PR)), m))
print("mean of default", stats(b.subtract(a), ee.Image(1).byte().updateMask(ee.Image(1))))
