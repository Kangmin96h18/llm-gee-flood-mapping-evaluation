import ee
a = ee.Image("COPERNICUS/S1_GRD/S1B_IW_GRDH_1SDV_20170818T122205_20170818T122235_006994_00C525_B566")
b = ee.Image("COPERNICUS/S1_GRD/S1B_IW_GRDH_1SDV_20170830T122203_20170830T122232_007169_00CA2C_E7BF")
print("A bands", a.bandNames().getInfo())
print("A proj", a.select("VV").projection().getInfo())
print("B proj", b.select("VV").projection().getInfo())
print("A mask sample", a.select("VV").mask().reduceRegion(ee.Reducer.minMax(), ee.Geometry.Rectangle([[49850,747460],[90810,788420]], proj=ee.Projection("EPSG:5070"), geodesic=False), crs="EPSG:5070", crsTransform=[10,0,49850,0,-10,788420], maxPixels=100000000, tileScale=4, bestEffort=False).getInfo())
