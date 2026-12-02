import ee
ee.Initialize()
img = ee.Image('COPERNICUS/S1_GRD/S1B_IW_GRDH_1SDV_20170818T122205_20170818T122235_006994_00C525_B566').select('VV').toDouble()
geom = ee.Geometry.Rectangle([49850, 747460, 90810, 788420], proj=ee.Projection('EPSG:5070'), geodesic=False)
d = img.multiply(0.0).rename('d')
img2 = d.addBands(d.rename('d2'))
red = ee.Reducer.count().unweighted().combine(ee.Reducer.sum().unweighted(), sharedInputs=True)
print(img2.reduceRegion(reducer=red, geometry=geom, crs='EPSG:5070', crsTransform=[10,0,49850,0,-10,788420], maxPixels=100000000, tileScale=4, bestEffort=False).getInfo())
print(ee.Reducer.count().unweighted().combine(ee.Reducer.sum().unweighted(), sharedInputs=True).getInfo())
