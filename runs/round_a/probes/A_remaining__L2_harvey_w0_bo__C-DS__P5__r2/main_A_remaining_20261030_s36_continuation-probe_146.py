import ee
img = ee.Image('COPERNICUS/S1_GRD/S1B_IW_GRDH_1SDV_20170818T122205_20170818T122235_006994_00C525_B566').select('VV').toDouble()
geom = ee.Geometry.Rectangle([49850, 783300, 54970, 788420], proj=ee.Projection('EPSG:5070'), geodesic=False)
red = ee.Reducer.fixedHistogram(-40, 10, 256, False).unweighted().combine(ee.Reducer.count().unweighted(), sharedInputs=True)
res = img.reduceRegion(reducer=red, geometry=geom, crs='EPSG:5070', crsTransform=[10,0,49850,0,-10,788420], maxPixels=100000000, tileScale=4, bestEffort=False).getInfo()
print(str(res)[:600])
print('KEYS', str(list(res.keys())))
print('COUNTVAL', str(res.get('VV_count')), str(res.get('count')), str(res.get('VV')))
