import ee
img = ee.Image('COPERNICUS/S1_GRD/S1B_IW_GRDH_1SDV_20170818T122205_20170818T122235_006994_00C525_B566').select('VV')
rect = ee.Geometry.Rectangle([49850, 747460, 49850+10240, 788420], proj=ee.Projection('EPSG:5070'), geodesic=False)
r = img.reduceRegion(reducer=ee.Reducer.fixedHistogram(-40,10,256,False).unweighted(), geometry=rect, crs='EPSG:5070', crsTransform=[10,0,49850,0,-10,788420], maxPixels=100000000, tileScale=4, bestEffort=False).getInfo()
print(type(r), list(r.keys()))
v = r.get('VV')
print(type(v), len(v))
print(v[:4])
print(v[-2:])
