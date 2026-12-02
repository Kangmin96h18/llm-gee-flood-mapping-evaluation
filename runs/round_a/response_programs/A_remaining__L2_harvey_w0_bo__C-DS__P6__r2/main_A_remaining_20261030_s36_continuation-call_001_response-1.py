import ee
try:
    ee.Initialize(project='YOUR_EE_PROJECT')
except Exception as e:
    print('init msg:', e)
img = ee.Image('COPERNICUS/S1_GRD/S1B_IW_GRDH_1SDV_20170818T122205_20170818T122235_006994_00C525_B566').select('VV').toDouble()
geom = ee.Geometry.Rectangle([49850.0, 788420.0-5120.0, 49850.0+5120.0, 788420.0], proj=ee.Projection('EPSG:5070'), geodesic=False)
valid = img.multiply(0).add(1).rename('valid')
comp = img.rename('VV').addBands(valid)
red = ee.Reducer.fixedHistogram(-40,10,256,False).unweighted().combine(ee.Reducer.count().unweighted(), '', False)
res = comp.reduceRegion(reducer=red, geometry=geom, crs='EPSG:5070', crsTransform=[10,0,49850,0,-10,788420], maxPixels=100000000, tileScale=4, bestEffort=False).getInfo()
print('keys', list(res.keys()))
h = res.get('VV')
print('histlen', None if h is None else len(h))
print('hist head', None if not h else h[:3])
print('histsum', None if not h else sum(float(c) for _,c in h))
print('valid', res.get('valid'))
print('count direct', img.reduceRegion(ee.Reducer.count(), geometry=geom, crs='EPSG:5070', crsTransform=[10,0,49850,0,-10,788420], maxPixels=1e8, tileScale=4, bestEffort=False).getInfo())
