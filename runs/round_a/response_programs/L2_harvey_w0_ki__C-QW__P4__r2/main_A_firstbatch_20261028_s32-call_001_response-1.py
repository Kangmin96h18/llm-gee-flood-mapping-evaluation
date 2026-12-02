import ee
ee.Initialize(project='YOUR_EE_PROJECT')
red = ee.Reducer.fixedHistogram(-40, 10, 256, False).unweighted()
img = ee.Image('COPERNICUS/S1_GRD/S1B_IW_GRDH_1SDV_20170818T122205_20170818T122235_006994_00C525_B566').select('VV')
rect = ee.Geometry.Rectangle([49850.0, 786370.0, 51900.0, 788420.0], proj=ee.Projection('EPSG:5070'), geodesic=False)
res = img.reduceRegion(reducer=red, geometry=rect, crs='EPSG:5070', crsTransform=[10,0,49850,0,-10,788420], maxPixels=100000000, tileScale=4, bestEffort=False).getInfo()
print('keys', list(res.keys()))
v = list(res.values())[0]
print('type', type(v), 'len', len(v) if v is not None else None)
print('row0', v[0], 'row51', v[51], 'row52', v[52], 'rowlast', v[-1])
print('total', sum(r[1] for r in v))
far = ee.Geometry.Rectangle([949850.0, 786370.0, 951900.0, 788420.0], proj=ee.Projection('EPSG:5070'), geodesic=False)
res2 = img.reduceRegion(reducer=red, geometry=far, crs='EPSG:5070', crsTransform=[10,0,49850,0,-10,788420], maxPixels=100000000, tileScale=4, bestEffort=False).getInfo()
print('empty result repr:', repr(res2))