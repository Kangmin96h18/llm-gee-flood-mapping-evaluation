import ee
ee.Initialize(project='YOUR_EE_PROJECT')
img = ee.Image('COPERNICUS/S1_GRD/S1B_IW_GRDH_1SDV_20170818T122205_20170818T122235_006994_00C525_B566').select('VV').toDouble()
proj = ee.Projection('EPSG:5070')
tiny = ee.Geometry.Rectangle([49850, 788420-2000, 49850+2000, 788420], proj=proj, geodesic=False)
r = img.reduceRegion(reducer=ee.Reducer.fixedHistogram(-40,10,256,False).unweighted(),
                     geometry=tiny, crs='EPSG:5070',
                     crsTransform=[10,0,49850,0,-10,788420],
                     maxPixels=100000000, tileScale=4, bestEffort=False)
info = r.getInfo()
print(type(info), list(info.keys()) if isinstance(info, dict) else info)
v = info.get('VV') if isinstance(info, dict) else None
print('len', len(v) if v else v)
print('first', v[:4] if v else v)
print('last', v[-3:] if v else v)
print('sum', sum(c for _, c in v) if v else 0)
print('types', set(type(p[0]).__name__ for p in v) if v else None, set(type(p[1]).__name__ for p in v) if v else None)
