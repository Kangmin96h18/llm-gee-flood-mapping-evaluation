import ee, json
img = ee.Image('COPERNICUS/S1_GRD/S1B_IW_GRDH_1SDV_20170818T122205_20170818T122235_006994_00C525_B566').select('VV')
proj = ee.Projection('EPSG:5070')
tr = [10,0,49850,0,-10,788420]
rect = ee.Geometry.Rectangle([49850, 783300, 54970, 788420], proj=proj, geodesic=False)
a = dict(crs='EPSG:5070', crsTransform=tr, maxPixels=100000000, tileScale=4, bestEffort=False)
c = img.reduceRegion(reducer=ee.Reducer.count(), geometry=rect, **a)
far = ee.Geometry.Rectangle([0, 0, 1000, 1000], proj=proj, geodesic=False)
c2 = img.reduceRegion(reducer=ee.Reducer.count(), geometry=far, **a)
outputs = ee.Reducer.count().getOutputs()
r = {'c': c.getInfo(), 'c2': c2.getInfo(), 'outputs': outputs.getInfo()}
print(json.dumps(r))
