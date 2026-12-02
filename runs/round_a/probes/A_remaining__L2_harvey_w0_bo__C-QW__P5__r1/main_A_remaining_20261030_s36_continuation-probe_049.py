import ee, json
img = ee.Image('COPERNICUS/S1_GRD/S1B_IW_GRDH_1SDV_20170818T122205_20170818T122235_006994_00C525_B566').select('VV')
proj = ee.Projection('EPSG:5070')
tr = [10,0,49850,0,-10,788420]
rect = ee.Geometry.Rectangle([49850, 783300, 54970, 788420], proj=proj, geodesic=False)
red = ee.Reducer.fixedHistogram(-40, 10, 256, False).unweighted()
a = dict(crs='EPSG:5070', crsTransform=tr, maxPixels=100000000, tileScale=4, bestEffort=False)
h = img.reduceRegion(reducer=red, geometry=rect, **a)
c = img.reduceRegion(reducer=ee.Reducer.count(), geometry=rect, **a)
far = ee.Geometry.Rectangle([0, 0, 1000, 1000], proj=proj, geodesic=False)
h2 = img.reduceRegion(reducer=red, geometry=far, **a)
c2 = img.reduceRegion(reducer=ee.Reducer.count(), geometry=far, **a)
d1 = ee.Dictionary({'h': h.get('VV', -1), 'c': c.get('count', -1)})
d2 = ee.Dictionary({'h': h2.get('VV', -1), 'c': c2.get('count', -1)})
out = ee.List([d1, d2]).getInfo()
r = {'h1_is_list': isinstance(out[0]['h'], list),
     'h1_len': (len(out[0]['h']) if isinstance(out[0]['h'], list) else out[0]['h']),
     'h1_first': (out[0]['h'][:2] if isinstance(out[0]['h'], list) else None),
     'h1_last': (out[0]['h'][-2:] if isinstance(out[0]['h'], list) else None),
     'c1': out[0]['c'], 'h2': out[1]['h'], 'c2': out[1]['c']}
print(json.dumps(r))
