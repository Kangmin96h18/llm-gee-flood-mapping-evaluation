import ee, json
out = {}
r = ee.Reducer.fixedHistogram(-40, 10, 256, False).unweighted()
geom = ee.Geometry.Rectangle([0, 0, 10, 10], proj=ee.Projection('EPSG:4326'), geodesic=False)
args = {'geometry': geom, 'crs': 'EPSG:4326', 'crsTransform': [1, 0, 0, 0, -1, 10],
        'maxPixels': 100000, 'tileScale': 4, 'bestEffort': False}
a = ee.Image.constant(-50).reduceRegion(reducer=r, **args)
b = ee.Image.constant(20).reduceRegion(reducer=r, **args)
c = ee.Image.constant(-10).reduceRegion(reducer=r, **args)
d = ee.Image.constant(-10).reduceRegion(reducer=ee.Reducer.count(), **args)
res = ee.Dictionary({'a': a, 'b': b, 'c': c, 'd': d}).getInfo()
out['a'] = res['a']
out['b'] = res['b']
fc = res['c']['constant']
out['len_c'] = len(fc)
out['c_head'] = fc[:3]
out['c_tail'] = fc[-3:]
out['c_nz'] = [(i, p) for i, p in enumerate(fc) if p[1] != 0]
out['d'] = res['d']
print(json.dumps(out))
