import ee, json
out = {}
try:
    ee.Initialize()
    out['init'] = 'default'
except Exception as e:
    try:
        ee.Initialize(project='YOUR_EE_PROJECT')
        out['init'] = 'project'
    except Exception as e2:
        out['init'] = 'fail ' + repr(e) + ' ' + repr(e2)
if out['init'] != 'fail' and 'fail' not in out['init']:
    r = ee.Reducer.fixedHistogram(-40, 10, 256, False).unweighted()
    geom = ee.Geometry.Rectangle([0, 0, 10, 10], proj=ee.Projection('EPSG:4326'), geodesic=False)
    args = {'geometry': geom, 'crs': 'EPSG:4326', 'crsTransform': [1, 0, 0, 0, -1, 10],
            'maxPixels': 100000, 'tileScale': 4, 'bestEffort': False}
    a = ee.Image.constant(-50).reduceRegion(reducer=r, **args)
    b = ee.Image.constant(20).reduceRegion(reducer=r, **args)
    c = ee.Image.constant(-10).reduceRegion(reducer=r, **args)
    d = ee.Image.constant(-10).reduceRegion(reducer=ee.Reducer.count(), **args)
    res = ee.Dictionary({'a': a, 'b': b, 'c': c, 'd': d}).getInfo()
    fa = res['a']['constant']
    fb = res['b']['constant']
    fc = res['c']['constant']
    out['len_a'] = len(fa)
    out['a_head'] = fa[:2]
    out['a_tail'] = fa[-2:]
    out['a_nz'] = sum(1 for p in fa if p[1] != 0)
    out['b_nz'] = sum(1 for p in fb if p[1] != 0)
    out['len_c'] = len(fc)
    out['c_nz'] = [(i, p) for i, p in enumerate(fc) if p[1] != 0]
    out['d'] = res['d']
print(json.dumps(out))
