import ee, json
try:
    ee.Initialize()
    init = 'ok-default'
except Exception as e:
    try:
        ee.Initialize(project='YOUR_EE_PROJECT')
        init = 'ok-project'
    except Exception as e2:
        init = 'fail: %r | %r' % (e, e2)
out = {'init': init}
if init.startswith('ok'):
    r = ee.Reducer.fixedHistogram(-40, 10, 256, False).unweighted()
    geom = ee.Geometry.Rectangle([0, 0, 10, 10], proj=ee.Projection('EPSG:4326'), geodesic=False)
    args = {'geometry': geom, 'crs': 'EPSG:4326', 'crsTransform': [1, 0, 0, 0, -1, 10],
            'maxPixels': 100000, 'tileScale': 4, 'bestEffort': False}
    a = ee.Image.constant(-50).reduceRegion(reducer=r, **args)
    b = ee.Image.constant(20).reduceRegion(reducer=r, **args)
    c = ee.Image.constant(-10).reduceRegion(reducer=r, **args)
    d = ee.Image.constant(-10).reduceRegion(reducer=ee.Reducer.count(), **args)
    res = ee.Dictionary({'a': a, 'b': b, 'c': c, 'd': d}).getInfo()
    out['len_a'] = len(res['a']['constant']) if res['a'] is not None else None
    out['a_head'] = res['a']['constant'][:2] if res['a'] is not None else None
    out['a_tail'] = res['a']['constant'][-2:] if res['a'] is not None else None
    out['a_nonzero'] = sum(1 for p in res['a']['constant'] if p[1] != 0) if res['a'] is not None else None
    out['b_nonzero'] = sum(1 for p in res['b']['constant'] if p[1] != 0) if res['b'] is not None else None
    out['c_len'] = len(res['c']['constant'])
    out['c_nonzero'] = [(i, p) for i, p in enumerate(res['c']['constant']) if p[1] != 0]
    out['d'] = res['d']
print(json.dumps(out))
