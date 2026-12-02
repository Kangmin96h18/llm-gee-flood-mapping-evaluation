import json
try:
    import ee
    img = ee.Image.constant(-12.5).rename('VV')
    ones = ee.Image.constant(1.0).rename('valid')
    combo = ee.Image.cat([img, ones])
    geom = ee.Geometry.Rectangle([0, 0, 100, 100], proj=ee.Projection('EPSG:5070'), geodesic=False)
    r = ee.Reducer.fixedHistogram(-40, 10, 256, False).unweighted().combine(ee.Reducer.sum().unweighted(), '', False)
    res = combo.reduceRegion(reducer=r, geometry=geom, crs='EPSG:5070',
                             crsTransform=[10, 0, 0, 0, -10, 100],
                             maxPixels=100000000, tileScale=4, bestEffort=False).getInfo()
    ks = list(res.keys())
    out = {'keys': ks}
    for k in ks:
        v = res[k]
        if isinstance(v, list):
            nz = [p for p in v if p and p[1]]
            out[k] = {'len': len(v), 'nonzero': nz[:3]}
        else:
            out[k] = v
    print(json.dumps(out))
except Exception as e:
    print('ERR', repr(e))
