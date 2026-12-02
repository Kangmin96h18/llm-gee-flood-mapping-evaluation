
import ee, json
try:
    img = ee.Image.constant(-12.5).rename('VV')
    geom = ee.Geometry.Rectangle([0, 0, 100, 100], proj=ee.Projection('EPSG:5070'), geodesic=False)
    h = ee.Reducer.fixedHistogram(-40, 10, 256, False).unweighted()
    c = ee.Reducer.count()
    print('hist outputs:', h.getOutputs().getInfo())
    print('count outputs:', c.getOutputs().getInfo())
    kw = dict(crs='EPSG:5070', crsTransform=[10,0,0,0,-10,100], bestEffort=False, maxPixels=1000000, tileScale=4)
    r1 = img.reduceRegion(reducer=h, geometry=geom, **kw).getInfo()
    r2 = img.reduceRegion(reducer=c, geometry=geom, **kw).getInfo()
    s = json.dumps(r1)
    print('hist keys:', list(r1.keys()))
    print('hist head:', s[:220])
    print('hist tail:', s[-220:])
    print('count result:', r2)
    m = img.updateMask(ee.Image.constant(0))
    r3 = m.reduceRegion(reducer=h, geometry=geom, **kw).getInfo()
    r4 = m.reduceRegion(reducer=c, geometry=geom, **kw).getInfo()
    print('masked hist:', json.dumps(r3)[:120])
    print('masked count:', r4)
except Exception as ex:
    print('ERR', type(ex).__name__, str(ex)[:300])
