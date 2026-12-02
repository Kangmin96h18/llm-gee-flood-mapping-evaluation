import ee, json
ee.Initialize(project='YOUR_EE_PROJECT')
img = ee.Image.constant(-15.0).rename('VV')
valid = ee.Image.constant(1.0).rename('valid')
two = ee.Image.cat([img, valid])
geom = ee.Geometry.Rectangle([0, 0, 100, 100], proj=ee.Projection('EPSG:5070'), geodesic=False)
kw = dict(geometry=geom, crs='EPSG:5070', crsTransform=[10,0,0,0,-10,100], maxPixels=100000000, tileScale=4, bestEffort=False)
r = ee.Reducer.fixedHistogram(-40, 10, 8, False).unweighted()
try:
    print('two-band:', json.dumps(two.reduceRegion(reducer=r, **kw).getInfo()))
except Exception as ex:
    print('two-band fail', repr(ex))
try:
    rc = r.combine(ee.Reducer.count(), 'c_', False)
    print('combined result:', json.dumps(img.reduceRegion(reducer=rc, **kw).getInfo()))
except Exception as ex:
    print('combined fail', repr(ex))
