import ee, json
try:
    ee.Initialize(project='YOUR_EE_PROJECT')
except TypeError:
    ee.Initialize()
img = ee.Image.constant(1).rename('d').addBands(ee.Image.constant(2).rename('d2'))
red = ee.Reducer.count().combine(ee.Reducer.sum(), sharedInputs=True).unweighted()
geom = ee.Geometry.Rectangle([0, 0, 1000, 1000], proj=ee.Projection('EPSG:5070'), geodesic=False)
kw = dict(geometry=geom, crs='EPSG:5070', crsTransform=[10,0,0,0,-10,1000],
          maxPixels=100000000, tileScale=4, bestEffort=False)
print('COMBINED', json.dumps(img.reduceRegion(reducer=red, **kw).getInfo()))
a = ee.Image.constant(0).selfMask().rename('x')
b = ee.Image.constant(1).rename('x')
print('OR_MASKED', json.dumps(a.Or(b).reduceRegion(reducer=ee.Reducer.count().unweighted(), **kw).getInfo()))
