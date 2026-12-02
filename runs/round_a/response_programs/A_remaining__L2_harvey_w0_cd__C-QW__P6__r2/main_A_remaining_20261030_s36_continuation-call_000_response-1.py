import ee, json
try:
    ee.Initialize(project='YOUR_EE_PROJECT')
    print('initialized')
except Exception as e:
    print('INIT_ERR', repr(e))
img = ee.Image.constant(2.5).rename('D').addBands(ee.Image.constant(6.25).rename('D2')).toDouble()
red = ee.Reducer.count().unweighted().combine(ee.Reducer.sum().unweighted(), sharedInputs=True)
geom = ee.Geometry.Rectangle([0, 0, 100, 100], proj=ee.Projection('EPSG:4326'), geodesic=False)
r = img.reduceRegion(reducer=red, geometry=geom, crs='EPSG:4326', crsTransform=[1,0,0,0,-1,0], maxPixels=1000000, bestEffort=False)
print(json.dumps(r.getInfo()))