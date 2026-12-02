import ee, json
print('initialized check')
img = ee.Image([1.5, 2.5]).rename(['d','d2'])
r = ee.Reducer.sum().combine(ee.Reducer.count(), sharedInputs=True)
geom = ee.Geometry.Rectangle([0,0,100,100], proj=ee.Projection('EPSG:5070'), geodesic=False)
res = img.reduceRegion(reducer=r, geometry=geom, crs='EPSG:5070',
                       crsTransform=[10,0,0,0,-10,100], maxPixels=100000,
                       tileScale=4, bestEffort=False)
print(json.dumps(res.getInfo()))
r2 = ee.Reducer.count().combine(ee.Reducer.sum(), sharedInputs=True)
res2 = img.reduceRegion(reducer=r2, geometry=geom, crs='EPSG:5070',
                        crsTransform=[10,0,0,0,-10,100], maxPixels=100000,
                        tileScale=4, bestEffort=False)
print(json.dumps(res2.getInfo()))
