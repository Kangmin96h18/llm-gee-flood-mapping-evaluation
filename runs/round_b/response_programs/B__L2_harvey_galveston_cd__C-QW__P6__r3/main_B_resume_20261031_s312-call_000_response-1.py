import ee
try:
    ee.Initialize()
    print("initialized ok")
except Exception as e:
    print("init err:", repr(e))

# Test reducer that gives count, sum(D), sum(D^2) in one call
img = ee.Image.constant([5.0, 5.0, 25.0]).rename(['a', 'b', 'c'])
geom = ee.Geometry.Rectangle([0, 0, 1000, 1000], proj=ee.Projection('EPSG:5070'), geodesic=False)
red = ee.Reducer.count().add(ee.Reducer.sum().add(ee.Reducer.sum()))
res = img.reduceRegion(reducer=red, geometry=geom, crs='EPSG:5070',
                       crsTransform=[10, 0, 0, 0, -10, 0], maxPixels=100000000,
                       tileScale=4, bestEffort=False)
print("RESULT:", res.getInfo())
print("keys:", res.keys().getInfo())
