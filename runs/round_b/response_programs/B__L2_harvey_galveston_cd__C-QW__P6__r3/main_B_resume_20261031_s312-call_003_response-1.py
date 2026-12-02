import ee
r = ee.Reducer.sum()
print("methods:", [m for m in dir(r) if not m.startswith('_')])
img = ee.Image.constant([1.0, 5.0, 25.0]).rename(['n', 'sd', 'sd2'])
geom = ee.Geometry.Rectangle([0, 0, 100, 100], proj=ee.Projection('EPSG:5070'), geodesic=False)
res = img.reduceRegion(reducer=ee.Reducer.sum(), geometry=geom, crs='EPSG:5070',
                       crsTransform=[10, 0, 0, 0, -10, 0], maxPixels=100000000,
                       tileScale=4, bestEffort=False)
print("res:", res.getInfo())
