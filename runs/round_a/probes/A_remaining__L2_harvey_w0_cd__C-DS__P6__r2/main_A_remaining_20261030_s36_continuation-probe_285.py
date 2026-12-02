import ee
geom = ee.Geometry.Rectangle([0, -100, 100, 0], proj=ee.Projection('EPSG:5070'), geodesic=False)
img = ee.Image.constant([1.0, 2.0, 5.0]).rename(['d', 'd2', 'one'])
r = ee.Reducer.sum().unweighted().combine(ee.Reducer.count().unweighted(), sharedInputs=False)
out = img.reduceRegion(reducer=r, geometry=geom, crs='EPSG:5070', crsTransform=[10, 0, 0, 0, -10, 0], maxPixels=10000000, tileScale=4, bestEffort=False)
print(out.getInfo())
img2 = img.updateMask(ee.Image.constant(1).gt(0))
print(img2.reduceRegion(reducer=r, geometry=geom, crs='EPSG:5070', crsTransform=[10, 0, 0, 0, -10, 0], maxPixels=10000000, tileScale=4, bestEffort=False).getInfo())
