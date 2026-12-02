import ee
img = ee.Image.constant([0.5,1.5,2.5])
geom = ee.Geometry.Rectangle([0,0,0.004,0.004])
r = img.reduceRegion(reducer=ee.Reducer.fixedHistogram(0,4,4).unweighted().combine(ee.Reducer.count().unweighted(), sharedInputs=True), geometry=geom, scale=100, maxPixels=100000000, tileScale=4, bestEffort=False)
print(r.getInfo())
r2 = img.reduceRegion(reducer=ee.Reducer.fixedHistogram(0,4,4).unweighted(), geometry=geom, scale=100, maxPixels=100000000, tileScale=4, bestEffort=False)
print(r2.getInfo())
