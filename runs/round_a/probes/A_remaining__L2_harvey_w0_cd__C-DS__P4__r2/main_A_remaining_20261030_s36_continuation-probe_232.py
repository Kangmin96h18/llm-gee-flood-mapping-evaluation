import ee
img = ee.Image.constant([1.0, 2.0]).rename(['d','d2'])
red = ee.Reducer.count().combine(ee.Reducer.sum(), sharedInputs=True)
r = img.reduceRegion(reducer=red, geometry=ee.Geometry.Rectangle([0,0,1,1]), scale=1, maxPixels=1000000)
print(r.getInfo())
img2 = ee.Image(5.0).updateMask(ee.Image.constant(0))
print(img2.reduceRegion(reducer=red, geometry=ee.Geometry.Rectangle([0,0,1,1]), scale=1, maxPixels=1000000).getInfo())
