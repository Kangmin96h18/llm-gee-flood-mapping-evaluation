import ee
try:
    ee.Initialize(project="YOUR_EE_PROJECT")
except Exception as e:
    print("init-error", type(e).__name__, str(e)[:200])
img = ee.Image.constant([1.0, 2.0]).rename(['d','d2'])
red = ee.Reducer.count().combine(ee.Reducer.sum(), sharedInputs=True)
r = img.reduceRegion(reducer=red, geometry=ee.Geometry.Rectangle([0,0,1,1]), scale=1, maxPixels=1000000)
print(r.getInfo())
# test updateMask with 0/1 image and empty sum behavior
img2 = ee.Image(5.0).updateMask(ee.Image.constant(0))
print(img2.reduceRegion(reducer=red, geometry=ee.Geometry.Rectangle([0,0,1,1]), scale=1, maxPixels=1000000).getInfo())
