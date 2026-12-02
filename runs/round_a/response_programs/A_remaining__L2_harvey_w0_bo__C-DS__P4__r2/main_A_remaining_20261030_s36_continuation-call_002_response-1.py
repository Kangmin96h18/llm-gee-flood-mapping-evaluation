import ee
try:
    ee.Initialize()
except Exception as e:
    print("init issue", e)
img = ee.Image.constant([0.5,1.5,2.5])
r = img.reduceRegion(reducer=ee.Reducer.fixedHistogram(0,4,4).unweighted().combine(ee.Reducer.count().unweighted(), sharedInputs=True), geometry=ee.Geometry.Rectangle([0,0,4,4]), scale=1, maxPixels=100000000, tileScale=4, bestEffort=False)
print(r.getInfo())
r2 = img.reduceRegion(reducer=ee.Reducer.fixedHistogram(0,4,4).unweighted(), geometry=ee.Geometry.Rectangle([0,0,4,4]), scale=1, maxPixels=100000000, tileScale=4, bestEffort=False)
print(r2.getInfo())
