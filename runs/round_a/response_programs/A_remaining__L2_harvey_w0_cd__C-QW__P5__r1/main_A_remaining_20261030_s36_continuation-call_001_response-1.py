import ee, json
img = ee.Image.constant(2.0).rename('d').addBands(ee.Image.constant(4.0).rename('d2'))
red = ee.Reducer.count().combine(ee.Reducer.sum(), sharedInputs=True)
geom = ee.Geometry.Rectangle([0,0,30,30], proj=ee.Projection('EPSG:5070'), geodesic=False)
res = img.reduceRegion(reducer=red, geometry=geom, crs='EPSG:5070', crsTransform=[10,0,0,0,-10,30], maxPixels=100000000, tileScale=4, bestEffort=False)
out = res.getInfo()
print(json.dumps(out))
# also test mask propagation helper logic on synthetic
wc = ee.Image.constant(0).unmask(0).where(ee.Image.constant(1).eq(2), 3)  # dummy
print('ok')
