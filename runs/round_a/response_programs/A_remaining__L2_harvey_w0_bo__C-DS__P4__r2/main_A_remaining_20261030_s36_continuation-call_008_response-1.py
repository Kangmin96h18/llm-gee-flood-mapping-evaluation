import ee
a = ee.Image.constant(1.5).rename('pre').updateMask(ee.Image.constant(1))
b = ee.Image.constant(2.5).rename('post').updateMask(ee.Image.constant(0))
img = a.addBands(b)
geom = ee.Geometry.Rectangle([0,0,0.004,0.004])
red = ee.Reducer.fixedHistogram(-40,10,256,False).unweighted().combine(ee.Reducer.count().unweighted(), sharedInputs=True)
info = img.reduceRegion(reducer=red, geometry=geom, crs='EPSG:4326', crsTransform=[0.0001,0,0,0,-0.0001,0.004], maxPixels=100000000, tileScale=4, bestEffort=False).getInfo()
print(info['pre_count'], info['pre_histogram'][200][1], info['post_count'], info['post_histogram'])
