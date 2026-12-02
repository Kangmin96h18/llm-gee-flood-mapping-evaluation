import ee
img = ee.Image.constant([0.5,1.5,2.5]).rename('VV')
geom = ee.Geometry.Rectangle([0,0,0.004,0.004])
red = ee.Reducer.fixedHistogram(-40,10,256,False).unweighted().combine(ee.Reducer.count().unweighted(), sharedInputs=True)
print(img.reduceRegion(reducer=red, geometry=geom, crs='EPSG:4326', crsTransform=[0.0001,0,0,0,-0.0001,0.004], maxPixels=100000000, tileScale=4, bestEffort=False).getInfo())
m = img.updateMask(ee.Image.constant(0))
print(m.reduceRegion(reducer=red, geometry=geom, crs='EPSG:4326', crsTransform=[0.0001,0,0,0,-0.0001,0.004], maxPixels=100000000, tileScale=4, bestEffort=False).getInfo())
