import ee
ee.Initialize(project='YOUR_EE_PROJECT')
red = (ee.Reducer.count().setOutputs(['count'])
       .combine(ee.Reducer.sum().setOutputs(['sum_d']), '', True)
       .combine(ee.Reducer.sum().setOutputs(['sum_d2']), '', True)).unweighted()
d = ee.Image.constant(-2.0).rename('d')
d2 = d.multiply(d).rename('d2')
img = ee.Image.cat([d, d2])
geom = ee.Geometry.Rectangle([0, 0, 10, 10], proj=ee.Projection('EPSG:4326'), geodesic=False)
out = img.reduceRegion(reducer=red, geometry=geom, crs='EPSG:4326',
                       crsTransform=[1, 0, 0, 0, -1, 0], maxPixels=100000,
                       tileScale=4, bestEffort=False)
print(out.getInfo())
