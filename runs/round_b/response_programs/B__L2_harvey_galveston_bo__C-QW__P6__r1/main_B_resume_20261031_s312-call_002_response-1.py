
import ee, json
ee.Initialize()
img = ee.Image.constant(5).rename('VV')
geom = ee.Geometry.Rectangle([0,0,100,100], proj=ee.Projection('EPSG:4326'), geodesic=False)
r = img.reduceRegion(reducer=ee.Reducer.fixedHistogram(0,10,4,False).unweighted(),
                     geometry=geom, crs='EPSG:4326', crsTransform=[0.01,0,0,0,-0.01,10],
                     maxPixels=100000000, tileScale=4, bestEffort=False)
print(json.dumps(r.getInfo(), default=str))
feat = ee.Feature(geom, {'tile_id': 0})
print(json.dumps(feat.getInfo(), default=str)[:300])
