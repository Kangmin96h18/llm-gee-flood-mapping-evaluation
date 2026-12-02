
import ee, json
try:
    ee.Initialize()
except Exception as e:
    print("init error:", e)
img = ee.Image.constant(5).rename('VV')
feat = ee.FeatureCollection([
    ee.Feature(ee.Geometry.Rectangle([0,0,100,100], proj=ee.Projection('EPSG:4326'), geodesic=False), {'tile_id':0}),
    ee.Feature(ee.Geometry.Rectangle([200,200,300,300], proj=ee.Projection('EPSG:4326'), geodesic=False), {'tile_id':1}),
])
tr = [0.01,0,0,0,-0.01,10]
r = img.updateMask(ee.Image.constant(1).clip(ee.Geometry.Rectangle([0,0,150,150], proj=ee.Projection('EPSG:4326'), geodesic=False))).reduceRegions(
    collection=feat, reducer=ee.Reducer.fixedHistogram(0,10,4,False).unweighted(),
    crs='EPSG:4326', crsTransform=tr, tileScale=1)
info = r.getInfo()
print(json.dumps(info, default=str)[:1200])
ind = img.multiply(0).add(1).rename('valid')
r2 = ind.reduceRegions(collection=feat, reducer=ee.Reducer.sum().unweighted(),
    crs='EPSG:4326', crsTransform=tr, tileScale=1)
print(json.dumps(r2.getInfo(), default=str)[:800])
