import ee, json
d = ee.Image.constant(3.0).rename('d')
d2 = ee.Image.constant(9.0).rename('d2')
img = d.addBands(d2)
geom = ee.Geometry.Rectangle([0, 0, 4, 4], proj=ee.Projection('EPSG:4326'), geodesic=False)
kw = dict(geometry=geom, crs='EPSG:4326', crsTransform=[1,0,0,0,-1,4], maxPixels=100000, bestEffort=False)
res = {}
try:
    r = ee.Reducer.count().combine(ee.Reducer.sum(), sharedInputs=True).unweighted()
    res['count_sum_shared'] = img.reduceRegion(reducer=r, **kw).getInfo()
except Exception as e:
    res['count_sum_shared'] = 'ERR: ' + str(e)[:300]
try:
    r2 = ee.Reducer.count().unweighted().combine(ee.Reducer.sum().unweighted(), sharedInputs=True)
    res['unweighted_each'] = img.reduceRegion(reducer=r2, **kw).getInfo()
except Exception as e:
    res['unweighted_each'] = 'ERR: ' + str(e)[:300]
# masked-pixel behaviour: half the region masked
masked = d.updateMask(ee.Image.pixelLonLat().select('longitude').lt(2)).addBands(
    d2.updateMask(ee.Image.pixelLonLat().select('longitude').lt(2)))
try:
    res['masked_count_sum'] = masked.reduceRegion(reducer=r, **kw).getInfo()
except Exception as e:
    res['masked_count_sum'] = 'ERR: ' + str(e)[:300]
print(json.dumps(res))
