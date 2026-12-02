import ee, json
d = ee.Image.constant(3.0).rename('d')
d2 = ee.Image.constant(9.0).rename('d2')
img = d.addBands(d2)
geom = ee.Geometry.Rectangle([0, 0, 4, 4], proj=ee.Projection('EPSG:4326'), geodesic=False)
kw = dict(geometry=geom, crs='EPSG:4326', crsTransform=[1,0,0,0,-1,4], maxPixels=100000, bestEffort=False)
res = {}
try:
    r1 = ee.Reducer.count().combine(ee.Reducer.sum(), True).unweighted()
    res['combined_then_unweighted'] = img.reduceRegion(reducer=r1, **kw).getInfo()
except Exception as e:
    res['combined_then_unweighted'] = 'ERR: ' + str(e)[:300]
try:
    r2 = ee.Reducer.count().unweighted().combine(ee.Reducer.sum().unweighted(), True)
    res['each_unweighted'] = img.reduceRegion(reducer=r2, **kw).getInfo()
except Exception as e:
    res['each_unweighted'] = 'ERR: ' + str(e)[:300]
try:
    ones = d.multiply(0).add(1).rename('n')
    img3 = ones.addBands(d).addBands(d2)
    res['three_band_sum'] = img3.reduceRegion(reducer=ee.Reducer.sum().unweighted(), **kw).getInfo()
except Exception as e:
    res['three_band_sum'] = 'ERR: ' + str(e)[:300]
print(json.dumps(res))
