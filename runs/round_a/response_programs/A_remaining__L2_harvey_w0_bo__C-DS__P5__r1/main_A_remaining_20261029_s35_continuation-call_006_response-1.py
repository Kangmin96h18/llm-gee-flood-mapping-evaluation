import ee
img = ee.Image('COPERNICUS/S1_GRD/S1B_IW_GRDH_1SDV_20170818T122205_20170818T122235_006994_00C525_B566').select('VV')
tr = [10, 0, 49850, 0, -10, 788420]
geom = ee.Geometry.Rectangle([49850, 788420 - 5120, 49850 + 5120, 788420],
                             proj=ee.Projection('EPSG:5070'), geodesic=False)
h = ee.Reducer.fixedHistogram(-40, 10, 256, False).unweighted()
c = ee.Reducer.count().unweighted()
kw = dict(geometry=geom, crs='EPSG:5070', crsTransform=tr, maxPixels=100000000,
          tileScale=4, bestEffort=False)
comb = c.combine(h, sharedInputs=True)
res = img.reduceRegion(reducer=comb, **kw).getInfo()
print('COMB', res if not isinstance(res, dict) else list(res.keys()))
print('COMBKEYS', str(res)[:600])
res2 = img.reduceRegion(reducer=h, **kw).getInfo()
print('PLAIN keys', list(res2.keys()))
h2 = res2['VV']
print('len', len(h2))
print('head', h2[:2], 'tail', h2[-2:])
res3 = img.reduceRegion(reducer=c, **kw).getInfo()
print('COUNT', res3)