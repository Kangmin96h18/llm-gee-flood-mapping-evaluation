import ee
ee.Initialize(project='YOUR_EE_PROJECT')
img = ee.Image('COPERNICUS/S1_GRD/S1B_IW_GRDH_1SDV_20170818T122205_20170818T122235_006994_00C525_B566').select('VV')
tr = [10, 0, 49850, 0, -10, 788420]
geom = ee.Geometry.Rectangle([49850, 788420 - 5120, 49850 + 5120, 788420],
                             proj=ee.Projection('EPSG:5070'), geodesic=False)
h = ee.Reducer.fixedHistogram(-40, 10, 256, False).unweighted()
c = ee.Reducer.count().unweighted()
comb = c.combine(h, sharedInputs=True).setOutputs(['valid', 'hist'])
kw = dict(geometry=geom, crs='EPSG:5070', crsTransform=tr, maxPixels=100000000,
          tileScale=4, bestEffort=False)
res = img.reduceRegion(reducer=comb, **kw).getInfo()
print('COMB keys', list(res.keys()))
print('valid', res.get('valid'), type(res.get('valid')))
hh = res.get('hist')
print('hist type', type(hh), 'len', (len(hh) if hh else None))
print('hist head', hh[:3] if hh else None)
print('hist tail', hh[-3:] if hh else None)
res2 = img.reduceRegion(reducer=h, **kw).getInfo()
print('PLAIN keys', list(res2.keys()))
h2 = res2.get('VV')
print('plain hist len', (len(h2) if h2 else None), 'head', h2[:3] if h2 else None)
res3 = img.reduceRegion(reducer=c, **kw).getInfo()
print('COUNT keys', list(res3.keys()), res3)