import ee, json
county_raw = ee.Image('projects/YOUR_EE_PROJECT/assets/s24_20261027_harvey_liberty_county_10m').select('b1')
county = county_raw.updateMask(county_raw.eq(1))
vv = ee.Image('COPERNICUS/S1_GRD/S1B_IW_GRDH_1SDV_20170818T122205_20170818T122235_006994_00C525_B566').select('VV').updateMask(county)
two = ee.Image.cat([vv, vv.mask().rename('valid')])
i, j = 4, 4
left = 95930 + j*5120; top = 829380 - i*5120
rect = ee.Geometry.Rectangle([left, top-5120, left+5120, top], proj=ee.Projection('EPSG:5070'), geodesic=False)
kw = dict(geometry=rect, crs='EPSG:5070', crsTransform=[10,0,95930,0,-10,829380], maxPixels=100000000, tileScale=4, bestEffort=False)
r = ee.Reducer.fixedHistogram(-40, 10, 256, False).unweighted()
res = two.reduceRegion(reducer=r, **kw).getInfo()
vvh = res.get('VV'); vh = res.get('valid')
bw = 50.0/256
valid_pixels = sum(c for (l, c) in (vh or []) if l <= 1.0 < l + bw)
vv_total = sum(c for (l, c) in (vvh or []))
print('VV pairs', (len(vvh) if vvh else vvh), 'vv_hist_total', vv_total)
print('valid_pixels from bin', valid_pixels)
cnt = vv.reduceRegion(reducer=ee.Reducer.count(), **kw).getInfo()
print('count reducer', cnt)
# also raw county count in tile to compare
c2 = county.reduceRegion(reducer=ee.Reducer.count(), **kw).getInfo()
print('county count', c2)
