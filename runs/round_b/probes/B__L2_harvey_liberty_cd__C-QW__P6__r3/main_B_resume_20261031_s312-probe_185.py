import ee, json
crs = 'EPSG:5070'
tr = [10, 0, 95930, 0, -10, 829380]
W = H = 4096
rect = ee.Geometry.Rectangle([tr[2], tr[5] + tr[4]*H, tr[2] + tr[0]*W, tr[5]], proj=ee.Projection(crs), geodesic=False)
county_raw = ee.Image('projects/YOUR_EE_PROJECT/assets/s24_20261027_harvey_liberty_county_10m').select('b1')
county = county_raw.updateMask(county_raw.eq(1)).rename('county')
pre = ee.Image('COPERNICUS/S1_GRD/S1B_IW_GRDH_1SDV_20170818T122205_20170818T122235_006994_00C525_B566').select('VV').toDouble()
post = ee.Image('COPERNICUS/S1_GRD/S1B_IW_GRDH_1SDV_20170830T122203_20170830T122232_007169_00CA2C_E7BF').select('VV').toDouble()
d = post.subtract(pre).rename('d').updateMask(county)
img = d.addBands(d.pow(2).rename('d2'))
r = ee.Reducer.count().unweighted().combine(ee.Reducer.sum().unweighted(), sharedInputs=True)
stats = img.reduceRegion(reducer=r, geometry=rect, crs=crs, crsTransform=tr, maxPixels=100000000, tileScale=4, bestEffort=False).getInfo()
print(json.dumps(stats))
n = int(stats['d_count']); sd = float(stats['d_sum']); sd2 = float(stats['d2_sum'])
mean = sd/n; var = sd2/n - mean*mean
import math
std = math.sqrt(max(var, 0.0)); t = mean - 1.5*std
print(json.dumps({'n': n, 'mean': mean, 'std': std, 'threshold': t}))
