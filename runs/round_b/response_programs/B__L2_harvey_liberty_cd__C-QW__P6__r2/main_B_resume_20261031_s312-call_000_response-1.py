import ee, json, math
ee.Initialize(project='YOUR_EE_PROJECT')
crs = 'EPSG:5070'
tr = [10, 0, 95930, 0, -10, 829380]
county_raw = ee.Image('projects/YOUR_EE_PROJECT/assets/s24_20261027_harvey_liberty_county_10m').select('b1')
county = county_raw.updateMask(county_raw.eq(1))
pre = ee.Image('COPERNICUS/S1_GRD/S1B_IW_GRDH_1SDV_20170818T122205_20170818T122235_006994_00C525_B566').select('VV').toDouble().updateMask(county)
post = ee.Image('COPERNICUS/S1_GRD/S1B_IW_GRDH_1SDV_20170830T122203_20170830T122232_007169_00CA2C_E7BF').select('VV').toDouble().updateMask(county)
d = post.subtract(pre).rename('d')
d2 = d.multiply(d).rename('d2')
img = d.addBands(d2)
red = ee.Reducer.count().unweighted().combine(ee.Reducer.sum().unweighted())
rect = ee.Geometry.Rectangle([95930, 829380 - 40960, 95930 + 40960, 829380], proj=ee.Projection(crs), geodesic=False)
res = img.reduceRegion(reducer=red, geometry=rect, crs=crs, crsTransform=tr,
                       maxPixels=100000000, tileScale=4, bestEffort=False).getInfo()
print(json.dumps(res))
n = res.get('count_d')
s1 = res.get('sum_d')
s2 = res.get('sum_d2')
if n:
    m = s1 / n
    var = s2 / n - m * m
    sd = math.sqrt(max(var, 0.0))
    print('n=', n, 'mean=', m, 'std=', sd, 'thr=', m - 1.5 * sd)
