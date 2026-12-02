import ee, math
county_raw = ee.Image('projects/YOUR_EE_PROJECT/assets/s24_20261027_harvey_galveston_county_10m').select('b1')
county = county_raw.updateMask(county_raw.eq(1))
pre = ee.Image('COPERNICUS/S1_GRD/S1B_IW_GRDH_1SDV_20170818T122205_20170818T122235_006994_00C525_B566').select('VV').toDouble()
post = ee.Image('COPERNICUS/S1_GRD/S1B_IW_GRDH_1SDV_20170830T122203_20170830T122232_007169_00CA2C_E7BF').select('VV').toDouble()
d = post.subtract(pre).updateMask(county)
img = ee.Image.cat([d.rename('d'), d.multiply(d).rename('d2')])
geom = ee.Geometry.Rectangle([70330, 680900, 111290, 721860], proj=ee.Projection('EPSG:5070'), geodesic=False)
red = (ee.Reducer.count().combine(ee.Reducer.sum(), 'd_', True).combine(ee.Reducer.sum(), 'd2_', True)).unweighted()
stats = img.reduceRegion(reducer=red, geometry=geom, crs='EPSG:5070',
                         crsTransform=[10, 0, 70330, 0, -10, 721860],
                         maxPixels=100000000, tileScale=4, bestEffort=False).getInfo()
n = int(stats['d_count']); sd = float(stats['d_d_sum']); sd2 = float(stats['d2_d2_sum'])
mean = sd / n; var = sd2 / n - mean * mean; std = math.sqrt(max(var, 0.0)); T = mean - 1.5 * std
print(stats)
print('n', n, 'mean', mean, 'std', std, 'T', T)
