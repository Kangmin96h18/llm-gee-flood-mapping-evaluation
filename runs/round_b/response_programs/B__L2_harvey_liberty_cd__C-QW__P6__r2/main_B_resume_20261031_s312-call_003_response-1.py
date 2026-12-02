import ee, json, math
crs = 'EPSG:5070'
tr = [10, 0, 95930, 0, -10, 829380]
county_raw = ee.Image('projects/YOUR_EE_PROJECT/assets/s24_20261027_harvey_liberty_county_10m').select('b1')
county = county_raw.updateMask(county_raw.eq(1))
pre = ee.Image('COPERNICUS/S1_GRD/S1B_IW_GRDH_1SDV_20170818T122205_20170818T122235_006994_00C525_B566').select('VV').toDouble().updateMask(county)
post = ee.Image('COPERNICUS/S1_GRD/S1B_IW_GRDH_1SDV_20170830T122203_20170830T122232_007169_00CA2C_E7BF').select('VV').toDouble().updateMask(county)
d = post.subtract(pre).rename('d')
d2 = d.multiply(d).rename('d2')
img = d.addBands(d2)
red = ee.Reducer.count().unweighted().combine(ee.Reducer.sum().unweighted(), sharedInputs=True)
rect = ee.Geometry.Rectangle([95930, 829380 - 40960, 95930 + 40960, 829380], proj=ee.Projection(crs), geodesic=False)
args = dict(geometry=rect, crs=crs, crsTransform=tr, maxPixels=100000000, tileScale=4, bestEffort=False)
res = img.reduceRegion(reducer=red, **args).getInfo()
n = int(res['d_count']); s1 = float(res['d_sum']); s2 = float(res['d2_sum'])
m = s1 / n; var = s2 / n - m * m; sd = math.sqrt(max(var, 0.0)); t = m - 1.5 * sd
print('thr', t)
jrc = ee.ImageCollection('JRC/GSW1_4/YearlyHistory').filter(ee.Filter.eq('year', 2016)).first().select('waterClass')
obs = ee.Image('JRC/GSW1_4/Metadata').select('valid_obs')
known = (jrc.eq(1).Or(jrc.eq(2)).Or(jrc.eq(3)).unmask(0).Or(jrc.mask().Not().And(obs.gt(0)).unmask(0)))
permanent = jrc.eq(3).unmask(0)
flood = d.lt(t).where(permanent, 0).updateMask(known)
valid = flood.mask().gt(0)
value = flood.unmask(0)
enc = (ee.Image(2).where(valid.And(value.eq(0)), 0).where(valid.And(value.eq(1)), 1)
       .where(valid.And(value.neq(0)).And(value.neq(1)), 254).where(county.unmask(0).eq(0), 255).toUint8())
bands = ee.Image.cat(enc.eq(0).rename('c0'), enc.eq(1).rename('c1'), enc.eq(2).rename('c2'),
                     enc.eq(254).rename('c254'), enc.eq(255).rename('c255'))
print(json.dumps(bands.reduceRegion(reducer=ee.Reducer.sum().unweighted(), **args).getInfo()))
