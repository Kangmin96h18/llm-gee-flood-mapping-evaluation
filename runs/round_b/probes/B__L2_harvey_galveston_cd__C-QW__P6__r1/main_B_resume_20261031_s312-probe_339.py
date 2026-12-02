import ee
T = -3.603618797978526
county_raw = ee.Image('projects/YOUR_EE_PROJECT/assets/s24_20261027_harvey_galveston_county_10m').select('b1')
county = county_raw.updateMask(county_raw.eq(1))
wc = (ee.ImageCollection('JRC/GSW1_4/YearlyHistory').filter(ee.Filter.eq('year', 2016))
      .first().select('waterClass'))
obs = ee.Image('JRC/GSW1_4/Metadata').select('valid_obs')
known = (wc.eq(1).Or(wc.eq(2)).Or(wc.eq(3)).unmask(0)
         .Or(wc.mask().Not().And(obs.gt(0)).unmask(0)))
permanent = wc.eq(3).unmask(0)
pre = ee.Image('COPERNICUS/S1_GRD/S1B_IW_GRDH_1SDV_20170818T122205_20170818T122235_006994_00C525_B566').select('VV').toDouble()
post = ee.Image('COPERNICUS/S1_GRD/S1B_IW_GRDH_1SDV_20170830T122203_20170830T122232_007169_00CA2C_E7BF').select('VV').toDouble()
d = post.subtract(pre)
domain = county.mask().And(d.mask()).And(known.gt(0))
is_flood = d.lt(T).unmask(0).And(permanent.eq(1).Not())
img = ee.Image.cat([county.mask().rename('county_px'), domain.rename('domain'),
                    domain.And(is_flood).rename('flood'), domain.And(permanent.gt(0)).rename('perm')])
geom = ee.Geometry.Rectangle([70330, 680900, 111290, 721860], proj=ee.Projection('EPSG:5070'), geodesic=False)
stats = img.reduceRegion(reducer=ee.Reducer.sum().unweighted(), geometry=geom, crs='EPSG:5070',
                         crsTransform=[10, 0, 70330, 0, -10, 721860],
                         maxPixels=100000000, tileScale=4, bestEffort=False).getInfo()
print(stats)
