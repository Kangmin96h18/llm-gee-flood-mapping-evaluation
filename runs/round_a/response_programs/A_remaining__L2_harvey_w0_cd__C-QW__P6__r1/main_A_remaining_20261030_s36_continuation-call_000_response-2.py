import ee, json
try:
    ee.Initialize(project='YOUR_EE_PROJECT')
except TypeError:
    ee.Initialize()
county = ee.Image('projects/YOUR_EE_PROJECT/assets/main_study_s12a_20261021/harris_county_parent_10m_sample').select('b1')
wc = ee.ImageCollection('JRC/GSW1_4/YearlyHistory').filterMetadata('year', 'equals', 2016).first().select('waterClass')
obs = ee.Image('JRC/GSW1_4/Metadata').select('valid_obs')
geom = ee.Geometry.Rectangle([49850, 747460, 90810, 788420], proj=ee.Projection('EPSG:5070'), geodesic=False)
wcm = wc.mask().Not()
img = (county.rename('county')
       .addBands(wcm.updateMask(county).rename('wc_masked'))
       .addBands(wcm.And(obs.gt(0).unmask(0)).updateMask(county).rename('wc_masked_obspos'))
       .addBands(wc.eq(0).updateMask(county).rename('wc_zero')))
kw = dict(geometry=geom, crs='EPSG:5070', crsTransform=[10,0,49850,0,-10,788420],
          maxPixels=100000000, tileScale=4, bestEffort=False)
r = img.reduceRegion(reducer=ee.Reducer.sum().unweighted(), **kw).getInfo()
print(json.dumps(r))
