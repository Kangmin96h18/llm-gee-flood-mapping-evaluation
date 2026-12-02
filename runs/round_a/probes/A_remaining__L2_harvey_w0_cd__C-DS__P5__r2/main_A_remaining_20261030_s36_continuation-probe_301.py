import ee
county = ee.Image('projects/YOUR_EE_PROJECT/assets/main_study_s12a_20261021/harris_county_parent_10m_sample').select('b1')
cmask = county.unmask(0).neq(0).rename('m')
pre = ee.Image('COPERNICUS/S1_GRD/S1B_IW_GRDH_1SDV_20170818T122205_20170818T122235_006994_00C525_B566').select('VV').toDouble()
post = ee.Image('COPERNICUS/S1_GRD/S1B_IW_GRDH_1SDV_20170830T122203_20170830T122232_007169_00CA2C_E7BF').select('VV').toDouble()
both = pre.mask().rename('m').And(post.mask().rename('m'))
domain = both.And(cmask)
diff = post.subtract(pre).toDouble().updateMask(domain)
img = diff.rename('d').addBands(diff.multiply(diff).rename('d2'))
red = ee.Reducer.count().unweighted().combine(ee.Reducer.sum().unweighted(), sharedInputs=True)
tr = [10,0,49850,0,-10,788420]
geom = ee.Geometry.Rectangle([49850, 747460, 90810, 788420], proj=ee.Projection('EPSG:5070'), geodesic=False)
print(img.reduceRegion(reducer=red, geometry=geom, crs='EPSG:5070', crsTransform=tr, maxPixels=100000000, tileScale=4, bestEffort=False).getInfo())
