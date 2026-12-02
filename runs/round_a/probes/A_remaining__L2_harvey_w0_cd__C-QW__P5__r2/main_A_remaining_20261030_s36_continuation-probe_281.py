import ee, json
aid = 'projects/YOUR_EE_PROJECT/assets/main_study_s12a_20261021/harris_county_parent_10m_sample'
county = ee.Image(aid).select('b1')
pre = ee.Image('COPERNICUS/S1_GRD/S1B_IW_GRDH_1SDV_20170818T122205_20170818T122235_006994_00C525_B566').select('VV').toDouble().updateMask(county)
post = ee.Image('COPERNICUS/S1_GRD/S1B_IW_GRDH_1SDV_20170830T122203_20170830T122232_007169_00CA2C_E7BF').select('VV').toDouble().updateMask(county)
d = post.subtract(pre)
geom = ee.Geometry.Rectangle([49850, 747460, 90810, 788420], proj=ee.Projection('EPSG:5070'), geodesic=False)
args = dict(geometry=geom, crs='EPSG:5070', crsTransform=[10,0,49850,0,-10,788420],
            maxPixels=100000000, tileScale=4, bestEffort=False)
red = ee.Reducer.sum()
v1 = d.multiply(d).rename('s').reduceRegion(reducer=red, **args).getInfo()['s']
v2 = d.multiply(d).rename('s').reduceRegion(reducer=red, **args).getInfo()['s']
v3 = d.pow(2).rename('s').reduceRegion(reducer=red, **args).getInfo()['s']
print(repr(v1), repr(v2), repr(v3), v1==v2)
