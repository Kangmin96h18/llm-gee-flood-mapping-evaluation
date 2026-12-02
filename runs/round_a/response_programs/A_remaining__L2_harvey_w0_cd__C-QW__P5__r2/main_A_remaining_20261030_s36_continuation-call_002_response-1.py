import ee, json, time
t0=time.time()
aid = 'projects/YOUR_EE_PROJECT/assets/main_study_s12a_20261021/harris_county_parent_10m_sample'
county = ee.Image(aid).select('b1')
pre = ee.Image('COPERNICUS/S1_GRD/S1B_IW_GRDH_1SDV_20170818T122205_20170818T122235_006994_00C525_B566').select('VV').toDouble().updateMask(county)
post = ee.Image('COPERNICUS/S1_GRD/S1B_IW_GRDH_1SDV_20170830T122203_20170830T122232_007169_00CA2C_E7BF').select('VV').toDouble().updateMask(county)
d = post.subtract(pre).rename('d')
img = d.addBands(d.multiply(d).rename('d2'))
geom = ee.Geometry.Rectangle([49850, 747460, 90810, 788420], proj=ee.Projection('EPSG:5070'), geodesic=False)
r = ee.Reducer.sum().combine(ee.Reducer.count(), sharedInputs=True)
res = img.reduceRegion(reducer=r, geometry=geom, crs='EPSG:5070',
                       crsTransform=[10,0,49850,0,-10,788420], maxPixels=100000000,
                       tileScale=4, bestEffort=False).getInfo()
print(json.dumps(res))
n = res['d_count']; sd = res['d_sum']; sd2 = res['d2_sum']
m = sd/n; v = sd2/n - m*m; s = max(v,0)**0.5
print('mean',m,'std',s,'thr',m-1.5*s, 'elapsed', time.time()-t0)
