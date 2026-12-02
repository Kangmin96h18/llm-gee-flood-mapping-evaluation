import ee, json, math
county = ee.Image('projects/YOUR_EE_PROJECT/assets/main_study_s12a_20261021/harris_county_parent_10m_sample').select('b1')
pre = ee.Image('COPERNICUS/S1_GRD/S1B_IW_GRDH_1SDV_20170818T122205_20170818T122235_006994_00C525_B566').select('VV').toDouble()
post = ee.Image('COPERNICUS/S1_GRD/S1B_IW_GRDH_1SDV_20170830T122203_20170830T122232_007169_00CA2C_E7BF').select('VV').toDouble()
D = post.subtract(pre).updateMask(county)
img = D.addBands(D.multiply(D)).rename(['D','D2'])
tr = [10,0,49850,0,-10,788420]
geom = ee.Geometry.Rectangle([tr[2], tr[5]-4096*10, tr[2]+4096*10, tr[5]], proj=ee.Projection('EPSG:5070'), geodesic=False)
red = ee.Reducer.count().unweighted().combine(ee.Reducer.sum().unweighted(), sharedInputs=True)
r = img.reduceRegion(reducer=red, geometry=geom, crs='EPSG:5070', crsTransform=tr, maxPixels=100000000, tileScale=4, bestEffort=False)
try:
    s = r.getInfo()
    n = int(s['D_count']); sd = float(s['D_sum']); sd2 = float(s['D2_sum'])
    mean = sd/n; var = sd2/n - mean*mean; std = math.sqrt(max(var,0.0)); T = mean - 1.5*std
    print(json.dumps({'n':n,'sum_d':sd,'sum_d2':sd2,'mean':mean,'std':std,'threshold':T}))
except Exception as e:
    print('ERR', repr(e))