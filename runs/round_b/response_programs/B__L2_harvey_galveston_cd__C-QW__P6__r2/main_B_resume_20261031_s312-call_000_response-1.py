import ee, json
ee.Initialize(project='YOUR_EE_PROJECT')
tr = [10,0,70330,0,-10,721860]
w = h = 4096
left, top = tr[2], tr[5]
right, bottom = left + w*tr[0], top + h*tr[4]
region = ee.Geometry.Rectangle([left, bottom, right, top], proj=ee.Projection('EPSG:5070'), geodesic=False)
pre = ee.Image('COPERNICUS/S1_GRD/S1B_IW_GRDH_1SDV_20170818T122205_20170818T122235_006994_00C525_B566').select('VV').toDouble()
post = ee.Image('COPERNICUS/S1_GRD/S1B_IW_GRDH_1SDV_20170830T122203_20170830T122232_007169_00CA2C_E7BF').select('VV').toDouble()
raw = ee.Image('projects/YOUR_EE_PROJECT/assets/s24_20261027_harvey_galveston_county_10m').select('b1')
county = raw.updateMask(raw.eq(1))
d = post.subtract(pre).updateMask(county)
img = ee.Image.cat([d.rename('sum_d'), d.multiply(d).rename('sum_d2'), d.multiply(0).add(1).rename('n')])
res = img.reduceRegion(reducer=ee.Reducer.sum().unweighted(), geometry=region, crs='EPSG:5070',
                       crsTransform=tr, maxPixels=100000000, tileScale=4, bestEffort=False).getInfo()
print(json.dumps(res))
n = int(res.get('n') or 0)
if n:
    m = res['sum_d']/n
    var = res['sum_d2']/n - m*m
    import math
    std = math.sqrt(max(var,0))
    print('mean',m,'std',std,'thr',m-1.5*std)
