import ee

crs = 'EPSG:5070'
tr = [10, 0, 49850, 0, -10, 788420]
width = 4096
height = 4096
left, top = tr[2], tr[5]
geom = ee.Geometry.Rectangle([left, top - height * 10, left + width * 10, top],
                             proj=ee.Projection(crs), geodesic=False)

county = ee.Image('projects/YOUR_EE_PROJECT/assets/main_study_s12a_20261021/harris_county_parent_10m_sample').select('b1')
pre = ee.Image('COPERNICUS/S1_GRD/S1B_IW_GRDH_1SDV_20170818T122205_20170818T122235_006994_00C525_B566').select('VV').toDouble()
post = ee.Image('COPERNICUS/S1_GRD/S1B_IW_GRDH_1SDV_20170830T122203_20170830T122232_007169_00CA2C_E7BF').select('VV').toDouble()

diff = post.subtract(pre).updateMask(county)
diff2 = diff.multiply(diff).toDouble()

img1 = ee.Image.cat(diff.rename('d'), diff2.rename('d2'))
red1 = ee.Reducer.count().unweighted().combine(ee.Reducer.sum().unweighted(), sharedInputs=True)
res1 = img1.reduceRegion(
    reducer=red1,
    geometry=geom,
    crs=crs,
    crsTransform=tr,
    maxPixels=100000000,
    tileScale=4,
    bestEffort=False
).getInfo()

img2 = ee.Image.cat(diff.multiply(0).add(1).rename('n'), diff.rename('sum_d'), diff2.rename('sum_d2'))
res2 = img2.reduceRegion(
    reducer=ee.Reducer.sum().unweighted(),
    geometry=geom,
    crs=crs,
    crsTransform=tr,
    maxPixels=100000000,
    tileScale=4,
    bestEffort=False
).getInfo()

print("res1:", res1)
print("res2:", res2)
