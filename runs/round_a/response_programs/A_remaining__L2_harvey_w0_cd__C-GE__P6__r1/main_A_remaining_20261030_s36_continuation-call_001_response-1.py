import ee, json

ee.Initialize(project="YOUR_EE_PROJECT")
pre_id = "COPERNICUS/S1_GRD/S1B_IW_GRDH_1SDV_20170818T122205_20170818T122235_006994_00C525_B566"
post_id = "COPERNICUS/S1_GRD/S1B_IW_GRDH_1SDV_20170830T122203_20170830T122232_007169_00CA2C_E7BF"
county_id = "projects/YOUR_EE_PROJECT/assets/main_study_s12a_20261021/harris_county_parent_10m_sample"

county = ee.Image(county_id).select("b1")
pre = ee.Image(pre_id).select("VV").toDouble().updateMask(county)
post = ee.Image(post_id).select("VV").toDouble().updateMask(county)
d = post.subtract(pre).toDouble()
d2 = d.multiply(d).toDouble()

tr = [10, 0, 49850, 0, -10, 788420]
left, top = tr[2], tr[5]
w, h = 4096, 4096
geom = ee.Geometry.Rectangle([left, top - h * 10, left + w * 10, top], proj=ee.Projection("EPSG:5070"), geodesic=False)

r1 = ee.Image.cat(d.rename("d"), d2.rename("d2")).reduceRegion(
    reducer=ee.Reducer.count().combine(ee.Reducer.sum().unweighted(), sharedInputs=True),
    geometry=geom,
    crs="EPSG:5070",
    crsTransform=tr,
    maxPixels=100000000,
    tileScale=4,
    bestEffort=False
).getInfo()

r2 = ee.Image.cat(d.multiply(0).add(1).rename("n"), d.rename("sum_d"), d2.rename("sum_d2")).reduceRegion(
    reducer=ee.Reducer.sum().unweighted(),
    geometry=geom,
    crs="EPSG:5070",
    crsTransform=tr,
    maxPixels=100000000,
    tileScale=4,
    bestEffort=False
).getInfo()

print("r1:", json.dumps(r1))
print("r2:", json.dumps(r2))
