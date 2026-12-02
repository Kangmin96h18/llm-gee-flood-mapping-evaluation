import ee, json, math
cid = "projects/YOUR_EE_PROJECT/assets/main_study_s12a_20261021/harris_county_parent_10m_sample"
county = ee.Image(cid).select("b1")
info = county.getInfo()
b = info["bands"][0]
print("county band", b["id"], b["data_type"], b.get("dimensions"), b.get("crs"), b.get("crs_transform"))
rect = ee.Geometry.Rectangle([49850, 747460, 89810, 788420], proj=ee.Projection("EPSG:5070"), geodesic=False)
pre = ee.Image("COPERNICUS/S1_GRD/S1B_IW_GRDH_1SDV_20170818T122205_20170818T122235_006994_00C525_B566").select("VV")
post = ee.Image("COPERNICUS/S1_GRD/S1B_IW_GRDH_1SDV_20170830T122203_20170830T122232_007169_00CA2C_E7BF").select("VV")
print("pre band", pre.getInfo()["bands"][0]["data_type"], "post band", post.getInfo()["bands"][0]["data_type"])
D = post.subtract(pre)
mask = county.mask().min(pre.mask()).min(post.mask())
img = D.rename("d").addBands(D.multiply(D).rename("d2")).updateMask(mask)
res = img.reduceRegion(reducer=ee.Reducer.count().add(ee.Reducer.sum()), geometry=rect, crs="EPSG:5070", crsTransform=[10,0,49850,0,-10,788420], maxPixels=100000000, tileScale=4, bestEffort=False)
d = res.getInfo()
print(json.dumps(d))
n = d.get("count"); s = d.get("d_sum"); s2 = d.get("d2_sum")
if n and n > 0:
    m = s / n; var = s2 / n - m * m; sd = math.sqrt(max(var, 0.0))
    print("mean", repr(m), "std", repr(sd), "T", repr(m - 1.5 * sd))
