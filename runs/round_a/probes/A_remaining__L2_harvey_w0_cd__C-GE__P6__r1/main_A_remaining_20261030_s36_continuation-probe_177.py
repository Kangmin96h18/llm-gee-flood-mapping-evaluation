import ee, json, math

pre_id = "COPERNICUS/S1_GRD/S1B_IW_GRDH_1SDV_20170818T122205_20170818T122235_006994_00C525_B566"
post_id = "COPERNICUS/S1_GRD/S1B_IW_GRDH_1SDV_20170830T122203_20170830T122232_007169_00CA2C_E7BF"
county_id = "projects/YOUR_EE_PROJECT/assets/main_study_s12a_20261021/harris_county_parent_10m_sample"

county = ee.Image(county_id).select("b1")
pre = ee.Image(pre_id).select("VV").toDouble().updateMask(county)
post = ee.Image(post_id).select("VV").toDouble().updateMask(county)
d = post.subtract(pre)
d2 = d.multiply(d).toDouble()

n = 13129423
sum_d = 10875942.064187732
sum_d2 = 158407575.30405146
mean = sum_d / n
var = sum_d2 / n - mean ** 2
std = math.sqrt(max(var, 0.0))
threshold = mean - 1.5 * std

wc = ee.Image("JRC/GSW1_4/YearlyHistory/2016").select("waterClass")
obs = ee.Image("JRC/GSW1_4/Metadata").select("valid_obs")
known = (wc.eq(1).Or(wc.eq(2)).Or(wc.eq(3)).unmask(0)
         .Or(wc.mask().Not().And(obs.gt(0)).unmask(0)))
permanent = wc.eq(3).unmask(0)
flood = d.lt(threshold).And(permanent.Not()).updateMask(known)

tr = [10, 0, 49850, 0, -10, 788420]
left, top = tr[2], tr[5]
w, h = 4096, 4096
geom = ee.Geometry.Rectangle([left, top - h * 10, left + w * 10, top], proj=ee.Projection("EPSG:5070"), geodesic=False)

stats = ee.Image.cat(
    flood.eq(0).rename("f0"),
    flood.eq(1).rename("f1")
).reduceRegion(
    reducer=ee.Reducer.sum().unweighted(),
    geometry=geom,
    crs="EPSG:5070",
    crsTransform=tr,
    maxPixels=100000000,
    tileScale=4,
    bestEffort=False
).getInfo()

print("mean:", mean, "std:", std, "threshold:", threshold)
print("flood stats:", json.dumps(stats))
