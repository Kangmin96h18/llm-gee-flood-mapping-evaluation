import ee, json, math

county = ee.Image("projects/YOUR_EE_PROJECT/assets/main_study_s12a_20261021/harris_county_parent_10m_sample").select("b1")
pre = ee.Image("COPERNICUS/S1_GRD/S1B_IW_GRDH_1SDV_20170818T122205_20170818T122235_006994_00C525_B566").select("VV")
post = ee.Image("COPERNICUS/S1_GRD/S1B_IW_GRDH_1SDV_20170830T122203_20170830T122232_007169_00CA2C_E7BF").select("VV")

crs = "EPSG:5070"
wt = [10, 0, 49850, 0, -10, 788420]
w, h = 4096, 4096
xmin = min(wt[2], wt[2] + wt[0] * w)
xmax = max(wt[2], wt[2] + wt[0] * w)
ymin = min(wt[5], wt[5] + wt[4] * h)
ymax = max(wt[5], wt[5] + wt[4] * h)
rect = ee.Geometry.Rectangle([xmin, ymin, xmax, ymax], proj=ee.Projection(crs), geodesic=False)

d = post.toDouble().subtract(pre.toDouble()).updateMask(county.mask())
d2 = d.multiply(d)
img = ee.Image.cat([
    d.rename("d"),
    d2.rename("d2")
])
reducer = ee.Reducer.count().unweighted().combine(
    ee.Reducer.sum().unweighted(), sharedInputs=True
)
res = img.reduceRegion(
    reducer=reducer,
    geometry=rect,
    crs=crs,
    crsTransform=wt,
    maxPixels=100000000,
    tileScale=4,
    bestEffort=False
).getInfo()
print(json.dumps(res))
n = int(res["d_count"])
sum_d = float(res["d_sum"])
sum_d2 = float(res["d2_sum"])
mean = sum_d / n
var = sum_d2 / n - mean ** 2
std = math.sqrt(max(var, 0.0))
thr = mean - 1.5 * std
print("n=", n, "mean=", mean, "std=", std, "thr=", thr)
