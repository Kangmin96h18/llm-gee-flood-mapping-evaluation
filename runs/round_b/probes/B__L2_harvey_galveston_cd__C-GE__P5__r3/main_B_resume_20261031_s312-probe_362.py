import ee, json, math

crs = "EPSG:5070"
tr = [10, 0, 70330, 0, -10, 721860]
width = 4096
height = 4096
left, top = tr[2], tr[5]
rect = ee.Geometry.Rectangle([left, top - height * 10, left + width * 10, top], proj=ee.Projection(crs), geodesic=False)

raw_county = ee.Image("projects/YOUR_EE_PROJECT/assets/s24_20261027_harvey_galveston_county_10m").select("b1")
county = raw_county.updateMask(raw_county.eq(1)).rename("county")

pre = ee.Image("COPERNICUS/S1_GRD/S1B_IW_GRDH_1SDV_20170818T122205_20170818T122235_006994_00C525_B566").select("VV").toDouble()
post = ee.Image("COPERNICUS/S1_GRD/S1B_IW_GRDH_1SDV_20170830T122203_20170830T122232_007169_00CA2C_E7BF").select("VV").toDouble()

d = post.subtract(pre).updateMask(county).rename("d")
d2 = d.multiply(d).toDouble().rename("d2")
comb = ee.Image.cat([d, d2])

r1 = ee.Reducer.count().unweighted().combine(ee.Reducer.sum().unweighted(), sharedInputs=True)
res1 = comb.reduceRegion(
    reducer=r1,
    geometry=rect,
    crs=crs,
    crsTransform=tr,
    maxPixels=100000000,
    tileScale=4,
    bestEffort=False
).getInfo()

n = int(res1.get("d_count") or 0)
sum_d = float(res1.get("d_sum") or 0.0)
sum_d2 = float(res1.get("d2_sum") or 0.0)
mean = sum_d / n
var = sum_d2 / n - mean ** 2
std = math.sqrt(max(var, 0.0))
threshold = mean - 1.5 * std
print("stats:", json.dumps({"n": n, "sum_d": sum_d, "sum_d2": sum_d2, "mean": mean, "std": std, "threshold": threshold}))
