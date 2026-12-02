import ee
import json
import math

county_id = "projects/YOUR_EE_PROJECT/assets/s24_20261027_harvey_liberty_county_10m"
raw = ee.Image(county_id).select("b1")
county = raw.updateMask(raw.eq(1)).rename("county")

pre_id = "COPERNICUS/S1_GRD/S1B_IW_GRDH_1SDV_20170818T122205_20170818T122235_006994_00C525_B566"
post_id = "COPERNICUS/S1_GRD/S1B_IW_GRDH_1SDV_20170830T122203_20170830T122232_007169_00CA2C_E7BF"

pre = ee.Image(pre_id).select("VV").toDouble().updateMask(county)
post = ee.Image(post_id).select("VV").toDouble().updateMask(county)

d = post.subtract(pre).rename("d")
d2 = d.multiply(d).rename("d2")

geom = ee.Geometry.Rectangle([95930, 829380 - 40960, 95930 + 40960, 829380],
                             proj=ee.Projection("EPSG:5070"), geodesic=False)

reducer = ee.Reducer.count().unweighted().combine(
    ee.Reducer.sum().unweighted(), sharedInputs=True
)
stats = ee.Image.cat([d, d2]).reduceRegion(
    reducer=reducer,
    geometry=geom,
    crs="EPSG:5070",
    crsTransform=[10, 0, 95930, 0, -10, 829380],
    maxPixels=100000000,
    tileScale=4,
    bestEffort=False
).getInfo()

n = int(stats["d_count"])
sum_d = float(stats["d_sum"])
sum_d2 = float(stats["d2_sum"])
mean = sum_d / n
var = sum_d2 / n - mean ** 2
std = math.sqrt(max(var, 0.0))
threshold = mean - 1.5 * std

wc = ee.ImageCollection("JRC/GSW1_4/YearlyHistory").filter(ee.Filter.eq("year", 2016)).first().select("waterClass")
obs = ee.Image("JRC/GSW1_4/Metadata").select("valid_obs")
known = (wc.eq(1).Or(wc.eq(2)).Or(wc.eq(3)).unmask(0)
         .Or(wc.mask().Not().And(obs.gt(0)).unmask(0)))
permanent = wc.eq(3).unmask(0)

flood = d.lt(threshold).And(permanent.Not()).updateMask(known)
print(json.dumps({"n": n, "sum_d": sum_d, "sum_d2": sum_d2, "mean": mean, "std": std, "threshold": threshold}))
