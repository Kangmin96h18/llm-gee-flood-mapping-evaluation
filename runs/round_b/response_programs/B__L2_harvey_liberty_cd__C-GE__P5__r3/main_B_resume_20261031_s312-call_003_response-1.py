import ee, json, math

crs = "EPSG:5070"
tr = [10, 0, 95930, 0, -10, 829380]
w, h = 4096, 4096
rect = ee.Geometry.Rectangle([tr[2], tr[5] - h * 10, tr[2] + w * 10, tr[5]], proj=ee.Projection(crs), geodesic=False)
raw_county = ee.Image("projects/YOUR_EE_PROJECT/assets/s24_20261027_harvey_liberty_county_10m").select("b1")
county = raw_county.updateMask(raw_county.eq(1)).rename("county")
pre = ee.Image("COPERNICUS/S1_GRD/S1B_IW_GRDH_1SDV_20170818T122205_20170818T122235_006994_00C525_B566").select("VV").toDouble()
post = ee.Image("COPERNICUS/S1_GRD/S1B_IW_GRDH_1SDV_20170830T122203_20170830T122232_007169_00CA2C_E7BF").select("VV").toDouble()
diff = post.subtract(pre).updateMask(county).rename("d")

n = 10691525
sum_d = 10427847.895878978
sum_d2 = 106060004.64405522
mean = sum_d / n
var = sum_d2 / n - mean ** 2
std = math.sqrt(max(var, 0.0))
threshold = mean - 1.5 * std
print("mean:", mean, "std:", std, "threshold:", threshold)

wc = ee.ImageCollection("JRC/GSW1_4/YearlyHistory").filter(ee.Filter.eq("year", 2016)).first().select("waterClass")
obs = ee.Image("JRC/GSW1_4/Metadata").select("valid_obs")
known = wc.eq(1).Or(wc.eq(2)).Or(wc.eq(3)).unmask(0).Or(wc.mask().Not().And(obs.gt(0)).unmask(0))
permanent = wc.eq(3).unmask(0)
flood = diff.lt(threshold).And(permanent.Not()).updateMask(known)

valid = flood.mask().gt(0)
value = flood.unmask(0)
encoded = (ee.Image(2)
           .where(valid.And(value.eq(0)), 0)
           .where(valid.And(value.eq(1)), 1)
           .where(valid.And(value.neq(0)).And(value.neq(1)), 254)
           .where(county.unmask(0).eq(0), 255)
           .toUint8())
hist = encoded.reduceRegion(
    reducer=ee.Reducer.frequencyHistogram().unweighted(),
    geometry=rect,
    crs=crs,
    crsTransform=tr,
    maxPixels=100000000,
    tileScale=4,
    bestEffort=False
).getInfo()
print("encoded hist:", hist)
