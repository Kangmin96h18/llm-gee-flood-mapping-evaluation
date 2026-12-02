import ee
import json
import math

crs = "EPSG:5070"
window_transform = [10, 0, 95930, 0, -10, 829380]
width = 4096
height = 4096
pre_id = "COPERNICUS/S1_GRD/S1B_IW_GRDH_1SDV_20170818T122205_20170818T122235_006994_00C525_B566"
post_id = "COPERNICUS/S1_GRD/S1B_IW_GRDH_1SDV_20170830T122203_20170830T122232_007169_00CA2C_E7BF"
county_asset_id = "projects/YOUR_EE_PROJECT/assets/s24_20261027_harvey_liberty_county_10m"

raw_county = ee.Image(county_asset_id).select("b1")
county = raw_county.updateMask(raw_county.eq(1)).rename("county")

wc = ee.ImageCollection("JRC/GSW1_4/YearlyHistory").filter(ee.Filter.eq("year", 2016)).first().select("waterClass")
obs = ee.Image("JRC/GSW1_4/Metadata").select("valid_obs")

left, top = window_transform[2], window_transform[5]
rect = ee.Geometry.Rectangle(
    [left, top - height * 10, left + width * 10, top],
    proj=ee.Projection(crs),
    geodesic=False
)

pre_vv = ee.Image(pre_id).select("VV").toDouble().updateMask(county)
post_vv = ee.Image(post_id).select("VV").toDouble().updateMask(county)

diff = post_vv.subtract(pre_vv).toDouble().rename("d")
diff2 = diff.multiply(diff).toDouble().rename("d2")

stats = ee.Image.cat([diff, diff2]).reduceRegion(
    reducer=ee.Reducer.count().combine(ee.Reducer.sum(), sharedInputs=True).unweighted(),
    geometry=rect,
    crs=crs,
    crsTransform=window_transform,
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

known = (wc.eq(1).Or(wc.eq(2)).Or(wc.eq(3)).unmask(0)
         .Or(wc.mask().Not().And(obs.gt(0)).unmask(0)))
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
    crsTransform=window_transform,
    maxPixels=100000000,
    tileScale=4,
    bestEffort=False
).getInfo()

print("Encoded histogram:", json.dumps(hist))
