import ee
import json

crs = "EPSG:5070"
window_transform = [10, 0, 95930, 0, -10, 829380]
width = 4096
height = 4096
pre_id = "COPERNICUS/S1_GRD/S1B_IW_GRDH_1SDV_20170818T122205_20170818T122235_006994_00C525_B566"
post_id = "COPERNICUS/S1_GRD/S1B_IW_GRDH_1SDV_20170830T122203_20170830T122232_007169_00CA2C_E7BF"
county_asset_id = "projects/YOUR_EE_PROJECT/assets/s24_20261027_harvey_liberty_county_10m"

raw_county = ee.Image(county_asset_id).select("b1")
county = raw_county.updateMask(raw_county.eq(1)).rename("county")

left, top = window_transform[2], window_transform[5]
rect = ee.Geometry.Rectangle(
    [left, top - height * 10, left + width * 10, top],
    proj=ee.Projection(crs),
    geodesic=False
)

pre_vv = ee.Image(pre_id).select("VV").toDouble()
post_vv = ee.Image(post_id).select("VV").toDouble()

diff = post_vv.subtract(pre_vv).updateMask(county).rename("d")
diff2 = diff.multiply(diff).rename("d2")

# Let's check different ways to do reduceRegion in one call for n, sum_d, sum_d2
r1 = ee.Image.cat([diff, diff2]).reduceRegion(
    reducer=ee.Reducer.count().combine(ee.Reducer.sum(), sharedInputs=True).unweighted(),
    geometry=rect,
    crs=crs,
    crsTransform=window_transform,
    maxPixels=100000000,
    tileScale=4,
    bestEffort=False
).getInfo()

r2 = ee.Image.cat([diff.rename("n"), diff.rename("sum_d"), diff2.rename("sum_d2")]).reduceRegion(
    reducer=ee.Reducer.count().unweighted().forEachBand(ee.Image.cat([diff.rename("n")])).combine(
        ee.Reducer.sum().unweighted().forEachBand(ee.Image.cat([diff.rename("sum_d"), diff2.rename("sum_d2")]))
    ),
    geometry=rect,
    crs=crs,
    crsTransform=window_transform,
    maxPixels=100000000,
    tileScale=4,
    bestEffort=False
).getInfo()

print("r1:", json.dumps(r1))
print("r2:", json.dumps(r2))
