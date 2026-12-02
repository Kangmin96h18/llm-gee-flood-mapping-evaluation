import ee
import json

crs = "EPSG:5070"
window_transform = [10, 0, 49850, 0, -10, 788420]
width = 4096
height = 4096
pre_id = "COPERNICUS/S1_GRD/S1B_IW_GRDH_1SDV_20170818T122205_20170818T122235_006994_00C525_B566"
post_id = "COPERNICUS/S1_GRD/S1B_IW_GRDH_1SDV_20170830T122203_20170830T122232_007169_00CA2C_E7BF"
county_asset_id = "projects/YOUR_EE_PROJECT/assets/main_study_s12a_20261021/harris_county_parent_10m_sample"

county_mask = ee.Image(county_asset_id).select("b1")
jrc_waterclass = ee.Image("JRC/GSW1_4/YearlyHistory/2016").select("waterClass")
jrc_valid_obs = ee.Image("JRC/GSW1_4/Metadata").select("valid_obs")

pre_vv = ee.Image(pre_id).select("VV").toDouble()
post_vv = ee.Image(post_id).select("VV").toDouble()
d = post_vv.subtract(pre_vv).toDouble()

wc_mask = jrc_waterclass.mask()
wc_unmasked = jrc_waterclass.unmask(-1)
vo_unmasked = jrc_valid_obs.unmask(0)

wc_in_123 = wc_unmasked.eq(1).Or(wc_unmasked.eq(2)).Or(wc_unmasked.eq(3))
jrc_known = wc_in_123.Or(wc_mask.Not().And(vo_unmasked.gt(0)))
perm_water = wc_unmasked.eq(3)

classified_mask = county_mask.mask().And(pre_vv.mask()).And(post_vv.mask()).And(jrc_known)
threshold = -4.223938966114849
flood_raw = d.lt(threshold).And(perm_water.Not())
flood_img = flood_raw.updateMask(classified_mask).rename("flood")

xmin = min(window_transform[2], window_transform[2] + window_transform[0] * width)
xmax = max(window_transform[2], window_transform[2] + window_transform[0] * width)
ymin = min(window_transform[5], window_transform[5] + window_transform[4] * height)
ymax = max(window_transform[5], window_transform[5] + window_transform[4] * height)
rect = ee.Geometry.Rectangle([xmin, ymin, xmax, ymax], proj=ee.Projection(crs), geodesic=False)

reducer = ee.Reducer.count().combine(ee.Reducer.sum().unweighted(), sharedInputs=True)
res = flood_img.reduceRegion(
    reducer=reducer,
    geometry=rect,
    crs=crs,
    crsTransform=window_transform,
    maxPixels=100000000,
    tileScale=4,
    bestEffort=False
).getInfo()
print(json.dumps(res))
