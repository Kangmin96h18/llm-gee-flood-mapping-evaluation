import ee, json, math

county_mask = ee.Image("projects/YOUR_EE_PROJECT/assets/main_study_s12a_20261021/harris_county_parent_10m_sample").select("b1")
pre_vv = ee.Image("COPERNICUS/S1_GRD/S1B_IW_GRDH_1SDV_20170818T122205_20170818T122235_006994_00C525_B566").select("VV")
post_vv = ee.Image("COPERNICUS/S1_GRD/S1B_IW_GRDH_1SDV_20170830T122203_20170830T122232_007169_00CA2C_E7BF").select("VV")
jrc_waterclass = ee.ImageCollection("JRC/GSW1_4/YearlyHistory").filter(ee.Filter.eq("year", 2016)).first().select("waterClass")
jrc_valid_obs = ee.Image("JRC/GSW1_4/Metadata").select("valid_obs")

county_valid = county_mask.mask()
both_valid = pre_vv.mask().And(post_vv.mask())
d_img = post_vv.toDouble().subtract(pre_vv.toDouble())

wc_fill = jrc_waterclass.unmask(-1)
vo_fill = jrc_valid_obs.unmask(0)
jrc_known = wc_fill.eq(1).Or(wc_fill.eq(2)).Or(wc_fill.eq(3)).Or(wc_fill.eq(-1).And(vo_fill.gt(0)))
perm_water = wc_fill.eq(3)

threshold = -4.223938979351063
valid_class_mask = county_valid.And(both_valid).And(jrc_known)
flood_img = (
    ee.Image(0)
    .where(perm_water.Not().And(d_img.lt(threshold)), 1)
    .where(perm_water, 0)
    .updateMask(valid_class_mask)
)

crs = "EPSG:5070"
wt = [10, 0, 49850, 0, -10, 788420]
w, h = 4096, 4096
xmin = min(wt[2], wt[2] + wt[0] * w)
xmax = max(wt[2], wt[2] + wt[0] * w)
ymin = min(wt[5], wt[5] + wt[4] * h)
ymax = max(wt[5], wt[5] + wt[4] * h)
rect = ee.Geometry.Rectangle([xmin, ymin, xmax, ymax], proj=ee.Projection(crs), geodesic=False)

check = ee.Image.cat([
    flood_img.eq(1).unmask(0).rename("ones"),
    flood_img.eq(0).unmask(0).rename("zeros"),
    flood_img.mask().Not().rename("masked_in_county"),
    valid_class_mask.neq(flood_img.mask()).rename("mask_mismatch")
]).updateMask(county_valid).reduceRegion(
    reducer=ee.Reducer.sum().unweighted(),
    geometry=rect,
    crs=crs,
    crsTransform=wt,
    maxPixels=100000000,
    tileScale=4,
    bestEffort=False
).getInfo()
print(json.dumps(check))
