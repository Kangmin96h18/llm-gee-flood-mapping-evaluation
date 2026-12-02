import ee, json

county = ee.Image("projects/YOUR_EE_PROJECT/assets/main_study_s12a_20261021/harris_county_parent_10m_sample").select("b1")
jrc_wc = ee.ImageCollection("JRC/GSW1_4/YearlyHistory").filter(ee.Filter.eq("year", 2016)).first().select("waterClass")
jrc_vo = ee.Image("JRC/GSW1_4/Metadata").select("valid_obs")

wc_fill = jrc_wc.unmask(-1)
vo_fill = jrc_vo.unmask(0)

wc_in_123 = wc_fill.eq(1).Or(wc_fill.eq(2)).Or(wc_fill.eq(3))
wc_masked_and_vo = wc_fill.eq(-1).And(vo_fill.gt(0))
jrc_known = wc_in_123.Or(wc_masked_and_vo)
perm_water = wc_fill.eq(3)

crs = "EPSG:5070"
wt = [10, 0, 49850, 0, -10, 788420]
w, h = 4096, 4096
xmin = min(wt[2], wt[2] + wt[0] * w)
xmax = max(wt[2], wt[2] + wt[0] * w)
ymin = min(wt[5], wt[5] + wt[4] * h)
ymax = max(wt[5], wt[5] + wt[4] * h)
rect = ee.Geometry.Rectangle([xmin, ymin, xmax, ymax], proj=ee.Projection(crs), geodesic=False)

stats = ee.Image.cat([
    jrc_known.rename("known"),
    perm_water.rename("perm"),
    wc_fill.eq(0).rename("wc0"),
    wc_masked_and_vo.rename("masked_vo")
]).updateMask(county.mask()).reduceRegion(
    reducer=ee.Reducer.sum().unweighted(),
    geometry=rect,
    crs=crs,
    crsTransform=wt,
    maxPixels=100000000,
    tileScale=4,
    bestEffort=False
).getInfo()
print(json.dumps(stats))
