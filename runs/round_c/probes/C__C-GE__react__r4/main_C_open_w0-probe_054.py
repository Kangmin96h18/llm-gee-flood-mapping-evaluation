import ee, json

crs = "EPSG:5070"
transform = [10, 0, 49850, 0, -10, 788420]
width = 4096
height = 4096
xmin = 49850
xmax = xmin + width * 10
ymax = 788420
ymin = ymax - height * 10
win_geom = ee.Geometry.Rectangle([xmin, ymin, xmax, ymax], crs, False)

pre_id = "COPERNICUS/S1_GRD/S1B_IW_GRDH_1SDV_20170818T122205_20170818T122235_006994_00C525_B566"
post_id = "COPERNICUS/S1_GRD/S1B_IW_GRDH_1SDV_20170830T122203_20170830T122232_007169_00CA2C_E7BF"

pre = ee.Image(pre_id)
post = ee.Image(post_id)
county = ee.Image("projects/YOUR_EE_PROJECT/assets/main_study_s12a_20261021/harris_county_parent_10m_sample").select("b1")
county_mask = county.eq(1)

merit = ee.Image("MERIT/Hydro/v1_0_1")
nasadem = ee.Image("NASA/NASADEM_HGT/001")

# Multi-temporal baseline from 2017 pre-Harvey same orbit (143)
s1_col = (ee.ImageCollection("COPERNICUS/S1_GRD")
          .filterBounds(win_geom)
          .filterDate("2017-03-01", "2017-08-24")
          .filter(ee.Filter.eq("instrumentMode", "IW"))
          .filter(ee.Filter.eq("orbitProperties_pass", "DESCENDING"))
          .filter(ee.Filter.eq("relativeOrbitNumber_start", 143))
          .select(["VV", "VH"]))

base_med = s1_col.median()
base_std = s1_col.reduce(ee.Reducer.stdDev())
base_p10 = s1_col.reduce(ee.Reducer.percentile([10]))

# Smooth with focal median / boxcar (e.g. 30m radius)
post_s = post.select(["VV", "VH"]).focal_median(25, "circle", "meters")
pre_s = pre.select(["VV", "VH"]).focal_median(25, "circle", "meters")
base_s = base_med.focal_median(25, "circle", "meters")

dVV_pre = post_s.select("VV").subtract(pre_s.select("VV")).rename("dVV_pre")
dVH_pre = post_s.select("VH").subtract(pre_s.select("VH")).rename("dVH_pre")
dVV_base = post_s.select("VV").subtract(base_s.select("VV")).rename("dVV_base")
dVH_base = post_s.select("VH").subtract(base_s.select("VH")).rename("dVH_base")

perm_water = merit.select("wat").gt(0).Or(nasadem.select("swb").gt(0)).Or(
    base_s.select("VH").lt(-21.5).And(base_s.select("VV").lt(-15.5))
)
land_mask = county_mask.And(perm_water.Not())

diff_stats = ee.Image.cat([dVV_pre, dVH_pre, dVV_base, dVH_base, post_s.select(["VV", "VH"]), base_s.select(["VV", "VH"]).rename(["bVV", "bVH"]), merit.select("hnd")]).updateMask(land_mask).reduceRegion(
    reducer=ee.Reducer.percentile([1, 2, 3, 4, 5, 7, 10, 15, 20, 50]),
    geometry=win_geom,
    crs=crs,
    crsTransform=transform,
    maxPixels=1e8,
    bestEffort=True
)

# Also check stats where dVH_base < -4 and post_VH < -19 on land
cand_flood = land_mask.And(post_s.select("VH").lt(-19.5)).And(dVH_base.lt(-3.5))
cand_stats = ee.Image.cat([post_s.select(["VV", "VH"]), dVV_base, dVH_base, merit.select("hnd")]).updateMask(cand_flood).reduceRegion(
    reducer=ee.Reducer.percentile([10, 25, 50, 75, 90]),
    geometry=win_geom,
    crs=crs,
    crsTransform=transform,
    maxPixels=1e8,
    bestEffort=True
)

print(json.dumps({
    "diff_stats": diff_stats.getInfo(),
    "cand_stats": cand_stats.getInfo()
}))
