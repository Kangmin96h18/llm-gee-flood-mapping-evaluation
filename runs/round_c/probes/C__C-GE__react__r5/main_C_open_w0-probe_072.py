import ee
import json

crs = "EPSG:5070"
xmin, xmax = 49850, 49850 + 40960
ymin, ymax = 788420 - 40960, 788420
win_geom = ee.Geometry.Rectangle([xmin, ymin, xmax, ymax], ee.Projection(crs), False)

county_raw = ee.Image("projects/YOUR_EE_PROJECT/assets/main_study_s12a_20261021/harris_county_parent_10m_sample").select("b1")
county = county_raw.updateMask(county_raw.eq(1))

pre_id = "COPERNICUS/S1_GRD/S1B_IW_GRDH_1SDV_20170818T122205_20170818T122235_006994_00C525_B566"
post_id = "COPERNICUS/S1_GRD/S1B_IW_GRDH_1SDV_20170830T122203_20170830T122232_007169_00CA2C_E7BF"

pre = ee.Image(pre_id).select(["VV", "VH"])
post = ee.Image(post_id).select(["VV", "VH"])

# Check if all 39 scenes cover the full window or if some are partial
s1_pre_col = (ee.ImageCollection("COPERNICUS/S1_GRD")
              .filterBounds(win_geom)
              .filterDate("2017-01-01", "2017-08-24T00:00:00Z")
              .filter(ee.Filter.eq("instrumentMode", "IW"))
              .filter(ee.Filter.eq("relativeOrbitNumber_start", 143))
              .select(["VV", "VH"]))

count_img = s1_pre_col.select("VH").count().updateMask(county)
count_stats = count_img.reduceRegion(
    reducer=ee.Reducer.minMax(), geometry=win_geom, crs=crs, scale=100, maxPixels=1e8
).getInfo()

# Also check S1B only in orbit 143 (same exact satellite & footprint as pre and post)
s1b_col = (ee.ImageCollection("COPERNICUS/S1_GRD")
           .filterBounds(win_geom)
           .filterDate("2017-01-01", "2017-08-24T00:00:00Z")
           .filter(ee.Filter.eq("instrumentMode", "IW"))
           .filter(ee.Filter.eq("relativeOrbitNumber_start", 143))
           .filter(ee.Filter.eq("platform_number", "B"))
           .select(["VV", "VH"]))

s1b_count = s1b_col.select("VH").count().updateMask(county).reduceRegion(
    reducer=ee.Reducer.minMax(), geometry=win_geom, crs=crs, scale=100, maxPixels=1e8
).getInfo()

# Let's check candidate flood fractions under various criteria
merit = ee.Image("MERIT/Hydro/v1_0_1")
nasadem = ee.Image("NASA/NASADEM_HGT/001")
slope = ee.Terrain.slope(nasadem.select("elevation"))
hnd = merit.select("hnd")

post_f = post.focal_mean(25, "circle", "meters")
pre_f = pre.focal_mean(25, "circle", "meters")
base_med = s1b_col.median().focal_mean(25, "circle", "meters")
base_p10 = s1b_col.reduce(ee.Reducer.percentile([10])).focal_mean(25, "circle", "meters")

# Permanent water mask: MERIT wat > 0 or NASADEM swb > 0 or consistently water in baseline (e.g. base_med VH < -21.5 and base_med VV < -15)
perm_wat = (merit.select("wat").gt(0)
            .Or(nasadem.select("swb").gt(0))
            .Or(base_med.select("VH").lt(-21.5).And(base_med.select("VV").lt(-15.5)))
            .Or(pre_f.select("VH").lt(-22.0).And(pre_f.select("VV").lt(-16.0))))

dVH_base = post_f.select("VH").subtract(base_med.select("VH"))
dVV_base = post_f.select("VV").subtract(base_med.select("VV"))
dVH_pre = post_f.select("VH").subtract(pre_f.select("VH"))
dVV_pre = post_f.select("VV").subtract(pre_f.select("VV"))

# Test several flood rules (excluding perm_wat)
c1 = post_f.select("VH").lt(-20.5).And(dVH_base.lt(-2.5)).And(perm_wat.Not())
c2 = post_f.select("VH").lt(-20.0).And(dVH_base.lt(-3.0)).And(perm_wat.Not())
c3 = (post_f.select("VH").lt(-20.0).And(dVH_base.lt(-2.5))
      .Or(post_f.select("VV").lt(-14.0).And(dVV_base.lt(-2.5)).And(dVH_base.lt(-1.5)))
      .Or(dVH_base.lt(-4.0).And(post_f.select("VH").lt(-18.5)))).And(perm_wat.Not()).And(hnd.lt(10)).And(slope.lt(5))
c4 = (post_f.select("VH").lt(-20.5).And(dVH_base.lt(-2.5)).And(dVH_pre.lt(-2.0))
      .Or(post_f.select("VV").lt(-14.5).And(dVV_base.lt(-3.0)).And(dVV_pre.lt(-2.5)))
      .Or(dVH_base.lt(-4.0).And(dVH_pre.lt(-3.5)).And(post_f.select("VH").lt(-18.5)))).And(perm_wat.Not()).And(hnd.lt(10)).And(slope.lt(5))

fracs = ee.Image.cat([
    perm_wat.rename("perm_wat"),
    c1.rename("c1"),
    c2.rename("c2"),
    c3.rename("c3"),
    c4.rename("c4")
]).updateMask(county).reduceRegion(
    reducer=ee.Reducer.mean(), geometry=win_geom, crs=crs, scale=30, maxPixels=1e8
).getInfo()

print(json.dumps({
    "all_count": count_stats,
    "s1b_count": s1b_count,
    "fracs": fracs
}))
