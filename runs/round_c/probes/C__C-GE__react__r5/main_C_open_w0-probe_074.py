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

# Recent pre-event scenes (May 1 to Aug 24, 2017, orbit 143)
s1_summer = (ee.ImageCollection("COPERNICUS/S1_GRD")
             .filterBounds(win_geom)
             .filterDate("2017-05-01", "2017-08-24T00:00:00Z")
             .filter(ee.Filter.eq("instrumentMode", "IW"))
             .filter(ee.Filter.eq("relativeOrbitNumber_start", 143))
             .select(["VV", "VH"]))

base_med = s1_summer.median()
base_mean = s1_summer.mean()
base_std = s1_summer.reduce(ee.Reducer.stdDev())

k25 = ee.Kernel.circle(25, "meters", True)
post_s = post.convolve(k25)
pre_s = pre.convolve(k25)
bmed_s = base_med.convolve(k25)
bmean_s = base_mean.convolve(k25)
bstd_s = base_std.convolve(k25).max(0.6)

merit = ee.Image("MERIT/Hydro/v1_0_1")
nasadem = ee.Image("NASA/NASADEM_HGT/001")
slope = ee.Terrain.slope(nasadem.select("elevation"))
hnd = merit.select("hnd")

perm_wat = (merit.select("wat").gt(0)
            .Or(nasadem.select("swb").gt(0))
            .Or(bmed_s.select("VH").lt(-22.0).And(bmed_s.select("VV").lt(-16.0)))
            .Or(pre_s.select("VH").lt(-22.0).And(pre_s.select("VV").lt(-16.0))))

dVH_med = post_s.select("VH").subtract(bmed_s.select("VH"))
dVV_med = post_s.select("VV").subtract(bmed_s.select("VV"))
dVH_pre = post_s.select("VH").subtract(pre_s.select("VH"))
dVV_pre = post_s.select("VV").subtract(pre_s.select("VV"))
z_VH = post_s.select("VH").subtract(bmean_s.select("VH")).divide(bstd_s.select("VH_stdDev"))
z_VV = post_s.select("VV").subtract(bmean_s.select("VV")).divide(bstd_s.select("VV_stdDev"))

# Also check if there are any OTHER post-event scenes in COPERNICUS/S1_GRD between Aug 25 and Aug 30 12:23Z
s1_event = (ee.ImageCollection("COPERNICUS/S1_GRD")
            .filterBounds(win_geom)
            .filterDate("2017-08-25T00:00:00Z", "2017-08-30T12:23:00Z"))

# Check flood candidates with different combinations of dark water + strong decrease + double bounce in floodplains
# Wait: does SAR flood mapping here primarily target open floodwater (dark backscatter decrease) or also double bounce?
# Let's check how much area has strong increase (dVV > 5, dVH > 3) in low HND vs high HND!
inc_low = dVV_med.gt(4.5).And(dVV_pre.gt(4.5)).And(hnd.lt(3.0)).And(perm_wat.Not())
inc_high = dVV_med.gt(4.5).And(dVV_pre.gt(4.5)).And(hnd.gt(5.0)).And(perm_wat.Not())

# Dark water flood candidates:
# Core flood: post_VH is low AND dropped significantly from both summer median and Aug 18 pre scene
f_strict = (
    post_s.select("VH").lt(-20.2).And(dVH_med.lt(-2.5)).And(dVH_pre.lt(-2.0))
    .Or(post_s.select("VV").lt(-14.2).And(dVV_med.lt(-2.5)).And(dVV_pre.lt(-2.0)).And(post_s.select("VH").lt(-18.5)))
    .Or(dVH_med.lt(-3.8).And(dVH_pre.lt(-3.5)).And(post_s.select("VH").lt(-18.5)))
).And(perm_wat.Not()).And(slope.lt(5.0)).And(hnd.lt(12.0))

f_medium = (
    post_s.select("VH").lt(-19.5).And(dVH_med.lt(-2.2)).And(dVH_pre.lt(-1.8))
    .Or(post_s.select("VV").lt(-13.5).And(dVV_med.lt(-2.2)).And(dVV_pre.lt(-1.8)).And(post_s.select("VH").lt(-18.0)))
    .Or(dVH_med.lt(-3.2).And(dVH_pre.lt(-2.8)).And(post_s.select("VH").lt(-18.0)).And(z_VH.lt(-2.0)))
).And(perm_wat.Not()).And(slope.lt(5.0)).And(hnd.lt(12.0))

f_zscore = (
    z_VH.lt(-2.0).And(dVH_med.lt(-2.0)).And(post_s.select("VH").lt(-19.0))
    .Or(z_VV.lt(-2.0).And(dVV_med.lt(-2.0)).And(post_s.select("VV").lt(-13.5)).And(post_s.select("VH").lt(-18.0)))
).And(perm_wat.Not()).And(slope.lt(5.0)).And(hnd.lt(12.0))

fracs = ee.Image.cat([
    perm_wat.rename("perm_wat"),
    f_strict.rename("f_strict"),
    f_medium.rename("f_medium"),
    f_zscore.rename("f_zscore"),
    inc_low.rename("inc_low"),
    inc_high.rename("inc_high")
]).updateMask(county).reduceRegion(
    reducer=ee.Reducer.mean(), geometry=win_geom, crs=crs, scale=30, maxPixels=1e8
).getInfo()

print(json.dumps({
    "summer_count": s1_summer.size().getInfo(),
    "event_ids": s1_event.aggregate_array("system:index").getInfo(),
    "fracs": fracs
}))
