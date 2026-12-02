import ee, json

crs = "EPSG:5070"
xmin = 49850
xmax = 49850 + 4096 * 10
ymax = 788420
ymin = 788420 - 4096 * 10
win_geom = ee.Geometry.Rectangle([xmin, ymin, xmax, ymax], ee.Projection(crs), False)

county = ee.Image("projects/YOUR_EE_PROJECT/assets/main_study_s12a_20261021/harris_county_parent_10m_sample").select("b1")
county_mask = county.eq(1)

s1_2017 = (ee.ImageCollection("COPERNICUS/S1_GRD")
           .filterBounds(win_geom)
           .filterDate("2017-03-01", "2017-08-24T00:00:00Z")
           .filter(ee.Filter.eq("instrumentMode", "IW"))
           .filter(ee.Filter.eq("orbitProperties_pass", "DESCENDING"))
           .filter(ee.Filter.eq("relativeOrbitNumber_start", 143))
           .select(["VV", "VH"]))

pre_id = "COPERNICUS/S1_GRD/S1B_IW_GRDH_1SDV_20170818T122205_20170818T122235_006994_00C525_B566"
post_id = "COPERNICUS/S1_GRD/S1B_IW_GRDH_1SDV_20170830T122203_20170830T122232_007169_00CA2C_E7BF"
pre = ee.Image(pre_id).select(["VV", "VH"])
post = ee.Image(post_id).select(["VV", "VH"])

ref_med = s1_2017.median()
ref_mean = s1_2017.mean()
ref_std = s1_2017.reduce(ee.Reducer.stdDev())

merit = ee.Image("MERIT/Hydro/v1_0_1")
nasadem = ee.Image("NASA/NASADEM_HGT/001")
slope = ee.Terrain.slope(nasadem.select("elevation"))
hnd = merit.select("hnd")

# Smooth with 3x3 boxcar / circle mean (fast and clean)
post_s = post.focal_mean(1.5, "circle", "pixels")
pre_s = pre.focal_mean(1.5, "circle", "pixels")
med_s = ref_med.focal_mean(1.5, "circle", "pixels")

# Permanent water:
# MERIT wat > 0 or NASADEM swb > 0, OR consistently water in both pre and ref_med
perm_hydro = merit.select("wat").gt(0).Or(nasadem.select("swb").gt(0))
perm_sar = (med_s.select("VH").lt(-21.2).And(pre_s.select("VH").lt(-21.2))).Or(
    med_s.select("VV").lt(-15.5).And(pre_s.select("VV").lt(-15.5))
)
perm_water = perm_hydro.Or(perm_sar)
land = county_mask.And(perm_water.Not())

dVH_pre = post_s.select("VH").subtract(pre_s.select("VH"))
dVH_med = post_s.select("VH").subtract(med_s.select("VH"))
dVV_pre = post_s.select("VV").subtract(pre_s.select("VV"))
dVV_med = post_s.select("VV").subtract(med_s.select("VV"))

# Check candidate flood definitions on land:
# C1: post dark in VH or VV AND significant drop in VH or VV
c_vh_dark_drop = post_s.select("VH").lt(-19.2).And(dVH_med.lt(-2.5).Or(dVH_pre.lt(-2.8)))
c_vv_dark_drop = post_s.select("VV").lt(-12.8).And(dVV_med.lt(-2.2).Or(dVV_pre.lt(-2.5)))
c_strong_drop = dVH_med.lt(-3.5).And(dVH_pre.lt(-3.5)).And(post_s.select("VH").lt(-18.0))
c_both_drop = dVH_med.lt(-2.2).And(dVV_med.lt(-1.8)).And(post_s.select("VH").lt(-18.2)).And(post_s.select("VV").lt(-11.8))

c_union = c_vh_dark_drop.Or(c_vv_dark_drop).Or(c_strong_drop).Or(c_both_drop)
c_topo = c_union.And(slope.lt(5.0)).And(hnd.lt(10.0).Or(hnd.mask().Not()))

checks = ee.Image.cat([
    c_vh_dark_drop.rename("c_vh_dark_drop"),
    c_vv_dark_drop.rename("c_vv_dark_drop"),
    c_strong_drop.rename("c_strong_drop"),
    c_both_drop.rename("c_both_drop"),
    c_union.rename("c_union"),
    c_topo.rename("c_topo"),
]).updateMask(land).reduceRegion(
    reducer=ee.Reducer.mean(),
    geometry=win_geom,
    crs=crs,
    scale=20,
    maxPixels=1e8
).getInfo()

# Also check hnd distribution inside c_union on land
hnd_in_flood = hnd.updateMask(land.And(c_union)).reduceRegion(
    reducer=ee.Reducer.percentile([10, 25, 50, 75, 90, 95, 99]),
    geometry=win_geom,
    crs=crs,
    scale=20,
    maxPixels=1e8
).getInfo()

print(json.dumps({
    "s1_2017_count": s1_2017.size().getInfo(),
    "checks": checks,
    "hnd_in_flood": hnd_in_flood
}))
