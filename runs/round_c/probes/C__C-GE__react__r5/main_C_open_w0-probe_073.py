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

# All orbit 143 pre-event scenes in 2017 (39 scenes)
s1_col = (ee.ImageCollection("COPERNICUS/S1_GRD")
          .filterBounds(win_geom)
          .filterDate("2017-01-01", "2017-08-24T00:00:00Z")
          .filter(ee.Filter.eq("instrumentMode", "IW"))
          .filter(ee.Filter.eq("relativeOrbitNumber_start", 143))
          .select(["VV", "VH"]))

# Compute multi-temporal mean and stdDev on lightly smoothed images or raw images
base_mean = s1_col.mean()
base_med = s1_col.median()
base_std = s1_col.reduce(ee.Reducer.stdDev())

# Smooth with a 25m circle focal mean (or boxcar) to suppress speckle while preserving 10m resolution
kernel = ee.Kernel.circle(25, "meters", True)
post_s = post.convolve(kernel)
pre_s = pre.convolve(kernel)
bmean_s = base_mean.convolve(kernel)
bmed_s = base_med.convolve(kernel)
bstd_s = base_std.convolve(kernel).max(0.75)

z_VH = post_s.select("VH").subtract(bmean_s.select("VH")).divide(bstd_s.select("VH_stdDev"))
z_VV = post_s.select("VV").subtract(bmean_s.select("VV")).divide(bstd_s.select("VV_stdDev"))

dVH_med = post_s.select("VH").subtract(bmed_s.select("VH"))
dVV_med = post_s.select("VV").subtract(bmed_s.select("VV"))
dVH_pre = post_s.select("VH").subtract(pre_s.select("VH"))
dVV_pre = post_s.select("VV").subtract(pre_s.select("VV"))

merit = ee.Image("MERIT/Hydro/v1_0_1")
nasadem = ee.Image("NASA/NASADEM_HGT/001")
slope = ee.Terrain.slope(nasadem.select("elevation"))
hnd = merit.select("hnd")

# Check permanent water definitions:
# 1. MERIT wat > 0 (permanent water)
# 2. NASADEM swb > 0
# 3. S1 multi-temporal baseline permanent water: bmed_s VH < -21.5 or (bmed_s VH < -20.5 and bmed_s VV < -15.0)
perm_merit = merit.select("wat").gt(0)
perm_swb = nasadem.select("swb").gt(0)
perm_s1 = bmed_s.select("VH").lt(-21.2).Or(bmed_s.select("VH").lt(-20.2).And(bmed_s.select("VV").lt(-15.0)))
perm_pre = pre_s.select("VH").lt(-21.8).And(pre_s.select("VV").lt(-15.5))

perm_union = perm_merit.Or(perm_swb).Or(perm_s1).Or(perm_pre)

# Check stats of z_VH, z_VV, dVH_med, post_VH inside HND < 5m vs HND > 10m (non-water)
low_hnd = perm_union.Not().And(hnd.lt(3.0)).And(county)
high_hnd = perm_union.Not().And(hnd.gt(8.0)).And(county)

stats_low = ee.Image.cat([
    post_s.select("VH").rename("postVH"),
    post_s.select("VV").rename("postVV"),
    dVH_med.rename("dVH_med"),
    dVV_med.rename("dVV_med"),
    dVH_pre.rename("dVH_pre"),
    z_VH.rename("z_VH"),
    z_VV.rename("z_VV")
]).updateMask(low_hnd).reduceRegion(
    reducer=ee.Reducer.percentile([1, 2, 5, 8, 10, 15, 20, 50]),
    geometry=win_geom, crs=crs, scale=30, maxPixels=1e8
).getInfo()

stats_high = ee.Image.cat([
    post_s.select("VH").rename("postVH"),
    post_s.select("VV").rename("postVV"),
    dVH_med.rename("dVH_med"),
    dVV_med.rename("dVV_med"),
    dVH_pre.rename("dVH_pre"),
    z_VH.rename("z_VH"),
    z_VV.rename("z_VV")
]).updateMask(high_hnd).reduceRegion(
    reducer=ee.Reducer.percentile([1, 2, 5, 8, 10, 15, 20, 50]),
    geometry=win_geom, crs=crs, scale=30, maxPixels=1e8
).getInfo()

perm_fracs = ee.Image.cat([
    perm_merit.rename("merit"),
    perm_swb.rename("swb"),
    perm_s1.rename("s1"),
    perm_pre.rename("pre"),
    perm_union.rename("union")
]).updateMask(county).reduceRegion(
    reducer=ee.Reducer.mean(), geometry=win_geom, crs=crs, scale=30, maxPixels=1e8
).getInfo()

print(json.dumps({
    "perm_fracs": perm_fracs,
    "low_hnd": stats_low,
    "high_hnd": stats_high
}))
