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

s1_summer = (ee.ImageCollection("COPERNICUS/S1_GRD")
             .filterBounds(win_geom)
             .filterDate("2017-05-01", "2017-08-24T00:00:00Z")
             .filter(ee.Filter.eq("instrumentMode", "IW"))
             .filter(ee.Filter.eq("relativeOrbitNumber_start", 143))
             .select(["VV", "VH"]))

base_med = s1_summer.median()
base_mean = s1_summer.mean()
base_std = s1_summer.reduce(ee.Reducer.stdDev())

k20 = ee.Kernel.circle(20, "meters", True)
post_s = post.convolve(k20)
pre_s = pre.convolve(k20)
bmed_s = base_med.convolve(k20)
bmean_s = base_mean.convolve(k20)
bstd_s = base_std.convolve(k20).max(0.6)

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

inc_low = dVV_med.gt(4.5).And(dVV_pre.gt(4.5)).And(hnd.lt(3.0)).And(perm_wat.Not()).And(county)
inc_stats = ee.Image.cat([
    post_s.select("VH").rename("postVH"),
    post_s.select("VV").rename("postVV"),
    pre_s.select("VH").rename("preVH"),
    pre_s.select("VV").rename("preVV"),
    dVH_med.rename("dVH_med")
]).updateMask(inc_low).reduceRegion(
    reducer=ee.Reducer.percentile([10, 25, 50, 75, 90]),
    geometry=win_geom, crs=crs, scale=30, maxPixels=1e8
).getInfo()

# Hysteresis / seed + grow approach for flood mapping:
# Seed: high-confidence open floodwater
seed = (
    post_s.select("VH").lt(-20.2).And(dVH_med.lt(-2.5)).And(dVH_pre.lt(-2.0))
    .Or(post_s.select("VV").lt(-14.2).And(dVV_med.lt(-2.5)).And(dVV_pre.lt(-2.0)).And(post_s.select("VH").lt(-18.8)))
    .Or(dVH_med.lt(-4.0).And(dVH_pre.lt(-3.5)).And(post_s.select("VH").lt(-18.8)).And(z_VH.lt(-2.2)))
).And(perm_wat.Not()).And(slope.lt(5.0)).And(hnd.lt(10.0))

# Relaxed candidate within buffer of seed
relaxed = (
    post_s.select("VH").lt(-19.2).And(dVH_med.lt(-1.8)).And(dVH_pre.lt(-1.5))
    .Or(post_s.select("VV").lt(-13.2).And(dVV_med.lt(-1.8)).And(dVV_pre.lt(-1.5)).And(post_s.select("VH").lt(-18.0)))
    .Or(dVH_med.lt(-3.0).And(dVH_pre.lt(-2.5)).And(post_s.select("VH").lt(-18.0)).And(z_VH.lt(-1.8)))
).And(perm_wat.Not()).And(slope.lt(5.0)).And(hnd.lt(12.0))

near_seed = seed.focal_max(60, "circle", "meters")
grown = seed.Or(relaxed.And(near_seed))
# Morphological clean (remove tiny isolated specks, fill tiny holes)
cleaned = grown.focal_max(15, "circle", "meters").focal_min(15, "circle", "meters")
# Remove small connected components (< 6 pixels at 10m)
cc = cleaned.selfMask().connectedPixelCount(16, True)
final_open = cleaned.And(cc.gte(6))

fracs = ee.Image.cat([
    seed.rename("seed"),
    relaxed.rename("relaxed"),
    grown.rename("grown"),
    final_open.rename("final_open")
]).updateMask(county).reduceRegion(
    reducer=ee.Reducer.mean(), geometry=win_geom, crs=crs, scale=30, maxPixels=1e8
).getInfo()

print(json.dumps({
    "inc_stats": inc_stats,
    "fracs": fracs
}))
