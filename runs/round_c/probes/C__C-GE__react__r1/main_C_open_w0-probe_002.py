import ee, json

crs = "EPSG:5070"
xmin = 49850
xmax = 49850 + 4096 * 10
ymax = 788420
ymin = 788420 - 4096 * 10
win_geom = ee.Geometry.Rectangle([xmin, ymin, xmax, ymax], ee.Projection(crs), False)

county = ee.Image("projects/YOUR_EE_PROJECT/assets/main_study_s12a_20261021/harris_county_parent_10m_sample").select("b1")
county_mask = county.eq(1)

pre_id = "COPERNICUS/S1_GRD/S1B_IW_GRDH_1SDV_20170818T122205_20170818T122235_006994_00C525_B566"
post_id = "COPERNICUS/S1_GRD/S1B_IW_GRDH_1SDV_20170830T122203_20170830T122232_007169_00CA2C_E7BF"

pre = ee.Image(pre_id).select(["VV", "VH"])
post = ee.Image(post_id).select(["VV", "VH"])

# Multi-temporal baseline from same orbit (143) in 2017 before Harvey
s1_base = (ee.ImageCollection("COPERNICUS/S1_GRD")
           .filterBounds(win_geom)
           .filterDate("2017-01-01", "2017-08-24")
           .filter(ee.Filter.eq("instrumentMode", "IW"))
           .filter(ee.Filter.eq("relativeOrbitNumber_start", 143))
           .select(["VV", "VH"]))

base_med = s1_base.median().rename(["VV_med", "VH_med"])
base_std = s1_base.reduce(ee.Reducer.stdDev()).rename(["VV_std", "VH_std"])

merit = ee.Image("MERIT/Hydro/v1_0_1").select(["wat", "hnd", "elv"])
nasadem = ee.Image("NASA/NASADEM_HGT/001").select(["elevation", "swb"])
slope = ee.Terrain.slope(nasadem.select("elevation")).rename("slope")

diff_vv = post.select("VV").subtract(base_med.select("VV_med")).rename("dVV")
diff_vh = post.select("VH").subtract(base_med.select("VH_med")).rename("dVH")
diff_pre_vv = post.select("VV").subtract(pre.select("VV")).rename("dVV_pre")
diff_pre_vh = post.select("VH").subtract(pre.select("VH")).rename("dVH_pre")

stack = (ee.Image.cat([
    post.rename(["VV_post", "VH_post"]),
    pre.rename(["VV_pre", "VH_pre"]),
    base_med, base_std,
    diff_vv, diff_vh, diff_pre_vv, diff_pre_vh,
    merit, nasadem, slope
]).updateMask(county_mask))

stats = stack.reduceRegion(
    reducer=ee.Reducer.percentile([1, 2, 5, 10, 25, 50, 75, 90, 95, 98, 99]),
    geometry=win_geom,
    crs=crs,
    scale=30,
    maxPixels=1e8
).getInfo()

# Also check water stats specifically where merit wat > 0 or swb > 0
wat_mask = merit.select("wat").gt(0).Or(nasadem.select("swb").gt(0))
wat_stats = post.addBands(base_med).updateMask(county_mask).updateMask(wat_mask).reduceRegion(
    reducer=ee.Reducer.percentile([5, 10, 25, 50, 75, 90, 95]),
    geometry=win_geom,
    crs=crs,
    scale=30,
    maxPixels=1e8
).getInfo()

print(json.dumps({"stats": stats, "wat_stats": wat_stats}))
