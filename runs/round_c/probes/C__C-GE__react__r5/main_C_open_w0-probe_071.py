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

s1_pre_col = (ee.ImageCollection("COPERNICUS/S1_GRD")
              .filterBounds(win_geom)
              .filterDate("2017-01-01", "2017-08-24T00:00:00Z")
              .filter(ee.Filter.eq("instrumentMode", "IW"))
              .filter(ee.Filter.eq("relativeOrbitNumber_start", 143))
              .select(["VV", "VH"]))

base_med = s1_pre_col.median()
base_std = s1_pre_col.reduce(ee.Reducer.stdDev())

merit = ee.Image("MERIT/Hydro/v1_0_1")
nasadem = ee.Image("NASA/NASADEM_HGT/001")

# Smooth with focal_median or focal_mean (30m radius)
post_s = post.focal_mean(30, "circle", "meters")
pre_s = pre.focal_mean(30, "circle", "meters")
base_s = base_med.focal_mean(30, "circle", "meters")

dVV_pre = post_s.select("VV").subtract(pre_s.select("VV"))
dVH_pre = post_s.select("VH").subtract(pre_s.select("VH"))
dVV_base = post_s.select("VV").subtract(base_s.select("VV"))
dVH_base = post_s.select("VH").subtract(base_s.select("VH"))

# Check statistics on MERIT wat > 0 vs wat == 0
wat_mask = merit.select("wat").gt(0).Or(nasadem.select("swb").gt(0))
land_mask = wat_mask.Not().And(county)

stats_wat = ee.Image.cat([
    base_s.rename(["bVV", "bVH"]),
    pre_s.rename(["preVV", "preVH"]),
    post_s.rename(["postVV", "postVH"])
]).updateMask(wat_mask.And(county)).reduceRegion(
    reducer=ee.Reducer.percentile([10, 25, 50, 75, 90]),
    geometry=win_geom, crs=crs, scale=30, maxPixels=1e8
).getInfo()

stats_land = ee.Image.cat([
    base_s.rename(["bVV", "bVH"]),
    pre_s.rename(["preVV", "preVH"]),
    post_s.rename(["postVV", "postVH"]),
    dVV_pre.rename("dVV_pre"), dVH_pre.rename("dVH_pre"),
    dVV_base.rename("dVV_base"), dVH_base.rename("dVH_base"),
]).updateMask(land_mask).reduceRegion(
    reducer=ee.Reducer.percentile([1, 2, 3, 5, 10, 25, 50, 75, 90, 95]),
    geometry=win_geom, crs=crs, scale=30, maxPixels=1e8
).getInfo()

print(json.dumps({"wat": stats_wat, "land": stats_land}))
