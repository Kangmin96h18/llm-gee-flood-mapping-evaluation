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

merit = ee.Image("MERIT/Hydro/v1_0_1")
nasadem = ee.Image("NASA/NASADEM_HGT/001")

# Check valid pixel counts inside county_mask at 10m
counts = ee.Image.cat([
    county_mask.rename("county"),
    pre.select("VV").mask().rename("pre_valid"),
    post.select("VV").mask().rename("post_valid"),
    merit.select("wat").gt(0).rename("merit_wat"),
    nasadem.select("swb").gt(0).rename("nasa_swb")
]).updateMask(county_mask).reduceRegion(
    reducer=ee.Reducer.sum(),
    geometry=win_geom,
    crs=crs,
    crsTransform=[10, 0, 49850, 0, -10, 788420],
    maxPixels=1e8
).getInfo()

# Check stats over permanent water (merit wat > 0 or nasadem swb > 0) vs land
perm_wat = merit.select("wat").gt(0).Or(nasadem.select("swb").gt(0))
wat_stats = ee.Image.cat([
    post.rename(["post_VV", "post_VH"]),
    pre.rename(["pre_VV", "pre_VH"])
]).updateMask(county_mask.And(perm_wat)).reduceRegion(
    reducer=ee.Reducer.percentile([10, 25, 50, 75, 90]),
    geometry=win_geom,
    crs=crs,
    scale=20,
    maxPixels=1e8
).getInfo()

print(json.dumps({"counts": counts, "wat_stats": wat_stats}))
