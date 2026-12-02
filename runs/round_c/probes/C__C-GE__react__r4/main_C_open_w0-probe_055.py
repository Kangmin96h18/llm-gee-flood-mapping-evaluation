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

pre = ee.Image(pre_id).select(["VV", "VH"])
post = ee.Image(post_id).select(["VV", "VH"])
county = ee.Image("projects/YOUR_EE_PROJECT/assets/main_study_s12a_20261021/harris_county_parent_10m_sample").select("b1")
county_mask = county.eq(1)

merit = ee.Image("MERIT/Hydro/v1_0_1")
nasadem = ee.Image("NASA/NASADEM_HGT/001")

s1_col = (ee.ImageCollection("COPERNICUS/S1_GRD")
          .filterBounds(win_geom)
          .filterDate("2017-05-01", "2017-08-24")
          .filter(ee.Filter.eq("instrumentMode", "IW"))
          .filter(ee.Filter.eq("orbitProperties_pass", "DESCENDING"))
          .filter(ee.Filter.eq("relativeOrbitNumber_start", 143))
          .select(["VV", "VH"]))

base_med = s1_col.median()

dVV_pre = post.select("VV").subtract(pre.select("VV")).rename("dVV_pre")
dVH_pre = post.select("VH").subtract(pre.select("VH")).rename("dVH_pre")
dVV_base = post.select("VV").subtract(base_med.select("VV")).rename("dVV_base")
dVH_base = post.select("VH").subtract(base_med.select("VH")).rename("dVH_base")

perm_water = merit.select("wat").gt(0).Or(nasadem.select("swb").gt(0)).Or(
    base_med.select("VH").lt(-21.5).And(base_med.select("VV").lt(-15.5))
)
land_mask = county_mask.And(perm_water.Not())

diff_stats = ee.Image.cat([
    dVV_pre, dVH_pre, dVV_base, dVH_base,
    post.select(["VV", "VH"]),
    base_med.select(["VV", "VH"]).rename(["bVV", "bVH"]),
    merit.select("hnd")
]).updateMask(land_mask).reduceRegion(
    reducer=ee.Reducer.percentile([1, 2, 3, 5, 7, 10, 15, 25, 50]),
    geometry=win_geom,
    crs=crs,
    scale=30,
    maxPixels=1e7,
    bestEffort=True
)

print(json.dumps({
    "col_size": s1_col.size().getInfo(),
    "diff_stats": diff_stats.getInfo()
}))
