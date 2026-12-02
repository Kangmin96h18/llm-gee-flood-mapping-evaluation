import ee, json

crs = "EPSG:5070"
xmin = 49850
xmax = 49850 + 4096 * 10
ymax = 788420
ymin = 788420 - 4096 * 10
win_geom = ee.Geometry.Rectangle([xmin, ymin, xmax, ymax], ee.Projection(crs), False)

county = ee.Image("projects/YOUR_EE_PROJECT/assets/main_study_s12a_20261021/harris_county_parent_10m_sample").select("b1")
county_mask = county.eq(1)

s1_orb = (ee.ImageCollection("COPERNICUS/S1_GRD")
          .filterBounds(win_geom)
          .filterDate("2016-09-01", "2017-08-24T00:00:00Z")
          .filter(ee.Filter.eq("instrumentMode", "IW"))
          .filter(ee.Filter.eq("orbitProperties_pass", "DESCENDING"))
          .filter(ee.Filter.eq("relativeOrbitNumber_start", 143))
          .select(["VV", "VH"]))

pre_id = "COPERNICUS/S1_GRD/S1B_IW_GRDH_1SDV_20170818T122205_20170818T122235_006994_00C525_B566"
post_id = "COPERNICUS/S1_GRD/S1B_IW_GRDH_1SDV_20170830T122203_20170830T122232_007169_00CA2C_E7BF"
pre = ee.Image(pre_id).select(["VV", "VH"])
post = ee.Image(post_id).select(["VV", "VH"])

ref_mean = s1_orb.mean()
ref_std = s1_orb.reduce(ee.Reducer.stdDev())
ref_med = s1_orb.median()

merit = ee.Image("MERIT/Hydro/v1_0_1")
nasadem = ee.Image("NASA/NASADEM_HGT/001")

# Pre-existing water candidates:
# 1. merit wat > 0 or nasadem swb > 0
# 2. multi-temporal SAR permanent water: e.g. ref_med VH < -21.5 or ref_med VV < -16
perm_hydro = merit.select("wat").gt(0).Or(nasadem.select("swb").gt(0))
perm_sar = ref_med.select("VH").lt(-21.5).And(pre.select("VH").lt(-21.5))
perm_union = perm_hydro.Or(perm_sar)

land_mask = county_mask.And(perm_union.Not())

# Smooth with 3x3 focal median or mean to reduce speckle
post_s = post.focal_median(1.5, "circle", "pixels")
pre_s = pre.focal_median(1.5, "circle", "pixels")
med_s = ref_med.focal_median(1.5, "circle", "pixels")

dVV_pre = post_s.select("VV").subtract(pre_s.select("VV"))
dVH_pre = post_s.select("VH").subtract(pre_s.select("VH"))
dVV_med = post_s.select("VV").subtract(med_s.select("VV"))
dVH_med = post_s.select("VH").subtract(med_s.select("VH"))

zVV = post_s.select("VV").subtract(ref_mean.select("VV")).divide(ref_std.select("VV_stdDev").max(0.5))
zVH = post_s.select("VH").subtract(ref_mean.select("VH")).divide(ref_std.select("VH_stdDev").max(0.5))

land_stats = ee.Image.cat([
    post_s.rename(["post_VV", "post_VH"]),
    pre_s.rename(["pre_VV", "pre_VH"]),
    med_s.rename(["med_VV", "med_VH"]),
    dVV_pre.rename("dVV_pre"),
    dVH_pre.rename("dVH_pre"),
    dVV_med.rename("dVV_med"),
    dVH_med.rename("dVH_med"),
    zVV.rename("zVV"),
    zVH.rename("zVH")
]).updateMask(land_mask).reduceRegion(
    reducer=ee.Reducer.percentile([1, 2, 3, 4, 5, 7, 10, 15, 20, 50]),
    geometry=win_geom,
    crs=crs,
    scale=30,
    maxPixels=1e8
).getInfo()

area_checks = ee.Image.cat([
    perm_hydro.rename("perm_hydro"),
    perm_sar.rename("perm_sar"),
    perm_union.rename("perm_union"),
    land_mask.And(post_s.select("VH").lt(-21.0)).rename("land_vh_21"),
    land_mask.And(post_s.select("VH").lt(-20.0)).rename("land_vh_20"),
    land_mask.And(dVH_med.lt(-3.0)).rename("land_dvh_med_3"),
    land_mask.And(dVH_pre.lt(-3.5)).rename("land_dvh_pre_35"),
    land_mask.And(dVV_med.lt(-3.0)).rename("land_dvv_med_3"),
    land_mask.And(dVV_pre.lt(-3.5)).rename("land_dvv_pre_35"),
    land_mask.And(zVH.lt(-2.0)).rename("land_zvh_2"),
    land_mask.And(zVV.lt(-2.0)).rename("land_zvv_2"),
]).updateMask(county_mask).reduceRegion(
    reducer=ee.Reducer.mean(),
    geometry=win_geom,
    crs=crs,
    scale=30,
    maxPixels=1e8
).getInfo()

print(json.dumps({"land_stats": land_stats, "area_checks": area_checks}))
