import ee, json

crs = "EPSG:5070"
transform = [10, 0, 49850, 0, -10, 788420]
width = 4096
height = 4096
xmin = 49850
xmax = xmin + width * 10
ymax = 788420
ymin = ymax + 0 - height * 10
win_geom = ee.Geometry.Rectangle([xmin, ymin, xmax, ymax], crs, False)

pre_id = "COPERNICUS/S1_GRD/S1B_IW_GRDH_1SDV_20170818T122205_20170818T122235_006994_00C525_B566"
post_id = "COPERNICUS/S1_GRD/S1B_IW_GRDH_1SDV_20170830T122203_20170830T122232_007169_00CA2C_E7BF"

pre = ee.Image(pre_id).select(["VV", "VH"])
post = ee.Image(post_id).select(["VV", "VH"])
county = ee.Image("projects/YOUR_EE_PROJECT/assets/main_study_s12a_20261021/harris_county_parent_10m_sample").select("b1")
county_mask = county.eq(1)

merit = ee.Image("MERIT/Hydro/v1_0_1")
nasadem = ee.Image("NASA/NASADEM_HGT/001")
slope = ee.Terrain.slope(nasadem.select("elevation"))

s1_col = (ee.ImageCollection("COPERNICUS/S1_GRD")
          .filterBounds(win_geom)
          .filterDate("2017-03-01", "2017-08-24")
          .filter(ee.Filter.eq("instrumentMode", "IW"))
          .filter(ee.Filter.eq("orbitProperties_pass", "DESCENDING"))
          .filter(ee.Filter.eq("relativeOrbitNumber_start", 143))
          .select(["VV", "VH"]))

base_med = s1_col.median()
base_std = s1_col.reduce(ee.Reducer.stdDev())

# Smooth with a fast 30m boxcar/circle focal_mean
post_s = post.focal_mean(25, "circle", "meters")
pre_s = pre.focal_mean(25, "circle", "meters")
base_s = base_med.focal_mean(25, "circle", "meters")

dVV_pre = post_s.select("VV").subtract(pre_s.select("VV"))
dVH_pre = post_s.select("VH").subtract(pre_s.select("VH"))
dVV_base = post_s.select("VV").subtract(base_s.select("VV"))
dVH_base = post_s.select("VH").subtract(base_s.select("VH"))

zVV = dVV_base.divide(base_std.select("VV_stdDev").max(0.75))
zVH = dVH_base.divide(base_std.select("VH_stdDev").max(0.75))

# Permanent water: MERIT wat > 0 OR NASADEM swb > 0 OR (pre and base both water-dark)
perm_water = (merit.select("wat").gt(0)
              .Or(nasadem.select("swb").gt(0))
              .Or(base_s.select("VH").lt(-21.5).And(pre_s.select("VH").lt(-21.5)).And(pre_s.select("VV").lt(-15.0))))

land = county_mask.And(perm_water.Not())

# Test several flood candidate definitions and check their pixel fraction and mean HND
c1 = land.And(post_s.select("VH").lt(-20.5)).And(dVH_base.lt(-3.0)).And(dVH_pre.lt(-2.5))
c2 = land.And(post_s.select("VV").lt(-14.0)).And(dVV_base.lt(-3.0)).And(dVV_pre.lt(-2.5))
c3 = land.And(c1.Or(c2))
c4 = land.And(post_s.select("VH").lt(-19.5)).And(dVH_base.lt(-2.5)).And(dVH_pre.lt(-2.0))
c5 = land.And(zVH.lt(-2.5).And(post_s.select("VH").lt(-19.5)).Or(zVV.lt(-2.5).And(post_s.select("VV").lt(-13.5))))
c_inc = land.And(dVV_base.gt(4.0).And(dVV_pre.gt(4.0)))

hnd = merit.select("hnd")
stack = ee.Image.cat([
    land.rename("land"),
    c1.rename("c1_vh"),
    c2.rename("c2_vv"),
    c3.rename("c3_union"),
    c4.rename("c4_vh_relaxed"),
    c5.rename("c5_zscore"),
    c_inc.rename("c_inc"),
    hnd.updateMask(land).rename("hnd_land"),
    hnd.updateMask(c1).rename("hnd_c1"),
    hnd.updateMask(c2).rename("hnd_c2"),
    hnd.updateMask(c3).rename("hnd_c3"),
    hnd.updateMask(c4).rename("hnd_c4"),
    hnd.updateMask(c5).rename("hnd_c5"),
    hnd.updateMask(c_inc).rename("hnd_cinc")
])

sums = stack.select(["land", "c1_vh", "c2_vv", "c3_union", "c4_vh_relaxed", "c5_zscore", "c_inc"]).reduceRegion(
    reducer=ee.Reducer.sum(),
    geometry=win_geom,
    crs=crs,
    scale=30,
    maxPixels=1e7
)
means = stack.select(["hnd_land", "hnd_c1", "hnd_c2", "hnd_c3", "hnd_c4", "hnd_c5", "hnd_cinc"]).reduceRegion(
    reducer=ee.Reducer.mean(),
    geometry=win_geom,
    crs=crs,
    scale=30,
    maxPixels=1e7
)

print(json.dumps({"sums": sums.getInfo(), "means": means.getInfo()}))
