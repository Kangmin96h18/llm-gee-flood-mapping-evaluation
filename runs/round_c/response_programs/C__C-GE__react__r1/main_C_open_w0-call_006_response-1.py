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

s1_base = (ee.ImageCollection("COPERNICUS/S1_GRD")
           .filterBounds(win_geom)
           .filterDate("2017-01-01", "2017-08-24")
           .filter(ee.Filter.eq("instrumentMode", "IW"))
           .filter(ee.Filter.eq("relativeOrbitNumber_start", 143))
           .select(["VV", "VH"]))

def smooth(img):
    return img.focal_mean(20, "circle", "meters")

post_s = smooth(ee.Image(post_id).select(["VV", "VH"]))
pre_s = smooth(ee.Image(pre_id).select(["VV", "VH"]))
base_s = smooth(s1_base.median())
base_std = smooth(s1_base.reduce(ee.Reducer.stdDev()).rename(["VV", "VH"])).max(0.8)

merit = ee.Image("MERIT/Hydro/v1_0_1")
nasadem = ee.Image("NASA/NASADEM_HGT/001")
hnd = merit.select("hnd")
wat = merit.select("wat")
swb = nasadem.select("swb")
slope = ee.Terrain.slope(nasadem.select("elevation"))

# Check how much of MERIT wat>0 has high pre-event backscatter
merit_dry_bank = wat.gt(0).And(base_s.select("VH").gt(-18.5)).And(pre_s.select("VH").gt(-18.5)).And(base_s.select("VV").gt(-12.0))

# Refined permanent water mask:
# 1. Pre-event SAR persistent low backscatter (water or permanent smooth dark surface)
pw_sar = (base_s.select("VH").lt(-21.0)
          .Or(base_s.select("VV").lt(-14.8))
          .Or(base_s.select("VH").lt(-20.0).And(base_s.select("VV").lt(-13.8)))
          .Or(pre_s.select("VH").lt(-21.5).And(pre_s.select("VV").lt(-14.5))))
# 2. Hydro/DEM water mask except where 10m SAR clearly shows dry vegetated/built bank
pw_hydro = wat.gt(0).Or(swb.gt(0)).And(merit_dry_bank.Not())
perm_wat = pw_sar.Or(pw_hydro)

land = county_mask.And(perm_wat.Not())

dVV_med = post_s.select("VV").subtract(base_s.select("VV"))
dVH_med = post_s.select("VH").subtract(base_s.select("VH"))
dVV_pre = post_s.select("VV").subtract(pre_s.select("VV"))
dVH_pre = post_s.select("VH").subtract(pre_s.select("VH"))
zVV = dVV_med.divide(base_std.select("VV"))
zVH = dVH_med.divide(base_std.select("VH"))

# Flood evidence tiers
# Tier 1: Strong dark open water in post scene on previously non-water land
f_dark_vh = post_s.select("VH").lt(-20.8).And(dVH_med.lt(-2.5)).And(dVH_pre.lt(-2.0))
f_dark_vv = post_s.select("VV").lt(-14.0).And(dVV_med.lt(-2.5)).And(dVV_pre.lt(-2.0))
f_dark_both = post_s.select("VH").lt(-20.0).And(post_s.select("VV").lt(-13.2)).And(dVH_med.lt(-2.2)).And(dVV_med.lt(-2.0))

# Tier 2: Strong backscatter drop (both vs baseline median and pre-scene, plus z-score) leading to moderately low post backscatter
f_drop_vh = dVH_med.lt(-3.5).And(dVH_pre.lt(-3.0)).And(zVH.lt(-2.0)).And(post_s.select("VH").lt(-18.8))
f_drop_vv = dVV_med.lt(-3.5).And(dVV_pre.lt(-3.0)).And(zVV.lt(-2.0)).And(post_s.select("VV").lt(-12.5))

# Terrain plausibility
terrain_ok = hnd.lt(10.0).And(slope.lt(5.0))

raw_flood = (f_dark_vh.Or(f_dark_vv).Or(f_dark_both).Or(f_drop_vh).Or(f_drop_vv)).And(land).And(terrain_ok)

# Morphological cleanup: majority filter / focal mode or opening-closing
clean_flood = raw_flood.focal_mode(15, "circle", "meters").And(land).And(terrain_ok)

stack = ee.Image.cat([
    perm_wat.rename("perm_wat"),
    merit_dry_bank.rename("merit_dry_bank"),
    f_dark_vh.And(land).rename("f_dark_vh"),
    f_dark_vv.And(land).rename("f_dark_vv"),
    f_dark_both.And(land).rename("f_dark_both"),
    f_drop_vh.And(land).rename("f_drop_vh"),
    f_drop_vv.And(land).rename("f_drop_vv"),
    raw_flood.rename("raw_flood"),
    clean_flood.rename("clean_flood"),
]).updateMask(county_mask)

res = stack.reduceRegion(
    reducer=ee.Reducer.mean(),
    geometry=win_geom,
    crs=crs,
    scale=30,
    maxPixels=1e8
).getInfo()
print(json.dumps(res))
