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

# Same platform S1B orbit 143 pre-scenes in 2017
s1_base = (ee.ImageCollection("COPERNICUS/S1_GRD")
           .filterBounds(win_geom)
           .filterDate("2016-09-01", "2017-08-24")
           .filter(ee.Filter.eq("instrumentMode", "IW"))
           .filter(ee.Filter.eq("relativeOrbitNumber_start", 143))
           .select(["VV", "VH"]))

# Spatial filtering (focal mean or median 3x3 / 30m)
def smooth(img):
    return img.focal_mean(25, "circle", "meters")

post_raw = ee.Image(post_id).select(["VV", "VH"])
pre_raw = ee.Image(pre_id).select(["VV", "VH"])
base_med = s1_base.median()
base_mean = s1_base.mean()
base_std = s1_base.reduce(ee.Reducer.stdDev()).max(0.75)

post_s = smooth(post_raw)
pre_s = smooth(pre_raw)
base_s = smooth(base_med)

merit = ee.Image("MERIT/Hydro/v1_0_1")
nasadem = ee.Image("NASA/NASADEM_HGT/001")
hnd = merit.select("hnd")
wat = merit.select("wat")
swb = nasadem.select("swb")

# Permanent water candidates
perm_wat_merit = wat.gt(0)
perm_wat_swb = swb.gt(0)
perm_wat_sar = base_s.select("VH").lt(-21.5).And(base_s.select("VV").lt(-14.5))
perm_wat_union = perm_wat_merit.Or(perm_wat_swb).Or(perm_wat_sar)

# Land pixels (non-permanent water)
land = county_mask.And(perm_wat_union.Not())

dVV_med = post_s.select("VV").subtract(base_s.select("VV"))
dVH_med = post_s.select("VH").subtract(base_s.select("VH"))
dVV_pre = post_s.select("VV").subtract(pre_s.select("VV"))
dVH_pre = post_s.select("VH").subtract(pre_s.select("VH"))

zVV = post_s.select("VV").subtract(smooth(base_mean.select("VV"))).divide(smooth(base_std.select("VV")))
zVH = post_s.select("VH").subtract(smooth(base_mean.select("VH"))).divide(smooth(base_std.select("VH")))

# Check fractions of land pixels under various candidate criteria
cands = ee.Image.cat([
    perm_wat_merit.rename("pw_merit"),
    perm_wat_swb.rename("pw_swb"),
    perm_wat_sar.rename("pw_sar"),
    perm_wat_union.rename("pw_union"),
    # Open water flood candidates on land
    post_s.select("VH").lt(-21.0).And(dVH_med.lt(-2.5)).And(land).rename("ow_vh21_d25"),
    post_s.select("VH").lt(-20.5).And(dVH_med.lt(-2.0)).And(land).rename("ow_vh205_d20"),
    post_s.select("VV").lt(-14.0).And(dVV_med.lt(-2.5)).And(land).rename("ow_vv14_d25"),
    dVH_med.lt(-3.0).And(post_s.select("VH").lt(-19.0)).And(land).rename("ow_dvh3_vh19"),
    dVH_pre.lt(-3.5).And(post_s.select("VH").lt(-19.5)).And(land).rename("ow_dvhpre35_vh195"),
    zVH.lt(-2.0).And(post_s.select("VH").lt(-19.5)).And(land).rename("ow_zvh2_vh195"),
    zVV.lt(-2.0).And(post_s.select("VV").lt(-13.5)).And(land).rename("ow_zvv2_vv135"),
    # Double bounce / strong increase in low-HAND areas?
    dVV_med.gt(4.5).And(hnd.lt(3.0)).And(land).rename("db_dvv45_hnd3"),
])

means = cands.updateMask(county_mask).reduceRegion(
    reducer=ee.Reducer.mean(),
    geometry=win_geom,
    crs=crs,
    scale=20,
    maxPixels=1e8
).getInfo()

# Also check mean HAND for each candidate
hnd_means = {}
for k in ["ow_vh21_d25", "ow_vv14_d25", "ow_dvh3_vh19", "ow_zvh2_vh195", "db_dvv45_hnd3"]:
    hnd_means[k] = hnd.updateMask(cands.select(k)).reduceRegion(
        reducer=ee.Reducer.mean(),
        geometry=win_geom,
        crs=crs,
        scale=30,
        maxPixels=1e8
    ).getInfo().get("hnd")

print(json.dumps({"fractions": means, "mean_hnd": hnd_means}))
