import ee, json

crs = "EPSG:5070"
xmin = 49850
xmax = 49850 + 4096 * 10
ymax = 788420
ymin = 788420 - 4096 * 10
win_geom = ee.Geometry.Rectangle([xmin, ymin, xmax, ymax], ee.Projection(crs), False)

county = ee.Image("projects/YOUR_EE_PROJECT/assets/main_study_s12a_20261021/harris_county_parent_10m_sample").select("b1")
county_mask = county.eq(1)

s1_recent = (ee.ImageCollection("COPERNICUS/S1_GRD")
             .filterBounds(win_geom)
             .filterDate("2017-05-01", "2017-08-24T00:00:00Z")
             .filter(ee.Filter.eq("instrumentMode", "IW"))
             .filter(ee.Filter.eq("orbitProperties_pass", "DESCENDING"))
             .filter(ee.Filter.eq("relativeOrbitNumber_start", 143))
             .select(["VV", "VH"]))

pre_id = "COPERNICUS/S1_GRD/S1B_IW_GRDH_1SDV_20170818T122205_20170818T122235_006994_00C525_B566"
post_id = "COPERNICUS/S1_GRD/S1B_IW_GRDH_1SDV_20170830T122203_20170830T122232_007169_00CA2C_E7BF"
pre = ee.Image(pre_id).select(["VV", "VH"])
post = ee.Image(post_id).select(["VV", "VH"])

ref_med = s1_recent.median()
post_s = post.focal_mean(1.5, "circle", "pixels")
pre_s = pre.focal_mean(1.5, "circle", "pixels")
med_s = ref_med.focal_mean(1.5, "circle", "pixels")

merit = ee.Image("MERIT/Hydro/v1_0_1")
nasadem = ee.Image("NASA/NASADEM_HGT/001")

# Check where merit_wat > 0 or swb > 0 has bright pre-event SAR (i.e. 90m water mask bleeding onto 10m dry bank)
hydro_wat = merit.select("wat").gt(0).Or(nasadem.select("swb").gt(0))
clearly_dry_pre = med_s.select("VH").gt(-18.5).And(pre_s.select("VH").gt(-18.5)).And(
    med_s.select("VV").gt(-12.5)
).And(pre_s.select("VV").gt(-12.5))

# Refined permanent water:
# Either (hydro_wat AND NOT clearly_dry_pre) OR (SAR pre-event water in med_s or pre_s)
sar_pre_wat = (med_s.select("VH").lt(-20.8).And(pre_s.select("VH").lt(-20.5))).Or(
    med_s.select("VV").lt(-15.0).And(pre_s.select("VV").lt(-15.0))
).Or(
    hydro_wat.And(clearly_dry_pre.Not())
)

dVH_pre = post_s.select("VH").subtract(pre_s.select("VH"))
dVH_med = post_s.select("VH").subtract(med_s.select("VH"))
dVV_pre = post_s.select("VV").subtract(pre_s.select("VV"))
dVV_med = post_s.select("VV").subtract(med_s.select("VV"))

# Compare flood fractions under different thresholds
f_strict = sar_pre_wat.Not().And(
    post_s.select("VH").lt(-19.5).And(dVH_med.lt(-2.8)).And(dVH_pre.lt(-2.8)).Or(
        post_s.select("VV").lt(-13.0).And(dVV_med.lt(-2.5)).And(dVV_pre.lt(-2.5))
    )
)
f_balanced = sar_pre_wat.Not().And(
    post_s.select("VH").lt(-19.0).And(dVH_med.lt(-2.4).Or(dVH_pre.lt(-2.7))).Or(
        post_s.select("VV").lt(-12.6).And(dVV_med.lt(-2.1).Or(dVV_pre.lt(-2.4)))
    ).Or(
        dVH_med.lt(-3.2).And(dVH_pre.lt(-3.2)).And(post_s.select("VH").lt(-18.0))
    ).Or(
        dVH_med.lt(-2.0).And(dVV_med.lt(-1.8)).And(post_s.select("VH").lt(-18.3)).And(post_s.select("VV").lt(-11.8))
    )
)

res = ee.Image.cat([
    hydro_wat.rename("hydro_wat"),
    sar_pre_wat.rename("sar_pre_wat"),
    f_strict.rename("f_strict"),
    f_balanced.rename("f_balanced")
]).updateMask(county_mask).reduceRegion(
    reducer=ee.Reducer.mean(),
    geometry=win_geom,
    crs=crs,
    scale=20,
    maxPixels=1e8
).getInfo()

print(json.dumps({
    "s1_recent_count": s1_recent.size().getInfo(),
    "res": res
}))
