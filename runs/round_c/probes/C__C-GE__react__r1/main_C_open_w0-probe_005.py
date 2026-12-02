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
           .filterDate("2017-03-01", "2017-08-24")
           .filter(ee.Filter.eq("instrumentMode", "IW"))
           .filter(ee.Filter.eq("relativeOrbitNumber_start", 143))
           .select(["VV", "VH"]))

def smooth(img):
    return img.focal_mean(20, "circle", "meters")

post_s = smooth(ee.Image(post_id).select(["VV", "VH"]))
pre_s = smooth(ee.Image(pre_id).select(["VV", "VH"]))
base_s = smooth(s1_base.median())
base_p10 = smooth(s1_base.reduce(ee.Reducer.percentile([15])).rename(["VV", "VH"]))

merit = ee.Image("MERIT/Hydro/v1_0_1")
nasadem = ee.Image("NASA/NASADEM_HGT/001")
hnd = merit.select("hnd")
wat = merit.select("wat")
swb = nasadem.select("swb")
slope = ee.Terrain.slope(nasadem.select("elevation"))

perm_wat_merit = wat.gt(0)
perm_wat_swb = swb.gt(0)
# Persistent water in SAR: median VH < -21.0 or (VH < -20.0 and VV < -14.0)
perm_wat_sar = base_s.select("VH").lt(-21.2).Or(base_s.select("VH").lt(-20.2).And(base_s.select("VV").lt(-14.2)))
perm_wat_pre = pre_s.select("VH").lt(-21.8).And(pre_s.select("VV").lt(-14.8))
perm_wat = perm_wat_merit.Or(perm_wat_swb).Or(perm_wat_sar).Or(perm_wat_pre)

land = county_mask.And(perm_wat.Not())

dVV_med = post_s.select("VV").subtract(base_s.select("VV"))
dVH_med = post_s.select("VH").subtract(base_s.select("VH"))
dVV_pre = post_s.select("VV").subtract(pre_s.select("VV"))
dVH_pre = post_s.select("VH").subtract(pre_s.select("VH"))

c1 = post_s.select("VH").lt(-21.0).And(dVH_med.lt(-2.5)).And(land)
c2 = post_s.select("VH").lt(-20.2).And(dVH_med.lt(-3.0)).And(dVH_pre.lt(-2.5)).And(land)
c3 = post_s.select("VV").lt(-14.0).And(dVV_med.lt(-2.5)).And(dVV_pre.lt(-2.0)).And(land)
c4 = dVH_med.lt(-3.5).And(dVH_pre.lt(-3.0)).And(post_s.select("VH").lt(-18.8)).And(land)
c5 = dVV_med.lt(-3.5).And(dVV_pre.lt(-3.0)).And(post_s.select("VV").lt(-12.5)).And(land)
comb = c1.Or(c2).Or(c3).Or(c4).Or(c5).And(hnd.lt(12)).And(slope.lt(5))

stack = ee.Image.cat([
    perm_wat_merit.rename("pw_merit"),
    perm_wat_swb.rename("pw_swb"),
    perm_wat_sar.rename("pw_sar"),
    perm_wat.rename("pw_all"),
    c1.rename("c1"),
    c2.rename("c2"),
    c3.rename("c3"),
    c4.rename("c4"),
    c5.rename("c5"),
    comb.rename("comb"),
]).updateMask(county_mask)

res = stack.reduceRegion(
    reducer=ee.Reducer.mean(),
    geometry=win_geom,
    crs=crs,
    scale=30,
    maxPixels=1e8
).getInfo()
print(json.dumps(res))
