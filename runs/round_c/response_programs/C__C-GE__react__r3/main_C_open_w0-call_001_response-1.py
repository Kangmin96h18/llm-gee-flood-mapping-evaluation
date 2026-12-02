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
          .filterDate("2016-09-01", "2017-08-25T00:00:00Z")
          .filter(ee.Filter.eq("instrumentMode", "IW"))
          .filter(ee.Filter.eq("orbitProperties_pass", "DESCENDING"))
          .filter(ee.Filter.eq("relativeOrbitNumber_start", 143))
          .filter(ee.Filter.listContains("transmitterReceiverPolarisation", "VV"))
          .filter(ee.Filter.listContains("transmitterReceiverPolarisation", "VH")))

pre_id = "COPERNICUS/S1_GRD/S1B_IW_GRDH_1SDV_20170818T122205_20170818T122235_006994_00C525_B566"
post_id = "COPERNICUS/S1_GRD/S1B_IW_GRDH_1SDV_20170830T122203_20170830T122232_007169_00CA2C_E7BF"
pre = ee.Image(pre_id).select(["VV", "VH"])
post = ee.Image(post_id).select(["VV", "VH"])

ref_med = s1_orb.select(["VV", "VH"]).median()
ref_p10 = s1_orb.select(["VV", "VH"]).reduce(ee.Reducer.percentile([10]))

diff_pre = post.subtract(pre).rename(["dVV_pre", "dVH_pre"])
diff_med = post.subtract(ref_med).rename(["dVV_med", "dVH_med"])

merit = ee.Image("MERIT/Hydro/v1_0_1").select(["wat", "hnd", "wth"])
nasadem = ee.Image("NASA/NASADEM_HGT/001").select(["elevation", "swb"])
slope = ee.Terrain.slope(nasadem.select("elevation"))

stack = ee.Image.cat([
    post.rename(["post_VV", "post_VH"]),
    pre.rename(["pre_VV", "pre_VH"]),
    ref_med.rename(["med_VV", "med_VH"]),
    diff_pre,
    diff_med,
    merit,
    nasadem,
    slope.rename("slope")
]).updateMask(county_mask)

stats = stack.reduceRegion(
    reducer=ee.Reducer.percentile([1, 2, 5, 10, 25, 50, 75, 90, 95, 98, 99]),
    geometry=win_geom,
    crs=crs,
    scale=30,
    maxPixels=1e8
).getInfo()

print(json.dumps({
    "s1_orb_count": s1_orb.size().getInfo(),
    "s1_orb_ids": s1_orb.aggregate_array("system:index").getInfo(),
    "stats": stats
}))
