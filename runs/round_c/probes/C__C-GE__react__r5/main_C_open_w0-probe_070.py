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

# Check same orbit pre-event scenes in 2017 before Aug 25 (Hurricane Harvey landfall)
s1_pre_col = (ee.ImageCollection("COPERNICUS/S1_GRD")
              .filterBounds(win_geom)
              .filterDate("2017-01-01", "2017-08-24T00:00:00Z")
              .filter(ee.Filter.eq("instrumentMode", "IW"))
              .filter(ee.Filter.eq("relativeOrbitNumber_start", 143)))

merit = ee.Image("MERIT/Hydro/v1_0_1").select(["wat", "hnd"])
nasadem = ee.Image("NASA/NASADEM_HGT/001").select(["elevation", "swb"])
slope = ee.Terrain.slope(nasadem.select("elevation"))

# Check coverage of pre and post in the window inside county
diff = post.subtract(pre).rename(["dVV", "dVH"])
stack = ee.Image.cat([pre.rename(["pre_VV", "pre_VH"]), post.rename(["post_VV", "post_VH"]), diff, merit, nasadem, slope]).updateMask(county)

stats = stack.reduceRegion(
    reducer=ee.Reducer.percentile([1, 2, 5, 10, 25, 50, 75, 90, 95, 99]).combine(ee.Reducer.count(), sharedInputs=True),
    geometry=win_geom,
    crs=crs,
    scale=30,
    maxPixels=1e8
).getInfo()

print(json.dumps({
    "s1_pre_orbit143_count": s1_pre_col.size().getInfo(),
    "s1_pre_ids": s1_pre_col.aggregate_array("system:index").getInfo(),
    "stats": stats
}))
