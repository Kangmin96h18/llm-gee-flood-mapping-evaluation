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

pre = ee.Image(pre_id)
post = ee.Image(post_id)
county = ee.Image("projects/YOUR_EE_PROJECT/assets/main_study_s12a_20261021/harris_county_parent_10m_sample").select("b1")
county_mask = county.eq(1)

s1_col = (ee.ImageCollection("COPERNICUS/S1_GRD")
          .filterBounds(win_geom)
          .filterDate("2016-08-01", "2017-08-24")
          .filter(ee.Filter.eq("instrumentMode", "IW"))
          .filter(ee.Filter.eq("orbitProperties_pass", "DESCENDING"))
          .filter(ee.Filter.eq("relativeOrbitNumber_start", post.get("relativeOrbitNumber_start"))))

merit = ee.Image("MERIT/Hydro/v1_0_1")
nasadem = ee.Image("NASA/NASADEM_HGT/001")

stats = post.select(["VV", "VH"]).addBands(pre.select(["VV", "VH"]).rename(["pre_VV", "pre_VH"])).updateMask(county_mask).reduceRegion(
    reducer=ee.Reducer.percentile([1, 5, 10, 25, 50, 75, 90]),
    geometry=win_geom,
    crs=crs,
    crsTransform=transform,
    maxPixels=1e8,
    bestEffort=True
)

info = {
    "post_bands": post.bandNames().getInfo(),
    "post_orbit": post.get("relativeOrbitNumber_start").getInfo(),
    "post_pass": post.get("orbitProperties_pass").getInfo(),
    "s1_col_size": s1_col.size().getInfo(),
    "merit_bands": merit.bandNames().getInfo(),
    "nasadem_bands": nasadem.bandNames().getInfo(),
    "stats": stats.getInfo()
}
print(json.dumps(info))
