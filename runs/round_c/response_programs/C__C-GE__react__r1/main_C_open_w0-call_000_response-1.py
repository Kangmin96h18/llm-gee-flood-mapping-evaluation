import ee, json

crs = "EPSG:5070"
transform = [10, 0, 49850, 0, -10, 788420]
width = 4096
height = 4096

# Bounding box in EPSG:5070
xmin = 49850
xmax = 49850 + 4096 * 10
ymax = 788420
ymin = 788420 - 4096 * 10

win_geom = ee.Geometry.Rectangle([xmin, ymin, xmax, ymax], ee.Projection(crs), False)

pre_id = "COPERNICUS/S1_GRD/S1B_IW_GRDH_1SDV_20170818T122205_20170818T122235_006994_00C525_B566"
post_id = "COPERNICUS/S1_GRD/S1B_IW_GRDH_1SDV_20170830T122203_20170830T122232_007169_00CA2C_E7BF"

pre = ee.Image(pre_id)
post = ee.Image(post_id)

# Also check pre-event S1 collection with same orbit/mode
s1_col = (ee.ImageCollection("COPERNICUS/S1_GRD")
          .filterBounds(win_geom)
          .filterDate("2016-08-01", "2017-08-24")
          .filter(ee.Filter.eq("instrumentMode", "IW"))
          .filter(ee.Filter.listContains("transmitterReceiverPolarisation", "VV"))
          .filter(ee.Filter.listContains("transmitterReceiverPolarisation", "VH")))

merit = ee.Image("MERIT/Hydro/v1_0_1")
nasadem = ee.Image("NASA/NASADEM_HGT/001")

info = {
    "post_props": post.toDictionary(["relativeOrbitNumber_start", "orbitProperties_pass", "instrumentMode", "transmitterReceiverPolarisation"]).getInfo(),
    "s1_count": s1_col.size().getInfo(),
    "merit_bands": merit.bandNames().getInfo(),
    "nasadem_bands": nasadem.bandNames().getInfo(),
}
print(json.dumps(info))
