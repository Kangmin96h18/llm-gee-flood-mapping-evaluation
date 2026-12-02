import ee
import json

crs = "EPSG:5070"
transform = [10, 0, 49850, 0, -10, 788420]
width = 4096
height = 4096

# Window geometry in EPSG:5070
xmin = 49850
xmax = 49850 + 4096 * 10
ymax = 788420
ymin = 788420 - 4096 * 10

win_geom = ee.Geometry.Rectangle([xmin, ymin, xmax, ymax], ee.Projection(crs), False)

pre_id = "COPERNICUS/S1_GRD/S1B_IW_GRDH_1SDV_20170818T122205_20170818T122235_006994_00C525_B566"
post_id = "COPERNICUS/S1_GRD/S1B_IW_GRDH_1SDV_20170830T122203_20170830T122232_007169_00CA2C_E7BF"

pre = ee.Image(pre_id)
post = ee.Image(post_id)

# Also check S1 collection over this window before 2017-08-30T12:23:00Z
s1_col = (ee.ImageCollection("COPERNICUS/S1_GRD")
          .filterBounds(win_geom)
          .filterDate("2017-01-01", "2017-08-30T12:23:00Z")
          .filter(ee.Filter.eq("instrumentMode", "IW")))

merit = ee.Image("MERIT/Hydro/v1_0_1")
nasadem = ee.Image("NASA/NASADEM_HGT/001")

info = {
    "pre_bands": pre.bandNames().getInfo(),
    "post_bands": post.bandNames().getInfo(),
    "s1_count": s1_col.size().getInfo(),
    "merit_bands": merit.bandNames().getInfo(),
    "nasadem_bands": nasadem.bandNames().getInfo(),
    "post_props": {
        "orbitProperties_pass": post.get("orbitProperties_pass").getInfo(),
        "relativeOrbitNumber_start": post.get("relativeOrbitNumber_start").getInfo(),
    }
}
print(json.dumps(info))
