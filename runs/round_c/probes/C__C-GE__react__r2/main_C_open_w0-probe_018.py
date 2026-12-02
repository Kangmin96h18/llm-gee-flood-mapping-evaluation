import ee
import json

crs = "EPSG:5070"
transform = [10, 0, 49850, 0, -10, 788420]
width = 4096
height = 4096
# Window bounding box in EPSG:5070:
# x: 49850 to 49850 + 40960 = 90810
# y: 788420 - 40960 = 747460 to 788420
win_geom = ee.Geometry.Rectangle([49850, 747460, 90810, 788420], ee.Projection(crs), False)

pre_id = "COPERNICUS/S1_GRD/S1B_IW_GRDH_1SDV_20170818T122205_20170818T122235_006994_00C525_B566"
post_id = "COPERNICUS/S1_GRD/S1B_IW_GRDH_1SDV_20170830T122203_20170830T122232_007169_00CA2C_E7BF"

post_img = ee.Image(post_id)
pre_img = ee.Image(pre_id)

# Check orbit properties and available pre-event scenes in same relative orbit
orbit = post_img.get('relativeOrbitNumber_start')
pass_dir = post_img.get('orbitProperties_pass')

s1_col = (ee.ImageCollection('COPERNICUS/S1_GRD')
          .filterBounds(win_geom)
          .filterDate('2017-01-01', '2017-08-24')
          .filter(ee.Filter.eq('relativeOrbitNumber_start', orbit))
          .filter(ee.Filter.eq('instrumentMode', 'IW')))

merit = ee.Image('MERIT/Hydro/v1_0_1')
nasadem = ee.Image('NASA/NASADEM_HGT/001')

info = {
    'post_bands': post_img.bandNames().getInfo(),
    'orbit': orbit.getInfo(),
    'pass': pass_dir.getInfo(),
    's1_count': s1_col.size().getInfo(),
    'merit_bands': merit.bandNames().getInfo(),
    'nasadem_bands': nasadem.bandNames().getInfo(),
}
print(json.dumps(info))
