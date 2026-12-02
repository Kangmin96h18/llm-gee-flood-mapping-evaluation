import ee, json
from runner_io_open import get_inputs
inputs=get_inputs()
post=ee.Image('COPERNICUS/S1_GRD/S1B_IW_GRDH_1SDV_20170830T122203_20170830T122232_007169_00CA2C_E7BF')
print(post.toDictionary(['relativeOrbitNumber_start','orbitProperties_pass']).getInfo())
r=ee.Geometry.Rectangle([49850,747460,90810,788420], 'EPSG:5070',False)
print(r.transform('EPSG:4326',100).bounds().coordinates().getInfo())
c=ee.ImageCollection('COPERNICUS/S1_GRD').filterBounds(r).filterDate('2017-06-01','2017-08-25').filter(ee.Filter.eq('relativeOrbitNumber_start',34))
print(c.aggregate_array('system:index').getInfo())