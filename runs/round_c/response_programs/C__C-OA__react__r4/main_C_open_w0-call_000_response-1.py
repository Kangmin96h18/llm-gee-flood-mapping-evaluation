import ee
import json
import runner_io_open
inputs=runner_io_open.get_inputs()
post=ee.Image('COPERNICUS/S1_GRD/S1B_IW_GRDH_1SDV_20170830T122203_20170830T122232_007169_00CA2C_E7BF')
print(post.toDictionary(['relativeOrbitNumber_start','orbitProperties_pass']).getInfo())
roi=ee.Geometry.Rectangle([49850,747460,90810,788420], 'EPSG:5070',False)
c=ee.ImageCollection('COPERNICUS/S1_GRD').filterBounds(roi).filterDate('2017-05-01','2017-08-30T12:23:00Z').filter(ee.Filter.eq('relativeOrbitNumber_start',34))
print(c.aggregate_array('system:index').getInfo())