import ee, json
from runner_io_open import get_inputs
inputs=get_inputs()
pre=ee.Image('COPERNICUS/S1_GRD/S1B_IW_GRDH_1SDV_20170818T122205_20170818T122235_006994_00C525_B566')
post=ee.Image('COPERNICUS/S1_GRD/S1B_IW_GRDH_1SDV_20170830T122203_20170830T122232_007169_00CA2C_E7BF')
r=ee.Geometry.Rectangle([49850,747460,90810,788420], 'EPSG:5070',False)
print(post.toDictionary(['relativeOrbitNumber_start','orbitProperties_pass','system:time_start']).getInfo())
print(r.transform('EPSG:4326',100).coordinates().getInfo())
c=ee.ImageCollection('COPERNICUS/S1_GRD').filterBounds(r).filterDate('2017-05-01','2017-08-25').filter(ee.Filter.eq('relativeOrbitNumber_start',post.get('relativeOrbitNumber_start'))).filter(ee.Filter.eq('orbitProperties_pass',post.get('orbitProperties_pass')))
print(c.aggregate_array('system:index').getInfo())
print(post.select(['VV','VH']).addBands(pre.select(['VV','VH']).rename(['preVV','preVH'])).updateMask(inputs['county_mask']).reduceRegion(ee.Reducer.percentile([2,5,10,20,50,80,90,95,98]),r,100,maxPixels=1000000).getInfo())