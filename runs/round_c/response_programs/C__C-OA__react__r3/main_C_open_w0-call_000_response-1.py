import ee, json
from runner_io_open import get_inputs
inputs = get_inputs()
p=ee.Image('COPERNICUS/S1_GRD/S1B_IW_GRDH_1SDV_20170830T122203_20170830T122232_007169_00CA2C_E7BF')
r=ee.Geometry.Rectangle([49850,747460,90810,788420],proj='EPSG:5070',geodesic=False)
print(p.toDictionary(['relativeOrbitNumber_start','orbitProperties_pass','transmitterReceiverPolarisation']).getInfo())
c=ee.ImageCollection('COPERNICUS/S1_GRD').filterBounds(r).filterDate('2017-05-01','2017-08-25').filter(ee.Filter.eq('relativeOrbitNumber_start',p.get('relativeOrbitNumber_start'))).filter(ee.Filter.eq('instrumentMode','IW'))
print(c.aggregate_array('system:index').getInfo())
print(ee.Image('MERIT/Hydro/v1_0_1').bandNames().getInfo())
print(p.select(['VV','VH']).updateMask(inputs['county_mask']).reduceRegion(ee.Reducer.percentile([5,10,20,30,50,70,90]),r,100,maxPixels=1000000).getInfo())