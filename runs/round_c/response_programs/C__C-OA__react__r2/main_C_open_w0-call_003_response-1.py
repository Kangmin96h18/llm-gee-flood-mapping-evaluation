import ee, json
reg=ee.Geometry.Rectangle([49850,747460,90810,788420], 'EPSG:5070',False)
smooth=lambda i: ee.Image(10).pow(i.divide(10)).focal_mean(25,'circle','meters').log10().multiply(10)
p=smooth(ee.Image('COPERNICUS/S1_GRD/S1B_IW_GRDH_1SDV_20170830T122203_20170830T122232_007169_00CA2C_E7BF').select(['VV','VH']))
b=smooth(ee.ImageCollection('COPERNICUS/S1_GRD').filterBounds(reg).filterDate('2017-06-01','2017-08-25').filter(ee.Filter.eq('relativeOrbitNumber_start',143)).select(['VV','VH']).median())
v=p.select('VV'); h=p.select('VH'); dv=v.subtract(b.select('VV')); dh=h.subtract(b.select('VH'))
hand=ee.Image('MERIT/Hydro/v1_0_1').select('hnd'); upa=ee.Image('MERIT/Hydro/v1_0_1').select('upa')
water=b.select('VH').lt(-21).Or(b.select('VV').lt(-16))
img=p.rename(['postVV','postVH']).addBands(b.rename(['preVV','preVH'])).addBands(dv.rename('dv')).addBands(dh.rename('dh')).addBands(hand).addBands(upa)
conds={'newdark':h.lt(-21).And(dh.lt(-2)).And(water.Not()),'drop':dh.lt(-3).And(water.Not()),'bright':dv.gt(2.5).And(dv.subtract(dh).gt(2)).And(water.Not()),'doubled':dv.subtract(dh).gt(3).And(water.Not())}
for key, mask in conds.items():
 print(key,img.updateMask(mask).reduceRegion(ee.Reducer.percentile([10,50,90]),reg,80,maxPixels=1e7).getInfo())
 print('fraction',mask.reduceRegion(ee.Reducer.mean(),reg,80,maxPixels=1e7).getInfo())