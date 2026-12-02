import ee, json
reg=ee.Geometry.Rectangle([49850,747460,90810,788420], 'EPSG:5070',False)
post=ee.Image('COPERNICUS/S1_GRD/S1B_IW_GRDH_1SDV_20170830T122203_20170830T122232_007169_00CA2C_E7BF').select(['VV','VH'])
pre=ee.ImageCollection('COPERNICUS/S1_GRD').filterBounds(reg).filterDate('2017-06-01','2017-08-25').filter(ee.Filter.eq('relativeOrbitNumber_start',143)).select(['VV','VH']).median()
smooth=lambda i: ee.Image(10).pow(i.divide(10)).focal_mean(25,'circle','meters').log10().multiply(10)
p=smooth(post); b=smooth(pre)
h=ee.Image('MERIT/Hydro/v1_0_1').select('hnd')
img=p.rename(['postVV','postVH']).addBands(b.rename(['preVV','preVH'])).addBands(p.subtract(b).rename(['diffVV','diffVH'])).addBands(h)
print(img.reduceRegion(ee.Reducer.percentile([1,5,10,25,50,75,90,95,99]),reg,80,maxPixels=1e7).getInfo())
for lim in [2,5,10]:
 print(lim,img.updateMask(h.lt(lim)).reduceRegion(ee.Reducer.percentile([5,25,50,75,95]),reg,100,maxPixels=1e7).getInfo())