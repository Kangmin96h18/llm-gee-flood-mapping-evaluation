import ee
r=ee.Geometry.Rectangle([49850,747460,90810,788420], 'EPSG:5070',False)
c=ee.ImageCollection('COPERNICUS/S1_GRD').filterBounds(r).filterDate('2017-06-01','2017-08-25').filter(ee.Filter.eq('relativeOrbitNumber_start',143)).filter(ee.Filter.eq('instrumentMode','IW'))
post=ee.Image('COPERNICUS/S1_GRD/S1B_IW_GRDH_1SDV_20170830T122203_20170830T122232_007169_00CA2C_E7BF').select(['VV','VH']).focal_median(20,'circle','meters')
pre=c.select(['VV','VH']).median().setDefaultProjection(post.projection()).focal_median(20,'circle','meters')
a=post.rename(['postVV','postVH']).addBands(pre.rename(['preVV','preVH'])).addBands(post.subtract(pre).rename(['dVV','dVH'])).addBands(ee.Image('MERIT/Hydro/v1_0_1').select('hnd'))
print(a.reduceRegion(ee.Reducer.percentile([1,5,10,20,40,50,60,80,90,95,99]),r,100,crs='EPSG:5070',maxPixels=2000000).getInfo())