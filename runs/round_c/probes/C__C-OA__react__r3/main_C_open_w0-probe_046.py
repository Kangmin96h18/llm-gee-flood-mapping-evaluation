import ee, json
r=ee.Geometry.Rectangle([49850,747460,90810,788420],proj='EPSG:5070',geodesic=False)
p=ee.Image('COPERNICUS/S1_GRD/S1B_IW_GRDH_1SDV_20170830T122203_20170830T122232_007169_00CA2C_E7BF').select(['VV','VH'])
c=ee.ImageCollection('COPERNICUS/S1_GRD').filterBounds(r).filterDate('2017-06-01','2017-08-25').filter(ee.Filter.eq('relativeOrbitNumber_start',143)).filter(ee.Filter.eq('instrumentMode','IW')).select(['VV','VH'])
def smooth(i):
 return ee.Image(10).pow(i.divide(10)).focal_mean(25,'circle','meters').log10().multiply(10)
a=smooth(p)
b=smooth(c.median())
d=a.subtract(b)
x=a.rename(['pv','ph']).addBands(b.rename(['bv','bh'])).addBands(d.rename(['dv','dh'])).addBands(ee.Image('MERIT/Hydro/v1_0_1').select('hnd'))
print(a.reduceRegion(ee.Reducer.histogram(60),r,80,maxPixels=1000000).getInfo())
for t in [-18,-16,-14,-12]:
 m=a.select('VV').lt(t)
 print(t,x.updateMask(m).reduceRegion(ee.Reducer.mean(),r,100,maxPixels=1000000).getInfo())
print(d.reduceRegion(ee.Reducer.percentile([1,5,10,20,50,80,90,95,99]),r,100,maxPixels=1000000).getInfo())