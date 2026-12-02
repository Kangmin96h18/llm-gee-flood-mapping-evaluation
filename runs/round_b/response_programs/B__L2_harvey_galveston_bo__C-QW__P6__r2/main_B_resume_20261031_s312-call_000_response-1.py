import ee, time
ee.Initialize(project='YOUR_EE_PROJECT')
crs='EPSG:5070'; tr=[10,0,70330,0,-10,721860]
raw=ee.Image('projects/YOUR_EE_PROJECT/assets/s24_20261027_harvey_galveston_county_10m').select('b1')
county=raw.updateMask(raw.eq(1))
pre=ee.Image('COPERNICUS/S1_GRD/S1B_IW_GRDH_1SDV_20170818T122205_20170818T122235_006994_00C525_B566').select('VV').toDouble().rename('VV')
img=pre.updateMask(county)
red=ee.Reducer.fixedHistogram(-40,10,256,False).unweighted()
rect=ee.Geometry.Rectangle([70330,721860-5120,70330+5120,721860],proj=ee.Projection(crs),geodesic=False)
t=time.time()
a=img.reduceRegion(red,geometry=rect,crs=crs,crsTransform=tr,maxPixels=100000000,tileScale=4,bestEffort=False).getInfo()
t1=time.time()-t
fc=ee.FeatureCollection([ee.Feature(rect,{'id':0})])
t=time.time()
b=img.reduceRegions(collection=fc,reducer=red,crs=crs,crsTransform=tr,tileScale=4).getInfo()
t2=time.time()-t
ha=a['VV']; hb=b['features'][0]['properties']['VV']
print('lenA',len(ha),'lenB',len(hb),'equal',ha==hb,'t_region',round(t1,2),'t_regions',round(t2,2))
print('sum',sum(c for _,c in ha), 'first3', ha[:3], 'last2', ha[-2:])
valid=img.multiply(0).add(1).unmask(0).rename('valid')
t=time.time()
cv=valid.reduceRegions(collection=fc,reducer=ee.Reducer.sum().unweighted(),crs=crs,crsTransform=tr,tileScale=4).getInfo()
print('validprops',cv['features'][0]['properties'],'t',round(time.time()-t,2))
