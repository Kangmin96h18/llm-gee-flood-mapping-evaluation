import ee, json
crs='EPSG:5070'; tr=[10,0,49850,0,-10,788420]
county = ee.Image('projects/YOUR_EE_PROJECT/assets/main_study_s12a_20261021/harris_county_parent_10m_sample').select('b1')
vv = ee.Image('COPERNICUS/S1_GRD/S1B_IW_GRDH_1SDV_20170818T122205_20170818T122235_006994_00C525_B566').select('VV')
img = vv.updateMask(county)
def rect(i,j,size=512):
    a,b,c,d,e,f = tr
    x0=a*j+b*i+c; y0=d*j+e*i+f; x1=a*(j+size)+b*(i+size)+c; y1=d*(j+size)+e*(i+size)+f
    return ee.Geometry.Rectangle([[min(x0,x1),min(y0,y1)],[max(x0,x1),max(y0,y1)]], proj=ee.Projection(crs), geodesic=False)
kw=dict(crs=crs, crsTransform=tr, maxPixels=100000000, tileScale=4, bestEffort=False)
h=ee.Reducer.fixedHistogram(-40,10,256,False).unweighted(); c=ee.Reducer.count()
hd={}; cd={}
for i in range(8):
    for j in range(8):
        r=rect(i,j); t=str(i*8+j)
        hd[t]=img.reduceRegion(h,r,**kw); cd[t]=img.reduceRegion(c,r,**kw)
hi=ee.Dictionary(hd).getInfo(); ci=ee.Dictionary(cd).getInfo()
nz=0; tot=0
for t in sorted(hi):
    hv=hi[t]; cv=ci[t]
    arr = hv.get('VV') if isinstance(hv,dict) else None
    cnt = cv.get('VV') if isinstance(cv,dict) else None
    if arr: nz+=1; tot+=cnt or 0
    print(t, isinstance(arr,list), len(arr) if isinstance(arr,list) else arr, cnt)
print('nonempty', nz, 'total', tot)
