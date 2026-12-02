import ee, json
crs='EPSG:5070'; tr=[10,0,49850,0,-10,788420]
county = ee.Image('projects/YOUR_EE_PROJECT/assets/main_study_s12a_20261021/harris_county_parent_10m_sample').select('b1')
print('county bands', county.bandNames().getInfo())
vv = ee.Image('COPERNICUS/S1_GRD/S1B_IW_GRDH_1SDV_20170818T122205_20170818T122235_006994_00C525_B566').select('VV')
img = vv.updateMask(county)
hist_red = ee.Reducer.fixedHistogram(-40.0,10.0,256,False).unweighted()
cnt_red = ee.Reducer.count()
def rect(i,j,size=512):
    a,b,c,d,e,f = tr
    x0=a*j+b*i+c; y0=d*j+e*i+f; x1=a*(j+size)+b*(i+size)+c; y1=d*(j+size)+e*(i+size)+f
    return ee.Geometry.Rectangle([[min(x0,x1),min(y0,y1)],[max(x0,x1),max(y0,y1)]], proj=ee.Projection(crs), geodesic=False)
hd={}; cd={}
for i in [0,1,8]:
    for j in [0,1]:
        tid=str(i*8+j); r=rect(i,j)
        hd[tid]=img.reduceRegion(hist_red, r, crs=crs, crsTransform=tr, maxPixels=100000000, tileScale=4, bestEffort=False)
        cd[tid]=img.reduceRegion(cnt_red, r, crs=crs, crsTransform=tr, maxPixels=100000000, tileScale=4, bestEffort=False)
h=ee.Dictionary(hd).getInfo(); c=ee.Dictionary(cd).getInfo()
for k in sorted(h):
    hv=h[k]; print(k, isinstance(hv,dict), list(hv.keys()) if isinstance(hv,dict) else hv, c[k])
    if isinstance(hv,dict) and hv.get('VV'):
        arr=hv['VV']; print('  len', len(arr), 'sum', sum(x[1] for x in arr), 'first', arr[0], 'edges', arr[0][0], arr[127][0], arr[255][0])
