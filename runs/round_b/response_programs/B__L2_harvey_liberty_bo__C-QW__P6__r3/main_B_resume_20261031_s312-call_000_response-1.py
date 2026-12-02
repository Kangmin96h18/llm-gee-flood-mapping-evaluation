import ee, json, time
t0=time.time()
ee.Initialize(project='YOUR_EE_PROJECT')
crs='EPSG:5070'; tr=[10,0,95930,0,-10,829380]
craw=ee.Image('projects/YOUR_EE_PROJECT/assets/s24_20261027_harvey_liberty_county_10m').select('b1')
county=craw.updateMask(craw.eq(1))
pre=ee.Image('COPERNICUS/S1_GRD/S1B_IW_GRDH_1SDV_20170818T122205_20170818T122235_006994_00C525_B566').select('VV')
vvc=pre.updateMask(county)
def rect(i,j,ts=512):
    x0=tr[2]+10*(ts*j); x1=x0+10*ts
    y0=tr[5]-10*(ts*i); y1=y0-10*ts
    return ee.Geometry.Rectangle([x0,y1,x1,y0],proj=ee.Projection(crs),geodesic=False)
def args(g): return {'geometry':g,'crs':crs,'crsTransform':tr,'maxPixels':100000000,'tileScale':4,'bestEffort':False}
hist=ee.Reducer.fixedHistogram(-40,10,256,False).unweighted()
cnt=ee.Reducer.count().unweighted()
sel=[(0,0),(0,7),(4,4),(7,0)]
hs=ee.List([vvc.reduceRegion(reducer=hist,**args(rect(i,j))) for i,j in sel]).getInfo()
cs=ee.List([vvc.reduceRegion(reducer=cnt,**args(rect(i,j))) for i,j in sel]).getInfo()
summ=[]
for h,c in zip(hs,cs):
    hh = h.get('VV') if isinstance(h,dict) else None
    summ.append({'hkeys': (list(h.keys()) if isinstance(h,dict) else str(h)),
                 'hist_none': hh is None, 'hist_len': (len(hh) if hh else 0),
                 'first': (hh[0] if hh else None), 'last': (hh[-1] if hh else None),
                 'histsum': (sum(p[1] for p in hh) if hh else 0),
                 'count': c})
print(json.dumps({'secs':round(time.time()-t0,1),'res':summ})[:3000])