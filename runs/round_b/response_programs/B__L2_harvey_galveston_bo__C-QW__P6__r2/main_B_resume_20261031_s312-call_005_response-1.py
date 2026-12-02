import ee, json
crs='EPSG:5070'; tr=[10,0,70330,0,-10,721860]
raw=ee.Image('projects/YOUR_EE_PROJECT/assets/s24_20261027_harvey_galveston_county_10m').select('b1')
county=raw.updateMask(raw.eq(1))
pre=ee.Image('COPERNICUS/S1_GRD/S1B_IW_GRDH_1SDV_20170818T122205_20170818T122235_006994_00C525_B566').select('VV').toDouble().rename('VV')
img=pre.updateMask(county)
valid=img.multiply(0).add(1).unmask(0).rename('valid')
red=ee.Reducer.fixedHistogram(-40,10,256,False).unweighted()
sred=ee.Reducer.sum().unweighted()
def rect(i,j,ts=512):
    left=tr[2]+j*ts*tr[0]; top=tr[5]+i*ts*tr[4]
    return ee.Geometry.Rectangle([left,top+ts*tr[4],left+ts*tr[0],top],proj=ee.Projection(crs),geodesic=False)
def args(g):
    return dict(geometry=g,crs=crs,crsTransform=tr,maxPixels=100000000,tileScale=4,bestEffort=False)
d1=valid.reduceRegion(sred,**args(rect(0,0))).getInfo()
d2=img.reduceRegion(red,**args(rect(0,0))).getInfo()
print('K1',list(d1.keys()),'V1',list(d1.values()),flush=True)
print('K2',list(d2.keys()),flush=True)
h=d2.get('VV')
print('Hlen',len(h),'H0',h[0],'Hsum',sum(c for p,c in h),'Hnz',sum(1 for p,c in h if c),flush=True)
hs=[];vs=[]
for i in range(8):
    for j in range(8):
        hs.append(img.reduceRegion(red,**args(rect(i,j))).get('VV'))
        vs.append(valid.reduceRegion(sred,**args(rect(i,j))).get('valid'))
info=ee.List([ee.List(hs),ee.List(vs)]).getInfo()
H=info[0];V=info[1]
print('V',V,flush=True)
print('Hsums',[ (sum(c for p,c in x) if x else 0) for x in H],flush=True)
print('Hlens',sorted(set(len(x) for x in H if x)),'nones',sum(1 for x in H if x is None),flush=True)
print('H0eq',H[0]==h,flush=True)
