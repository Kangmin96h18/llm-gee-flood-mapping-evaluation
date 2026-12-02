import ee, json
crs='EPSG:5070'; tr=[10,0,70330,0,-10,721860]
raw=ee.Image('projects/YOUR_EE_PROJECT/assets/s24_20261027_harvey_galveston_county_10m').select('b1')
county=raw.updateMask(raw.eq(1))
pre=ee.Image('COPERNICUS/S1_GRD/S1B_IW_GRDH_1SDV_20170818T122205_20170818T122235_006994_00C525_B566').select('VV').toDouble().rename('VV')
img=pre.updateMask(county)
red=ee.Reducer.fixedHistogram(-40,10,256,False).unweighted()
def rect(i,j,ts=512):
    left=tr[2]+j*ts*tr[0]; top=tr[5]+i*ts*tr[4]
    return ee.Geometry.Rectangle([left,top+ts*tr[4],left+ts*tr[0],top],proj=ee.Projection(crs),geodesic=False)
def args(g):
    return dict(geometry=g,crs=crs,crsTransform=tr,maxPixels=100000000,tileScale=4,bestEffort=False)
h0=img.reduceRegion(red,**args(rect(0,0))).get('VV')
h1=img.reduceRegion(red,**args(rect(0,1))).get('VV')
valid=img.multiply(0).add(1).unmask(0).rename('valid')
v0=valid.reduceRegion(ee.Reducer.sum().unweighted(),**args(rect(0,0))).get('sum')
both=ee.List([ee.List([h0,h1]),ee.List([v0])])
info=both.getInfo()
hs=info[0]; vs=info[1]
print('lens',[len(x) if x is not None else None for x in hs],'valid',vs)
print('t0sum',sum(c for _,c in hs[0]) if hs[0] else None,'t1sum',sum(c for _,c in hs[1]) if hs[1] else None)
print('t0first4',hs[0][:4] if hs[0] else None)
print('t0nz',sum(1 for _,c in hs[0] if c) if hs[0] else None,'t1nz',sum(1 for _,c in hs[1] if c) if hs[1] else None)
