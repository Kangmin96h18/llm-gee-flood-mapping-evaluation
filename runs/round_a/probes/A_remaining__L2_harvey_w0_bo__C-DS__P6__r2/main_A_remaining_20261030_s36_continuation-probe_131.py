import ee, math
CRS='EPSG:5070'
TR=[10,0,49850,0,-10,788420]
def rect(i,j,size=512):
    left = TR[2] + TR[0]*(j*size); right = TR[2] + TR[0]*(j*size+size)
    top = TR[5] + TR[4]*(i*size); bottom = TR[5] + TR[4]*(i*size+size)
    return ee.Geometry.Rectangle([left, bottom, right, top], proj=ee.Projection(CRS), geodesic=False)
county = ee.Image('projects/YOUR_EE_PROJECT/assets/main_study_s12a_20261021/harris_county_parent_10m_sample').select('b1')
img = ee.Image('COPERNICUS/S1_GRD/S1B_IW_GRDH_1SDV_20170818T122205_20170818T122235_006994_00C525_B566').select('VV').toDouble().updateMask(county)
print('county max', county.reduceRegion(ee.Reducer.max(), geometry=rect(0,0), crs=CRS, crsTransform=TR, maxPixels=1e8, tileScale=4, bestEffort=False).getInfo())
valid = img.multiply(0).add(1).rename('valid')
comp = img.rename('VV').addBands(valid)
red = ee.Reducer.fixedHistogram(-40,10,256,False).unweighted().combine(ee.Reducer.count().unweighted(), '', False)
edges=[-40+i*50.0/256 for i in range(257)]
centers=[(edges[i]+edges[i+1])/2.0 for i in range(256)]
for idx in range(4):
    i,j = idx//8, idx%8
    res = comp.reduceRegion(reducer=red, geometry=rect(i,j), crs=CRS, crsTransform=TR, maxPixels=1e8, tileScale=4, bestEffort=False).getInfo()
    raw=res.get('histogram'); cnt=[0.0]*256
    if raw:
        for pair in raw:
            k=int(round((float(pair[0])+40)/(50.0/256)))
            cnt[k]=float(pair[1])
    vp=int(res.get('count') or 0)
    tot=sum(cnt); pos=sum(1 for c in cnt if c>0)
    best=None
    if tot>0 and pos>=2:
        pc=[0.0]*257; px=[0.0]*257; px2=[0.0]*257
        for k in range(256):
            pc[k+1]=pc[k]+cnt[k]; px[k+1]=px[k]+cnt[k]*centers[k]; px2[k+1]=px2[k]+cnt[k]*centers[k]*centers[k]
        mx=px[256]/tot; var=px2[256]/tot-mx*mx
        for s in range(255):
            if not (-30.0 <= edges[s+1] <= -5.0): continue
            c0=pc[s+1]; c1=tot-c0
            if c0<=0 or c1<=0: continue
            m0=px[s+1]/c0; m1=(px[256]-px[s+1])/c1
            eta=(c0/tot)*(c1/tot)*(m0-m1)**2/var
            if best is None or eta>best: best=eta
    print(idx, 'vp', vp, 'histsum', tot, 'best', best)
