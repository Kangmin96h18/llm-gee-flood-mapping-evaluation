import ee, math, json

def ks(counts, edges, tr):
    counts=[float(c) for c in counts]; edges=[float(e) for e in edges]
    B=len(counts); lo,hi=float(tr[0]),float(tr[1])
    cen=[0.5*(edges[i]+edges[i+1]) for i in range(B)]
    valid=[]
    for s in range(B-1):
        bnd=edges[s+1]
        if bnd<lo or bnd>hi: continue
        c0=counts[:s+1]; x0=cen[:s+1]; c1=counts[s+1:]; x1=cen[s+1:]
        if sum(1 for c in c0 if c>0)<2 or sum(1 for c in c1 if c>0)<2: continue
        N0=math.fsum(c0); N1=math.fsum(c1); N=N0+N1
        if not(N0>0 and N1>0): continue
        P0=N0/N; P1=N1/N
        m0=math.fsum(c*x for c,x in zip(c0,x0))/N0
        m1=math.fsum(c*x for c,x in zip(c1,x1))/N1
        v0=math.fsum(c*(x-m0)**2 for c,x in zip(c0,x0))/N0
        v1=math.fsum(c*(x-m1)**2 for c,x in zip(c1,x1))/N1
        if v0<=0 or v1<=0: continue
        J=1+2*(P0*math.log(math.sqrt(v0))+P1*math.log(math.sqrt(v1)))-2*(P0*math.log(P0)+P1*math.log(P1))
        if math.isfinite(J): valid.append((s,J))
    if not valid: return {"status":"NO_VALID_SPLIT"}
    Jm=min(J for _,J in valid)
    for s,J in valid:
        if J<=Jm+1e-12: return {"status":"OK","split_index":s,"threshold":edges[s+1],"criterion":J}

ee.Initialize(project='YOUR_EE_PROJECT')
cr=ee.Image('projects/YOUR_EE_PROJECT/assets/s24_20261027_harvey_galveston_county_10m').select('b1')
county=cr.updateMask(cr.eq(1))
vv=ee.Image('COPERNICUS/S1_GRD/S1B_IW_GRDH_1SDV_20170830T122203_20170830T122232_007169_00CA2C_E7BF').select('VV').toDouble().updateMask(county)
rect=ee.Geometry.Rectangle([70330,680900,111290,721860],proj=ee.Projection('EPSG:5070'),geodesic=False)
out=vv.reduceRegion(reducer=ee.Reducer.fixedHistogram(-40,10,256,False).unweighted(),geometry=rect,crs='EPSG:5070',crsTransform=[10,0,70330,0,-10,721860],maxPixels=100000000,tileScale=4,bestEffort=False).getInfo()
raw=out.get('VV')
print('pairs', (len(raw) if raw is not None else None), 'sample', (raw[:3] if raw else raw))
counts=[0.0]*256
for left,cnt in (raw or []):
    i=int(round((float(left)+40)*256/50))
    if 0<=i<256: counts[i]=float(cnt)
edges=[-40+i*(50/256) for i in range(257)]
r=ks(counts,edges,[-30,-5])
print('RESULT_POST', json.dumps(r))
print('total',int(sum(counts)),'nonzero_bins',sum(1 for c in counts if c>0))
print('min_nz', min((i for i,c in enumerate(counts) if c>0), default=None), 'max_nz', max((i for i,c in enumerate(counts) if c>0), default=None))