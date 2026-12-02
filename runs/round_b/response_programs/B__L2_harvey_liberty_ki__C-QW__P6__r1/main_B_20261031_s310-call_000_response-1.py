import ee, json, math
ee.Initialize(project='YOUR_EE_PROJECT')
county_raw = ee.Image('projects/YOUR_EE_PROJECT/assets/s24_20261027_harvey_liberty_county_10m').select('b1')
county = county_raw.updateMask(county_raw.eq(1))
rect = ee.Geometry.Rectangle([95930.0, 788420.0, 136890.0, 829380.0], proj=ee.Projection('EPSG:5070'), geodesic=False)
vv = ee.Image('COPERNICUS/S1_GRD/S1B_IW_GRDH_1SDV_20170818T122205_20170818T122235_006994_00C525_B566').select('VV').toDouble().updateMask(county)
raw = vv.reduceRegion(reducer=ee.Reducer.fixedHistogram(-40, 10, 256, False).unweighted(),
                      geometry=rect, crs='EPSG:5070', crsTransform=[10, 0, 95930, 0, -10, 829380],
                      maxPixels=100000000, tileScale=4, bestEffort=False).getInfo()
hist = raw.get('VV') if isinstance(raw, dict) else None
counts = [0.0] * 256
if hist:
    for pair in hist:
        counts[int(round((float(pair[0]) + 40.0) * 256.0 / 50.0))] = float(pair[1])
edges = [-40.0 + i * 50.0 / 256.0 for i in range(257)]
xs = [0.5 * (edges[i] + edges[i + 1]) for i in range(256)]
total = sum(counts)
res = {'npairs': len(hist) if hist else 0, 'total': total, 'nonzero_bins': sum(1 for v in counts if v > 0)}
if total > 0:
    g = sum(c * x for c, x in zip(counts, xs)) / total
    xsh = [x - g for x in xs]
    pn=[0.0]*257; ps=[0.0]*257; pq=[0.0]*257; pp=[0]*257
    for i in range(256):
        pn[i+1]=pn[i]+counts[i]; ps[i+1]=ps[i]+counts[i]*xsh[i]; pq[i+1]=pq[i]+counts[i]*xsh[i]*xsh[i]; pp[i+1]=pp[i]+(1 if counts[i]>0 else 0)
    best=None
    for s in range(255):
        e1=edges[s+1]
        if e1 < -30.0 or e1 > -5.0: continue
        if pp[s+1] < 2 or pp[256]-pp[s+1] < 2: continue
        n0=pn[s+1]; n1=total-n0
        p0=n0/total; p1=n1/total
        m0=ps[s+1]/n0; m1=(ps[256]-ps[s+1])/n1
        v0=pq[s+1]/n0-m0*m0; v1=(pq[256]-pq[s+1])/n1-m1*m1
        if v0<=0 or v1<=0: continue
        j=1.0+2.0*(p0*0.5*math.log(v0)+p1*0.5*math.log(v1))-2.0*(p0*math.log(p0)+p1*math.log(p1))
        if best is None or j < best[1]: best=(s,j)
    if best is not None:
        res['split_index']=best[0]; res['criterion']=best[1]; res['threshold']=edges[best[0]+1]
    else:
        res['split']='none'
print(json.dumps(res))