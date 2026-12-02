import ee, math
cid = 'projects/YOUR_EE_PROJECT/assets/main_study_s12a_20261021/harris_county_parent_10m_sample'
raw = ee.Image(cid).select('b1')
county = raw.updateMask(raw.eq(1))
pre = ee.Image('COPERNICUS/S1_GRD/S1B_IW_GRDH_1SDV_20170818T122205_20170818T122235_006994_00C525_B566').select('VV')
img = pre.updateMask(county)
rect = ee.Geometry.Rectangle([49850, 747460, 90810, 788420], proj=ee.Projection('EPSG:5070'), geodesic=False)
kw = dict(geometry=rect, crs='EPSG:5070', crsTransform=[10, 0, 49850, 0, -10, 788420],
          maxPixels=100000000, tileScale=4, bestEffort=False)
cnt = county.reduceRegion(reducer=ee.Reducer.count(), **kw).getInfo()
print('county pixels in full window', cnt)
res = img.reduceRegion(reducer=ee.Reducer.fixedHistogram(-40, 10, 256, False).unweighted(), **kw).getInfo()
rows = res.get('VV')
print('nrows', len(rows) if rows is not None else None)
if rows:
    print('first2', rows[:2], 'last1', rows[-1:])
    width = 50.0/256.0
    counts = [0]*256
    for pair in rows:
        left = float(pair[0])
        idx = int(round((left + 40.0)/width))
        if idx < 0 or idx > 255 or abs(left - (-40.0 + idx*width)) > 1e-9:
            print('BAD EDGE', pair)
        else:
            counts[idx] = int(round(float(pair[1])))
    total = float(sum(counts))
    centers = [-40.0 + (i + 0.5)*width for i in range(256)]
    print('total', total, 'nonzero bins', len([c for c in counts if c > 0]))
    nz = [i for i in range(256) if counts[i] > 0]
    print('first/last nonzero idx', nz[0], nz[-1])
    def jval(s):
        edge = -40.0 + (s + 1)*width
        if edge < -30.0 or edge > -5.0:
            return None
        n0 = float(sum(counts[:s+1]))
        n1 = total - n0
        if n0 <= 0.0 or n1 <= 0.0:
            return None
        p0 = len([c for c in counts[:s+1] if c > 0])
        p1 = len([c for c in counts[s+1:] if c > 0])
        if p0 < 2 or p1 < 2:
            return None
        m0 = math.fsum(counts[i]*centers[i] for i in range(s+1))/n0
        m1 = math.fsum(counts[i]*centers[i] for i in range(s+1, 256))/n1
        v0 = math.fsum(counts[i]*(centers[i]-m0)**2 for i in range(s+1))/n0
        v1 = math.fsum(counts[i]*(centers[i]-m1)**2 for i in range(s+1, 256))/n1
        if v0 <= 0.0 or v1 <= 0.0:
            return None
        q0 = n0/total
        q1 = n1/total
        return 1.0 + 2.0*(q0*math.log(math.sqrt(v0)) + q1*math.log(math.sqrt(v1))) - 2.0*(q0*math.log(q0) + q1*math.log(q1))
    cands = [(s, jval(s)) for s in range(255)]
    cands = [(s, j) for (s, j) in cands if j is not None]
    print('ncands', len(cands))
    if cands:
        jmin = min(j for (s, j) in cands)
        sel = [(s, j) for (s, j) in cands if j <= jmin + 1e-12][0]
        print('split', sel[0], 'threshold', -40.0 + (sel[0]+1)*width, 'J', sel[1])
        lo = max(0, sel[0]-53)
        print('neighbour J', cands[lo:sel[0]-48])