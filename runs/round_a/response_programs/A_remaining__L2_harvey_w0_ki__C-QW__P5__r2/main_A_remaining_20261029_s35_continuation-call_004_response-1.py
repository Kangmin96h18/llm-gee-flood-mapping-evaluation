import ee, math, json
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
    counts = [0]*256
    width = 50.0/256
    for pair in rows:
        left = float(pair[0]); c = float(pair[1])
        idx = int(round((left + 40.0)/width))
        assert 0 <= idx < 256 and abs(left - (-40.0 + idx*width)) < 1e-9, (left, idx)
        counts[idx] = int(round(c))
    print('total', sum(counts))
    print('nonzero bins', sum(1 for c in counts if c > 0))
    nz = [i for i, c in enumerate(counts) if c > 0]
    print('first/last nonzero idx', nz[0], nz[-1], 'edges', -40+nz[0]*width, -40+(nz[-1]+1)*width)
    centers = [-40 + (i+0.5)*width for i in range(256)]
    total = float(sum(counts))
    cands = []
    for s in range(255):
        edge = -40 + (s+1)*width
        if not (-30 <= edge <= -5):
            continue
        n0 = float(sum(counts[:s+1])); n1 = total - n0
        if n0 <= 0 or n1 <= 0:
            continue
        p0 = sum(1 for c in counts[:s+1] if c > 0); p1 = sum(1 for c in counts[s+1:] if c > 0)
        if p0 < 2 or p1 < 2:
            continue
        m0 = math.fsum(counts[i]*centers[i] for i in range(s+1))/n0
        m1 = math.fsum(counts[i]*centers[i] for i in range(s+1, 256))/n1
        v0 = math.fsum(counts[i]*(centers[i]-m0)**2 for i in range(s+1))/n0
        v1 = math.fsum(counts[i]*(centers[i]-m1)**2 for i in range(s+1, 256))/n1
        if v0 <= 0 or v1 <= 0:
            continue
        q0 = n0/total; q1 = n1/total
        j = 1 + 2*(q0*math.log(math.sqrt(v0)) + q1*math.log(math.sqrt(v1))) - 2*(q0*math.log(q0) + q1*math.log(q1))
        cands.append((s, j))
    print('ncands', len(cands))
    if cands:
        jmin = min(j for s, j in cands)
        sel = [(s, j) for s, j in cands if j <= jmin + 1e-12][0]
        print('split', sel[0], 'threshold', -40 + (sel[0]+1)*width, 'J', sel[1])
        print('J around min', cands[max(0, sel[0]-52):sel[0]-48])