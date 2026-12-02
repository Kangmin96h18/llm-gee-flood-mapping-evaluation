import ee, json, math

def jcurve(counts, edges, lo, hi):
    b = len(counts)
    centres = [(edges[i] + edges[i+1]) / 2.0 for i in range(b)]
    total = float(sum(counts))
    out = {}
    n0 = 0.0; pos0 = 0
    for s in range(b - 1):
        n0 += float(counts[s])
        if float(counts[s]) > 0.0: pos0 += 1
        edge = edges[s+1]
        if edge < lo or edge > hi: continue
        n1 = total - n0
        pos1 = 0
        for i in range(s+1, b):
            if float(counts[i]) > 0.0: pos1 += 1
        if n0 <= 0 or n1 <= 0 or pos0 < 2 or pos1 < 2: continue
        m0 = sum(counts[i]*centres[i] for i in range(s+1))/n0
        m1 = sum(counts[i]*centres[i] for i in range(s+1, b))/n1
        v0 = sum(counts[i]*(centres[i]-m0)**2 for i in range(s+1))/n0
        v1 = sum(counts[i]*(centres[i]-m1)**2 for i in range(s+1, b))/n1
        if v0 <= 0 or v1 <= 0: continue
        p0 = n0/total; p1 = n1/total
        out[s] = 1.0 + 2.0*(p0*math.log(math.sqrt(v0)) + p1*math.log(math.sqrt(v1))) - 2.0*(p0*math.log(p0) + p1*math.log(p1))
    return out

rect = ee.Geometry.Rectangle([49850.0, 788420.0 - 40960, 49850.0 + 40960, 788420.0],
                             proj=ee.Projection('EPSG:5070'), geodesic=False)
county = ee.Image('projects/YOUR_EE_PROJECT/assets/main_study_s12a_20261021/harris_county_parent_10m_sample').select('b1')
county = county.updateMask(county.eq(1))
r = ee.Reducer.fixedHistogram(-40, 10, 256, False).unweighted()
edges = [-40.0 + i * (50.0 / 256.0) for i in range(257)]
img = ee.Image('COPERNICUS/S1_GRD/S1B_IW_GRDH_1SDV_20170818T122205_20170818T122235_006994_00C525_B566').select('VV').toDouble().updateMask(county)
v = img.reduceRegion(reducer=r, geometry=rect, crs='EPSG:5070', crsTransform=[10, 0, 49850, 0, -10, 788420],
                     maxPixels=100000000, tileScale=4, bestEffort=False).getInfo().get('VV')
counts = [0]*256
for left, c in (v or []):
    counts[int(round((left + 40) * 256 / 50))] = c
cur = jcurve(counts, edges, -30.0, -5.0)
print('n_candidates', len(cur), 'min_s', min(cur), 'max_s', max(cur))
best = sorted(cur.items(), key=lambda kv: kv[1])[:6]
print('lowest', json.dumps([(s, round(j, 9)) for s, j in best]))
print('sample', json.dumps([(s, round(cur[s], 6)) for s in (51, 60, 80, 96, 100, 105, 106, 107, 110, 120, 140, 160, 178) if s in cur]))
