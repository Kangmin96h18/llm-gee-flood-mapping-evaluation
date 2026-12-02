import ee, math, json
ee.Initialize(project='YOUR_EE_PROJECT')
asset = 'projects/YOUR_EE_PROJECT/assets/main_study_s12a_20261021/harris_county_parent_10m_sample'
raw = ee.Image(asset).select('b1')
county = raw.updateMask(raw.eq(1))
img = ee.Image('COPERNICUS/S1_GRD/S1B_IW_GRDH_1SDV_20170818T122205_20170818T122235_006994_00C525_B566').select('VV').updateMask(county)
rect = ee.Geometry.Rectangle([49850, 747460, 90810, 788420], proj=ee.Projection('EPSG:5070'), geodesic=False)
res = img.reduceRegion(reducer=ee.Reducer.fixedHistogram(-40, 10, 256, False).unweighted(), geometry=rect, crs='EPSG:5070', crsTransform=[10, 0, 49850, 0, -10, 788420], maxPixels=100000000, tileScale=4, bestEffort=False).getInfo()
pairs = res.get('VV') if isinstance(res, dict) else res
step = 50.0 / 256
counts = [0.0] * 256
npairs = 0
if pairs:
    npairs = len(pairs)
    for left, c in pairs:
        counts[int(round((left + 40) / step))] = float(c)
edges = [-40 + i * step for i in range(257)]
centres = [0.5 * (edges[i] + edges[i + 1]) for i in range(256)]
total = math.fsum(counts)
pos = [1 if v > 0 else 0 for v in counts]
S0 = [0.0] * 257; S1 = [0.0] * 257; S2 = [0.0] * 257; SP = [0] * 257
shift = 0.5 * (edges[0] + edges[256])
for i in range(256):
    x = centres[i] - shift; c = counts[i]
    S0[i+1] = S0[i] + c; S1[i+1] = S1[i] + c*x; S2[i+1] = S2[i] + c*x*x; SP[i+1] = SP[i] + pos[i]
cands = []
for s in range(255):
    b = edges[s+1]
    if b < -30 or b > -5: continue
    n0 = S0[s+1]; n1 = S0[256] - n0
    if n0 <= 0 or n1 <= 0: continue
    if SP[s+1] < 2 or SP[256] - SP[s+1] < 2: continue
    p0 = n0/total; p1 = n1/total
    m0 = S1[s+1]/n0; v0 = S2[s+1]/n0 - m0*m0
    m1 = (S1[256]-S1[s+1])/n1; v1 = (S2[256]-S2[s+1])/n1 - m1*m1
    if v0 <= 0 or v1 <= 0: continue
    J = 1 + 2*(p0*math.log(math.sqrt(v0)) + p1*math.log(math.sqrt(v1))) - 2*(p0*math.log(p0) + p1*math.log(p1))
    cands.append((s, J))
out = {'npairs': npairs, 'total': total, 'ncand': len(cands)}
if cands:
    jmin = min(j for _, j in cands)
    bs, bj = next((s, j) for s, j in cands if j <= jmin + 1e-12)
    out['s'] = bs; out['thr'] = edges[bs+1]; out['J'] = bj; out['jmin'] = jmin
print(json.dumps(out))