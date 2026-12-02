import ee, math, json
asset = 'projects/YOUR_EE_PROJECT/assets/main_study_s12a_20261021/harris_county_parent_10m_sample'
raw = ee.Image(asset).select('b1')
county = raw.updateMask(raw.eq(1))
img = ee.Image('COPERNICUS/S1_GRD/S1B_IW_GRDH_1SDV_20170830T122203_20170830T122232_007169_00CA2C_E7BF').select('VV').updateMask(county)
rect = ee.Geometry.Rectangle([49850, 747460, 90810, 788420], proj=ee.Projection('EPSG:5070'), geodesic=False)
red = ee.Reducer.fixedHistogram(-40, 10, 256, False).unweighted()
res = img.reduceRegion(reducer=red, geometry=rect, crs='EPSG:5070', crsTransform=[10, 0, 49850, 0, -10, 788420], maxPixels=100000000, tileScale=4, bestEffort=False).getInfo()
pairs = res['VV'] if isinstance(res, dict) and 'VV' in res else None
step = 50.0 / 256
counts = [0.0] * 256
if pairs:
    for left, c in pairs:
        counts[int(round((left + 40) / step))] = float(c)
edges = [-40 + i * step for i in range(257)]
centres = [0.5 * (edges[i] + edges[i + 1]) for i in range(256)]
total = sum(counts)
pos = [1 if v > 0 else 0 else 0 for v in counts]
pos = [1 if v > 0 else 0 for v in counts]
shift = 0.5 * (edges[0] + edges[256])
S0 = [0.0] * 257
S1 = [0.0] * 257
S2 = [0.0] * 257
SP = [0] * 257
for i in range(256):
    x = centres[i] - shift
    c = counts[i]
    S0[i+1] = S0[i] + c
    S1[i+1] = S1[i] + c * x
    S2[i+1] = S2[i] + c * x * x
    SP[i+1] = SP[i] + pos[i]
Js = [None] * 255
for s in range(255):
    b = edges[s+1]
    ok = (b >= -30) and (b <= -5)
    n0 = S0[s+1]
    n1 = S0[256] - n0
    ok = ok and n0 > 0 and n1 > 0 and SP[s+1] >= 2 and (SP[256] - SP[s+1]) >= 2
    if ok:
        p0 = n0 / total
        p1 = n1 / total
        m0 = S1[s+1] / n0
        v0 = S2[s+1] / n0 - m0 * m0
        m1 = (S1[256] - S1[s+1]) / n1
        v1 = (S2[256] - S2[s+1]) / n1 - m1 * m1
        if v0 > 0 and v1 > 0:
            Js[s] = 1 + 2 * (p0 * math.log(math.sqrt(v0)) + p1 * math.log(math.sqrt(v1))) - 2 * (p0 * math.log(p0) + p1 * math.log(p1))
vals = [j for j in Js if j is not None]
out = {'total': total, 'ncand': len(vals)}
if vals:
    jmin = min(vals)
    bests = -1
    for s in range(255):
        if Js[s] is not None and Js[s] <= jmin + 1e-12:
            bests = s
            break
    out['s'] = bests
    out['thr'] = edges[bests + 1]
    out['J'] = Js[bests]
print(json.dumps(out))