import ee, json, math
ok_init = None
try:
    ee.Initialize(project='YOUR_EE_PROJECT')
    ok_init = 'project'
except Exception as exc:
    try:
        ee.Initialize()
        ok_init = 'default'
    except Exception as exc2:
        ok_init = 'failed: %r / %r' % (exc, exc2)

edges = [-40 + i * 50.0 / 256 for i in range(257)]

def kittler(counts, edges, lo, hi):
    B = len(counts)
    total = sum(counts)
    if total <= 0:
        return None
    centers = [(edges[i] + edges[i+1]) / 2.0 for i in range(B)]
    totpos = sum(1 for v in counts if v > 0)
    cands = []
    c0 = 0.0
    pos0 = 0
    for s in range(B - 1):
        c0 += counts[s]
        if counts[s] > 0:
            pos0 += 1
        e = edges[s + 1]
        if e < lo or e > hi:
            continue
        c1 = total - c0
        if c0 <= 0 or c1 <= 0 or pos0 < 2 or (totpos - pos0) < 2:
            continue
        p0 = c0 / total
        p1 = c1 / total
        mu0 = sum(counts[i] * centers[i] for i in range(s + 1)) / c0
        var0 = sum(counts[i] * (centers[i] - mu0) ** 2 for i in range(s + 1)) / c0
        mu1 = sum(counts[i] * centers[i] for i in range(s + 1, B)) / c1
        var1 = sum(counts[i] * (centers[i] - mu1) ** 2 for i in range(s + 1, B)) / c1
        if var0 <= 0 or var1 <= 0:
            continue
        j = 1 + 2 * (p0 * math.log(math.sqrt(var0)) + p1 * math.log(math.sqrt(var1))) - 2 * (p0 * math.log(p0) + p1 * math.log(p1))
        cands.append((s, j))
    if not cands:
        return None
    jmin = min(j for _, j in cands)
    for s, j in cands:
        if j <= jmin + 1e-12:
            return {'s': s, 'thr': edges[s + 1], 'J': j, 'Jmin': jmin, 'ncand': len(cands)}
    return None

raw = ee.Image('projects/YOUR_EE_PROJECT/assets/s24_20261027_harvey_galveston_county_10m').select('b1')
county = raw.updateMask(raw.eq(1))
rect = ee.Geometry.Rectangle([70330, 680900, 111290, 721860], proj=ee.Projection('EPSG:5070'), geodesic=False)
img = ee.Image('COPERNICUS/S1_GRD/S1B_IW_GRDH_1SDV_20170818T122205_20170818T122235_006994_00C525_B566').select('VV').toDouble().updateMask(county)
red = img.reduceRegion(reducer=ee.Reducer.fixedHistogram(-40, 10, 256, False).unweighted(),
                       geometry=rect, crs='EPSG:5070', crsTransform=[10, 0, 70330, 0, -10, 721860],
                       maxPixels=100000000, tileScale=4, bestEffort=False).getInfo()
pairs = red.get('VV') if isinstance(red, dict) else None
counts = [0] * 256
if pairs:
    for left, c in pairs:
        counts[int(round((left + 40) * 256 / 50))] = int(c)
out = {'init': ok_init, 'keys': list(red.keys()) if isinstance(red, dict) else None,
       'npairs': len(pairs) if pairs else 0, 'first': pairs[:2] if pairs else None,
       'total': sum(counts), 'split': kittler(counts, edges, -30, -5),
       'counts_head': counts[:6], 'argmax': counts.index(max(counts))}
print(json.dumps(out))