import ee, json, math

edges = [-40 + i * 50.0 / 256 for i in range(257)]

def class_stats(counts, centers, i0, i1, total):
    csum = sum(counts[i0:i1])
    if csum <= 0:
        return None
    pos = sum(1 for v in counts[i0:i1] if v > 0)
    if pos < 2:
        return None
    mu = sum(counts[i] * centers[i] for i in range(i0, i1)) / csum
    var = sum(counts[i] * (centers[i] - mu) ** 2 for i in range(i0, i1)) / csum
    if var <= 0:
        return None
    return (csum / total, var)

def kittler(counts, edges, lo, hi):
    B = len(counts)
    total = sum(counts)
    if total <= 0:
        return None
    centers = [(edges[i] + edges[i+1]) / 2.0 for i in range(B)]
    def cand(s):
        e = edges[s + 1]
        if e < lo or e > hi:
            return None
        a = class_stats(counts, centers, 0, s + 1, total)
        b = class_stats(counts, centers, s + 1, B, total)
        if a is None or b is None:
            return None
        p0 = a[0]
        var0 = a[1]
        p1 = b[0]
        var1 = b[1]
        j = (1 + 2 * (p0 * math.log(math.sqrt(var0)) + p1 * math.log(math.sqrt(var1)))
             - 2 * (p0 * math.log(p0) + p1 * math.log(p1)))
        return (s, j)
    cands = [x for x in (cand(s) for s in range(B - 1)) if x is not None]
    if not cands:
        return None
    jmin = min(x[1] for x in cands)
    ok = [x for x in cands if x[1] <= jmin + 1e-12]
    best = min(ok)
    return {'s': best[0], 'thr': edges[best[0] + 1], 'J': best[1], 'Jmin': jmin, 'ncand': len(cands)}

raw = ee.Image('projects/YOUR_EE_PROJECT/assets/s24_20261027_harvey_galveston_county_10m').select('b1')
county = raw.updateMask(raw.eq(1))
rect = ee.Geometry.Rectangle([70330, 680900, 111290, 721860], proj=ee.Projection('EPSG:5070'), geodesic=False)
scenes = {'pre': 'COPERNICUS/S1_GRD/S1B_IW_GRDH_1SDV_20170818T122205_20170818T122235_006994_00C525_B566',
          'post': 'COPERNICUS/S1_GRD/S1B_IW_GRDH_1SDV_20170830T122203_20170830T122232_007169_00CA2C_E7BF'}
out = {}
for date in ('pre', 'post'):
    img = ee.Image(scenes[date]).select('VV').toDouble().updateMask(county)
    red = img.reduceRegion(reducer=ee.Reducer.fixedHistogram(-40, 10, 256, False).unweighted(),
                           geometry=rect, crs='EPSG:5070', crsTransform=[10, 0, 70330, 0, -10, 721860],
                           maxPixels=100000000, tileScale=4, bestEffort=False).getInfo()
    pairs = red['VV'] if (isinstance(red, dict) and 'VV' in red) else None
    counts = [0] * 256
    if pairs:
        for pair in pairs:
            counts[int(round((pair[0] + 40) * 256 / 50))] = int(pair[1])
    out[date] = {'red_keys': list(red) if isinstance(red, dict) else None,
                 'npairs': len(pairs) if pairs else 0,
                 'first': pairs[:1] if pairs else None,
                 'total': sum(counts),
                 'split': kittler(counts, edges, -30, -5),
                 'argmax': sorted(range(256), key=lambda i: -counts[i])[0]}
print(json.dumps(out))