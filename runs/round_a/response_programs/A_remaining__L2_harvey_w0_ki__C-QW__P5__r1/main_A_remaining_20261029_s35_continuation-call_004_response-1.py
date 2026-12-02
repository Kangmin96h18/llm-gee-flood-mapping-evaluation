import ee, json, math

def kittler_split(counts, bin_edges, threshold_range):
    counts = list(counts)
    edges = list(bin_edges)
    b = len(counts)
    if b < 1:
        raise ValueError("counts must contain at least one bin")
    if len(edges) != b + 1:
        raise ValueError("bin_edges must have exactly len(counts)+1 entries")
    for c in counts:
        cv = float(c)
        if not math.isfinite(cv) or cv < 0.0:
            raise ValueError("counts must be finite and nonnegative")
    for i, e in enumerate(edges):
        ev = float(e)
        if not math.isfinite(ev):
            raise ValueError("bin_edges must be finite")
        if i > 0 and ev <= float(edges[i - 1]):
            raise ValueError("bin_edges must be strictly increasing")
    lo = float(threshold_range[0]); hi = float(threshold_range[1])
    if not (math.isfinite(lo) and math.isfinite(hi)) or lo > hi:
        raise ValueError("threshold_range must be finite with lo <= hi")
    centres = [(float(edges[i]) + float(edges[i + 1])) / 2.0 for i in range(b)]
    total = float(sum(counts))
    n0 = 0.0; pos0 = 0; best = None; jmin = None; chosen = None
    for s in range(b - 1):
        n0 += float(counts[s])
        if float(counts[s]) > 0.0:
            pos0 += 1
        edge = float(edges[s + 1])
        if edge < lo or edge > hi:
            continue
        n1 = total - n0
        if n0 <= 0.0 or n1 <= 0.0:
            continue
        pos1 = sum(1 for i in range(s + 1, b) if float(counts[i]) > 0.0)
        if pos0 < 2 or pos1 < 2:
            continue
        m0 = sum(float(counts[i]) * centres[i] for i in range(s + 1)) / n0
        m1 = sum(float(counts[i]) * centres[i] for i in range(s + 1, b)) / n1
        v0 = sum(float(counts[i]) * (centres[i] - m0) ** 2 for i in range(s + 1)) / n0
        v1 = sum(float(counts[i]) * (centres[i] - m1) ** 2 for i in range(s + 1, b)) / n1
        if v0 <= 0.0 or v1 <= 0.0:
            continue
        p0 = n0 / total; p1 = n1 / total
        j = 1.0 + 2.0 * (p0 * math.log(math.sqrt(v0)) + p1 * math.log(math.sqrt(v1))) \
            - 2.0 * (p0 * math.log(p0) + p1 * math.log(p1))
        best = best if best is not None else []
        best.append((s, j))
        if jmin is None or j < jmin:
            jmin = j
    if not best:
        return {'status': 'NO_VALID_SPLIT', 'split_index': None, 'threshold': None, 'criterion': None}
    chosen = None; cj = None
    for s, j in best:
        if j <= jmin + 1e-12 and chosen is None:
            chosen = s; cj = j
    return {'status': 'OK', 'split_index': int(chosen), 'threshold': float(edges[chosen + 1]), 'criterion': float(cj)}

rect = ee.Geometry.Rectangle([49850.0, 788420.0 - 40960, 49850.0 + 40960, 788420.0],
                             proj=ee.Projection('EPSG:5070'), geodesic=False)
county = ee.Image('projects/YOUR_EE_PROJECT/assets/main_study_s12a_20261021/harris_county_parent_10m_sample').select('b1')
county = county.updateMask(county.eq(1))
r = ee.Reducer.fixedHistogram(-40, 10, 256, False).unweighted()
edges = [-40.0 + i * (50.0 / 256.0) for i in range(257)]
ids = {'pre': 'COPERNICUS/S1_GRD/S1B_IW_GRDH_1SDV_20170818T122205_20170818T122235_006994_00C525_B566',
       'post': 'COPERNICUS/S1_GRD/S1B_IW_GRDH_1SDV_20170830T122203_20170830T122232_007169_00CA2C_E7BF'}
for k in ('pre', 'post'):
    img = ee.Image(ids[k]).select('VV').toDouble().updateMask(county)
    v = img.reduceRegion(reducer=r, geometry=rect, crs='EPSG:5070',
                         crsTransform=[10, 0, 49850, 0, -10, 788420],
                         maxPixels=100000000, tileScale=4, bestEffort=False).getInfo().get('VV')
    counts = [0] * 256
    if v:
        for left, c in v:
            counts[int(round((left + 40) * 256 / 50))] = c
    print(k, 'sum', sum(counts), json.dumps(kittler_split(counts, edges, [-30, -5])))
    if k == 'post':
        print('post_counts', json.dumps(counts))
