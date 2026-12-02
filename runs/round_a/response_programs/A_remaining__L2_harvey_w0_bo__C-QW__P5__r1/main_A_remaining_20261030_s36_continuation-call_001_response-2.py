import math, json

def _bin_centers(edges):
    return [(edges[i] + edges[i + 1]) / 2.0 for i in range(len(edges) - 1)]

def _candidate_etas(counts, centers, edges, lo, hi):
    n_bins = len(counts)
    total = 0.0; total_wx = 0.0; positive = 0
    for c, x in zip(counts, centers):
        total += c; total_wx += c * x
        if c > 0.0: positive += 1
    if total <= 0.0 or positive < 2:
        return None
    mean = total_wx / total
    var = 0.0
    for c, x in zip(counts, centers):
        d = x - mean; var += c * d * d
    var /= total
    if not (var > 0.0):
        return None
    etas = {}; w0 = 0.0; wx0 = 0.0
    for s in range(n_bins - 1):
        w0 += counts[s]; wx0 += counts[s] * centers[s]
        e = edges[s + 1]
        if e < lo or e > hi: continue
        w1 = total - w0
        if w0 <= 0.0 or w1 <= 0.0: continue
        m0 = wx0 / w0; m1 = (total_wx - wx0) / w1
        p0 = w0 / total; p1 = w1 / total
        d = m0 - m1
        etas[s] = p0 * p1 * d * d / var
    return etas if etas else None

def bmax_otsu(payload):
    edges = [float(e) for e in payload['bin_edges']]
    n_bins = len(edges) - 1
    cutoff = float(payload['bmax_cutoff'])
    lo, hi = float(payload['threshold_range'][0]), float(payload['threshold_range'][1])
    centers = _bin_centers(edges)
    tile_bmax = []; selected = []; all_counts = []
    for idx, tile in enumerate(payload['tiles']):
        counts = [float(c) for c in tile['counts']]
        all_counts.append(counts)
        vp = tile['valid_pixels']; tp = tile['tile_pixels']
        if 2 * vp < tp:
            tile_bmax.append(None); continue
        etas = _candidate_etas(counts, centers, edges, lo, hi)
        if etas is None:
            tile_bmax.append(None); continue
        bmax = max(etas.values())
        tile_bmax.append(float(bmax))
        if bmax > cutoff: selected.append(int(idx))
    result = {'status': 'NO_BIMODAL_TILE', 'tile_bmax': tile_bmax,
              'selected_tiles': selected, 'split_index': None,
              'threshold': None, 'criterion': None}
    if not selected:
        return result
    pooled = [0.0] * n_bins
    for i in selected:
        cs = all_counts[i]
        for b in range(n_bins): pooled[b] += cs[b]
    etas = _candidate_etas(pooled, centers, edges, lo, hi)
    if etas is None:
        return result
    eta_max = max(etas.values()); best = None
    for s in sorted(etas.keys()):
        if etas[s] >= eta_max - 1e-12:
            best = s; break
    if best is None:
        return result
    result['status'] = 'OK'; result['split_index'] = int(best)
    result['threshold'] = float(edges[best + 1]); result['criterion'] = float(etas[best])
    return result

edges = [-40 + i * (50.0/256) for i in range(257)]
counts = [0.0]*256
counts[102] = 100.0   # centre ~ -20.07
counts[163] = 100.0   # centre ~ -8.13
t0 = {'counts': counts, 'valid_pixels': 262144, 'tile_pixels': 262144}
t1 = {'counts': counts, 'valid_pixels': 100, 'tile_pixels': 262144}   # ineligible
uni = [1.0]*256
t2 = {'counts': uni, 'valid_pixels': 262144, 'tile_pixels': 262144}    # unimodal flat
t3 = {'counts': [0.0]*256, 'valid_pixels': 262144, 'tile_pixels': 262144}  # empty
out = bmax_otsu({'bin_edges': edges, 'tiles': [t0, t1, t2, t3],
                 'bmax_cutoff': 0.65, 'threshold_range': [-30, -5]})
print(json.dumps(out))
