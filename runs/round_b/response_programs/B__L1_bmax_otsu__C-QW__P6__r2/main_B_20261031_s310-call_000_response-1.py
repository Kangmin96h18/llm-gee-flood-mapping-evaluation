
import json, math

def is_finite_number(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)

def eta_list(counts, centres, edges, lo, hi):
    B = len(counts)
    total = math.fsum(counts)
    if total <= 0.0:
        return None
    if sum(1 for c in counts if c > 0.0) < 2:
        return None
    cum_c = []
    cum_x = []
    rc = 0.0
    rx = 0.0
    for i in range(B - 1):
        rc += counts[i]
        rx += counts[i] * centres[i]
        cum_c.append(rc)
        cum_x.append(rx)
    total_x = math.fsum(counts[i] * centres[i] for i in range(B))
    mT = total_x / total
    varT = math.fsum(counts[i] * (centres[i] - mT) ** 2 for i in range(B)) / total
    if not (varT > 0.0):
        return None
    etas = []
    for s in range(B - 1):
        e = edges[s + 1]
        if e < lo or e > hi:
            etas.append(None)
            continue
        c0 = cum_c[s]
        c1 = total - c0
        if c0 <= 0.0 or c1 <= 0.0:
            etas.append(None)
            continue
        m0 = cum_x[s] / c0
        m1 = (total_x - cum_x[s]) / c1
        P0 = c0 / total
        P1 = c1 / total
        etas.append(P0 * P1 * (m0 - m1) ** 2 / varT)
    return etas

def run(data):
    edges = [float(e) for e in data['bin_edges']]
    lo, hi = data['threshold_range']
    cutoff = data['bmax_cutoff']
    B = len(edges) - 1
    centres = [(edges[i] + edges[i + 1]) / 2.0 for i in range(B)]
    tile_bmax = []
    selected = []
    pooled = None
    for idx, t in enumerate(data['tiles']):
        counts = [float(c) for c in t['counts']]
        vp, tp = t['valid_pixels'], t['tile_pixels']
        if 2 * vp < tp:
            tile_bmax.append(None)
            continue
        etas = eta_list(counts, centres, edges, lo, hi)
        defined = [x for x in etas if x is not None] if etas else []
        bmax = max(defined) if defined else None
        tile_bmax.append(bmax)
        if bmax is not None and bmax > cutoff:
            selected.append(idx)
            if pooled is None:
                pooled = list(counts)
            else:
                for i in range(B):
                    pooled[i] += counts[i]
    if not selected:
        return {'status': 'NO_BIMODAL_TILE', 'tile_bmax': tile_bmax, 'selected_tiles': [],
                'split_index': None, 'threshold': None, 'criterion': None}
    etas = eta_list(pooled, centres, edges, lo, hi)
    defined = [(s, x) for s, x in enumerate(etas) if x is not None]
    eta_max = max(x for _, x in defined)
    s_sel, crit = next((s, x) for s, x in defined if x >= eta_max - 1e-12)
    return {'status': 'OK', 'tile_bmax': tile_bmax, 'selected_tiles': selected,
            'split_index': s_sel, 'threshold': edges[s_sel + 1], 'criterion': crit}

# Check-like scenario: edges 0..8, range [1,7], bimodal tile designed so split is 2
bimodal = [20, 20, 20, 1, 1, 1, 5, 5, 0]  # 9 counts?? need B=8
bimodal = [20, 20, 20, 1, 1, 5, 5, 5]
unimodal = [1, 5, 20, 40, 40, 20, 5, 1]
d1 = {'bin_edges': [0,1,2,3,4,5,6,7,8], 'threshold_range': [1,7], 'bmax_cutoff': 0.1,
      'tiles': [{'counts': bimodal, 'valid_pixels': 100, 'tile_pixels': 100},
                {'counts': unimodal, 'valid_pixels': 100, 'tile_pixels': 100}]}
print(json.dumps(run(d1)))
d2 = {'bin_edges': [0,1,2,3,4,5,6,7,8], 'threshold_range': [1,7], 'bmax_cutoff': 0.1,
      'tiles': [{'counts': unimodal, 'valid_pixels': 100, 'tile_pixels': 100}]}
print(json.dumps(run(d2)))
# ineligible tile
d3 = {'bin_edges': [0,1,2,3,4,5,6,7,8], 'threshold_range': [1,7], 'bmax_cutoff': 0.1,
      'tiles': [{'counts': bimodal, 'valid_pixels': 40, 'tile_pixels': 100}]}
print(json.dumps(run(d3)))
# zero-count and single-bin-positive tiles
d4 = {'bin_edges': [0,1,2,3], 'threshold_range': [0,3], 'bmax_cutoff': 0.05,
      'tiles': [{'counts': [0,0,0,0], 'valid_pixels': 10, 'tile_pixels': 10},
                {'counts': [0,7,0,0], 'valid_pixels': 10, 'tile_pixels': 10},
                {'counts': [3,0,0,4], 'valid_pixels': 10, 'tile_pixels': 10}]}
print(json.dumps(run(d4)))
