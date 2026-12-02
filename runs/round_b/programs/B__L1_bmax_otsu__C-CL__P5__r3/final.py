import json
import numpy as np

def eta_all(counts, x, cands):
    # returns dict s->eta or empty; None if histogram undefined
    T = counts.sum()
    if T <= 0 or np.count_nonzero(counts > 0) < 2:
        return None
    mu = (counts * x).sum() / T
    var = (counts * (x - mu) ** 2).sum() / T
    if not var > 0:
        return None
    out = {}
    for s in cands:
        c0 = counts[:s + 1]; c1 = counts[s + 1:]
        n0 = c0.sum(); n1 = c1.sum()
        if n0 <= 0 or n1 <= 0:
            continue
        m0 = (c0 * x[:s + 1]).sum() / n0
        m1 = (c1 * x[s + 1:]).sum() / n1
        out[s] = (n0 / T) * (n1 / T) * (m0 - m1) ** 2 / var
    return out

def main():
    d = json.load(open('input.json'))
    try:
        e = np.array(d['bin_edges'], float)
        B = len(e) - 1
        tiles = d['tiles']
        for t in tiles:
            if len(t['counts']) != B or any(c < 0 for c in t['counts']) or t['valid_pixels'] > t['tile_pixels']:
                raise ValueError
        if B < 1:
            raise ValueError
    except Exception:
        json.dump({'status': 'INVALID_INPUT', 'tile_bmax': None, 'selected_tiles': None,
                   'split_index': None, 'threshold': None, 'criterion': None},
                  open('result.json', 'w'), allow_nan=False)
        return
    x = (e[:-1] + e[1:]) / 2
    lo, hi = d['threshold_range']
    cands = [s for s in range(B - 1) if lo <= e[s + 1] <= hi]
    cut = d['bmax_cutoff']
    bm = []; sel = []
    pooled = np.zeros(B)
    for i, t in enumerate(tiles):
        b = None
        if 2 * t['valid_pixels'] >= t['tile_pixels']:
            c = np.array(t['counts'], float)
            r = eta_all(c, x, cands)
            if r:
                b = float(max(r.values()))
        bm.append(b)
        if b is not None and b > cut:
            sel.append(i)
            pooled += np.array(t['counts'], float)
    res = {'status': 'NO_BIMODAL_TILE', 'tile_bmax': bm, 'selected_tiles': [],
           'split_index': None, 'threshold': None, 'criterion': None}
    if sel:
        r = eta_all(pooled, x, cands)
        if r:
            m = max(r.values())
            s = min(k for k, v in r.items() if v >= m - 1e-12)
            res.update(status='OK', selected_tiles=sel, split_index=int(s),
                       threshold=float(e[s + 1]), criterion=float(r[s]))
        else:
            res['selected_tiles'] = []
    json.dump(res, open('result.json', 'w'), allow_nan=False)

main()
