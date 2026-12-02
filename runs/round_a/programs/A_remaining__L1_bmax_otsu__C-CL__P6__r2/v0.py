import json
import numpy as np
from pathlib import Path

def write(r):
    Path('result.json').write_text(json.dumps(r, allow_nan=False), encoding='utf-8')

def invalid():
    write({'status':'INVALID_INPUT','tile_bmax':None,'selected_tiles':None,'split_index':None,'threshold':None,'criterion':None})

def etas(counts, x, cands):
    # returns dict s->eta or None if histogram undefined
    T = counts.sum()
    if not T > 0 or np.count_nonzero(counts > 0) < 2:
        return {}
    mu = (counts * x).sum() / T
    var = (counts * (x - mu) ** 2).sum() / T
    if not var > 0:
        return {}
    out = {}
    for s in cands:
        c0 = counts[:s+1].sum(); c1 = counts[s+1:].sum()
        if not (c0 > 0 and c1 > 0):
            continue
        m0 = (counts[:s+1] * x[:s+1]).sum() / c0
        m1 = (counts[s+1:] * x[s+1:]).sum() / c1
        P0 = c0 / T; P1 = c1 / T
        out[s] = float(P0 * P1 * (m0 - m1) ** 2 / var)
    return out

def main():
    try:
        d = json.loads(Path('input.json').read_text(encoding='utf-8'))
        e = np.array(d['bin_edges'], dtype=float)
        B = len(e) - 1
        tiles = d['tiles']
        if B < 1:
            return invalid()
        for t in tiles:
            if len(t['counts']) != B or min(t['counts']) < 0 or t['valid_pixels'] > t['tile_pixels']:
                return invalid()
    except Exception:
        return invalid()
    x = (e[:-1] + e[1:]) / 2
    lo, hi = d['threshold_range']
    cands = [s for s in range(B - 1) if lo <= e[s+1] <= hi]
    cut = d['bmax_cutoff']
    bm = []; sel = []
    pooled = np.zeros(B)
    for i, t in enumerate(tiles):
        v = None
        if 2 * t['valid_pixels'] >= t['tile_pixels']:
            c = np.array(t['counts'], dtype=float)
            r = etas(c, x, cands)
            if r:
                v = max(r.values())
        bm.append(v)
        if v is not None and v > cut:
            sel.append(i)
            pooled += np.array(t['counts'], dtype=float)
    if not sel:
        write({'status':'NO_BIMODAL_TILE','tile_bmax':bm,'selected_tiles':[],'split_index':None,'threshold':None,'criterion':None})
        return
    r = etas(pooled, x, cands)
    if not r:
        write({'status':'NO_BIMODAL_TILE','tile_bmax':bm,'selected_tiles':[],'split_index':None,'threshold':None,'criterion':None})
        return
    mx = max(r.values())
    s = min(k for k, v in r.items() if v >= mx - 1e-12)
    write({'status':'OK','tile_bmax':bm,'selected_tiles':sel,'split_index':int(s),'threshold':float(e[s+1]),'criterion':r[s]})

main()
