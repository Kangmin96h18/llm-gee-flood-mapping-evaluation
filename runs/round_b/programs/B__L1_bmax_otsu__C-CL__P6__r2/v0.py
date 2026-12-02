import json
import numpy as np
from pathlib import Path

def eta_all(counts, x, cands):
    total = counts.sum()
    if total <= 0 or np.count_nonzero(counts > 0) < 2:
        return {}
    mu = (counts * x).sum() / total
    var = (counts * (x - mu) ** 2).sum() / total
    if var <= 0:
        return {}
    out = {}
    cs = np.cumsum(counts)
    cx = np.cumsum(counts * x)
    sx = cx[-1]
    for s in cands:
        n0 = cs[s]
        n1 = total - n0
        if n0 <= 0 or n1 <= 0:
            continue
        P0 = n0 / total
        P1 = n1 / total
        m0 = cx[s] / n0
        m1 = (sx - cx[s]) / n1
        out[s] = P0 * P1 * (m0 - m1) ** 2 / var
    return out

def write(res):
    Path('result.json').write_text(json.dumps(res, allow_nan=False), encoding='utf-8')

def invalid():
    write({'status': 'INVALID_INPUT', 'tile_bmax': None, 'selected_tiles': None,
           'split_index': None, 'threshold': None, 'criterion': None})

def main():
    d = json.loads(Path('input.json').read_text(encoding='utf-8'))
    try:
        edges = np.array(d['bin_edges'], dtype=float)
        B = len(edges) - 1
        tiles = d['tiles']
        for t in tiles:
            if len(t['counts']) != B or any(c < 0 for c in t['counts']) or t['valid_pixels'] > t['tile_pixels']:
                return invalid()
        if B < 1:
            return invalid()
    except Exception:
        return invalid()
    x = (edges[:-1] + edges[1:]) / 2
    lo, hi = d['threshold_range']
    cands = [s for s in range(B - 1) if lo <= edges[s + 1] <= hi]
    cut = d['bmax_cutoff']
    bm = []
    sel = []
    pooled = np.zeros(B)
    for i, t in enumerate(tiles):
        c = np.array(t['counts'], dtype=float)
        v = None
        if 2 * t['valid_pixels'] >= t['tile_pixels']:
            e = eta_all(c, x, cands)
            if e:
                v = float(max(e.values()))
        bm.append(v)
        if v is not None and v > cut:
            sel.append(i)
            pooled += c
    if not sel:
        write({'status': 'NO_BIMODAL_TILE', 'tile_bmax': bm, 'selected_tiles': [],
               'split_index': None, 'threshold': None, 'criterion': None})
        return
    e = eta_all(pooled, x, cands)
    if not e:
        write({'status': 'NO_BIMODAL_TILE', 'tile_bmax': bm, 'selected_tiles': [],
               'split_index': None, 'threshold': None, 'criterion': None})
        return
    m = max(e.values())
    s = min(k for k, v in e.items() if v >= m - 1e-12)
    write({'status': 'OK', 'tile_bmax': bm, 'selected_tiles': sel,
           'split_index': int(s), 'threshold': float(edges[s + 1]), 'criterion': float(e[s])})

main()
