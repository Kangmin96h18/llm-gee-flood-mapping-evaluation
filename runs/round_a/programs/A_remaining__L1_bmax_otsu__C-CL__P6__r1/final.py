import json, math
import numpy as np
from pathlib import Path

def write(r):
    Path('result.json').write_text(json.dumps(r, allow_nan=False), encoding='utf-8')

def invalid():
    write({'status':'INVALID_INPUT','tile_bmax':None,'selected_tiles':None,'split_index':None,'threshold':None,'criterion':None})

def etas(counts, x, splits):
    # returns dict s->eta or None; None whole if undefined
    total = counts.sum()
    if total <= 0 or np.count_nonzero(counts > 0) < 2:
        return {}
    mu = (counts * x).sum() / total
    var = (counts * (x - mu) ** 2).sum() / total
    if not var > 0:
        return {}
    out = {}
    cc = np.cumsum(counts)
    cm = np.cumsum(counts * x)
    tm = cm[-1]
    for s in splits:
        n0 = cc[s]; n1 = total - n0
        if n0 <= 0 or n1 <= 0:
            continue
        m0 = cm[s] / n0
        m1 = (tm - cm[s]) / n1
        out[s] = (n0 / total) * (n1 / total) * (m0 - m1) ** 2 / var
    return out

def main():
    try:
        d = json.loads(Path('input.json').read_text(encoding='utf-8'))
        edges = np.array(d['bin_edges'], float)
        B = len(edges) - 1
        tiles = d['tiles']
        if B < 1 or np.any(np.diff(edges) <= 0):
            return invalid()
        for t in tiles:
            if len(t['counts']) != B or any(c < 0 for c in t['counts']):
                return invalid()
            if t['valid_pixels'] > t['tile_pixels']:
                return invalid()
    except Exception:
        return invalid()
    cutoff = d['bmax_cutoff']
    lo, hi = d['threshold_range']
    x = (edges[:-1] + edges[1:]) / 2
    splits = [s for s in range(B - 1) if lo <= edges[s + 1] <= hi]
    bm = []; sel = []
    pooled = np.zeros(B)
    for i, t in enumerate(tiles):
        v = None
        if 2 * t['valid_pixels'] >= t['tile_pixels']:
            c = np.array(t['counts'], float)
            e = etas(c, x, splits)
            if e:
                v = float(max(e.values()))
        bm.append(v)
        if v is not None and v > cutoff:
            sel.append(i)
            pooled += np.array(t['counts'], float)
    if not sel:
        write({'status':'NO_BIMODAL_TILE','tile_bmax':bm,'selected_tiles':[],'split_index':None,'threshold':None,'criterion':None})
        return
    e = etas(pooled, x, splits)
    if not e:
        write({'status':'NO_BIMODAL_TILE','tile_bmax':bm,'selected_tiles':[],'split_index':None,'threshold':None,'criterion':None})
        return
    mx = max(e.values())
    s = min(k for k, v in e.items() if v >= mx - 1e-12)
    write({'status':'OK','tile_bmax':bm,'selected_tiles':sel,'split_index':int(s),'threshold':float(edges[s + 1]),'criterion':float(e[s])})

main()
