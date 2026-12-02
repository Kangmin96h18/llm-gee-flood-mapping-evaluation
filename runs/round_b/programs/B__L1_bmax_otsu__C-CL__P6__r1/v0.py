import json
import numpy as np
from pathlib import Path

def eta_all(counts, x, cand):
    total = counts.sum()
    if total <= 0 or np.count_nonzero(counts > 0) < 2:
        return {}
    mu = (counts * x).sum() / total
    var = (counts * (x - mu) ** 2).sum() / total
    if var <= 0:
        return {}
    c = np.cumsum(counts)
    cx = np.cumsum(counts * x)
    out = {}
    for s in cand:
        n0 = c[s]; n1 = total - n0
        if n0 <= 0 or n1 <= 0:
            continue
        m0 = cx[s] / n0
        m1 = (cx[-1] - cx[s]) / n1
        out[s] = (n0 / total) * (n1 / total) * (m0 - m1) ** 2 / var
    return out

def main():
    d = json.loads(Path('input.json').read_text(encoding='utf-8'))
    def write(r):
        Path('result.json').write_text(json.dumps(r, allow_nan=False), encoding='utf-8')
    inv = {'status': 'INVALID_INPUT', 'tile_bmax': None, 'selected_tiles': None,
           'split_index': None, 'threshold': None, 'criterion': None}
    try:
        e = np.array(d['bin_edges'], float)
        B = len(e) - 1
        tiles = d['tiles']
        for t in tiles:
            if len(t['counts']) != B or any(c < 0 for c in t['counts']) or t['valid_pixels'] > t['tile_pixels']:
                write(inv); return
        cut = d['bmax_cutoff']
        lo, hi = d['threshold_range']
    except Exception:
        write(inv); return
    x = (e[:-1] + e[1:]) / 2
    cand = [s for s in range(B - 1) if lo <= e[s + 1] <= hi]
    bm = []; sel = []
    pooled = np.zeros(B)
    for i, t in enumerate(tiles):
        v = None
        if 2 * t['valid_pixels'] >= t['tile_pixels']:
            cn = np.array(t['counts'], float)
            r = eta_all(cn, x, cand)
            if r:
                v = float(max(r.values()))
        bm.append(v)
        if v is not None and v > cut:
            sel.append(i)
            pooled += np.array(t['counts'], float)
    res = {'status': 'NO_BIMODAL_TILE', 'tile_bmax': bm, 'selected_tiles': [],
           'split_index': None, 'threshold': None, 'criterion': None}
    if sel:
        r = eta_all(pooled, x, cand)
        if r:
            m = max(r.values())
            s = min(k for k, v in r.items() if v >= m - 1e-12)
            res.update(status='OK', selected_tiles=sel, split_index=int(s),
                       threshold=float(e[s + 1]), criterion=float(r[s]))
    write(res)

main()
