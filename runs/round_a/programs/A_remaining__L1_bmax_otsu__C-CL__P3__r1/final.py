import json
from pathlib import Path
import numpy as np


def eta_all(counts, x, cand):
    """Return list of (s, eta) for defined candidates."""
    n = counts.sum()
    if not n > 0 or np.count_nonzero(counts > 0) < 2:
        return []
    mu = (counts * x).sum() / n
    var = (counts * (x - mu) ** 2).sum() / n
    if not var > 0:
        return []
    cc = np.cumsum(counts)
    cx = np.cumsum(counts * x)
    out = []
    for s in cand:
        n0 = cc[s]
        n1 = n - n0
        if n0 <= 0 or n1 <= 0:
            continue
        m0 = cx[s] / n0
        m1 = (cx[-1] - cx[s]) / n1
        e = (n0 / n) * (n1 / n) * (m0 - m1) ** 2 / var
        out.append((s, float(e)))
    return out


def write(res):
    Path('result.json').write_text(json.dumps(res, allow_nan=False), encoding='utf-8')


def invalid():
    write({'status': 'INVALID_INPUT', 'tile_bmax': None, 'selected_tiles': None,
           'split_index': None, 'threshold': None, 'criterion': None})


def main():
    try:
        d = json.loads(Path('input.json').read_text(encoding='utf-8'))
        edges = np.array(d['bin_edges'], dtype=float)
        B = len(edges) - 1
        tiles = d['tiles']
        lo, hi = d['threshold_range']
        cutoff = float(d['bmax_cutoff'])
        if B < 1 or not tiles:
            return invalid()
        parsed = []
        for t in tiles:
            c = np.array(t['counts'], dtype=float)
            vp, tp = t['valid_pixels'], t['tile_pixels']
            if c.shape != (B,) or (c < 0).any() or not np.isfinite(c).all() or vp > tp or vp < 0 or tp <= 0:
                return invalid()
            parsed.append((c, vp, tp))
    except Exception:
        return invalid()
    x = (edges[:-1] + edges[1:]) / 2
    cand = [s for s in range(B - 1) if lo <= edges[s + 1] <= hi]
    bmax = []
    sel = []
    pooled = np.zeros(B)
    for i, (c, vp, tp) in enumerate(parsed):
        b = None
        if 2 * vp >= tp:
            r = eta_all(c, x, cand)
            if r:
                b = max(e for _, e in r)
        bmax.append(b)
        if b is not None and b > cutoff:
            sel.append(i)
            pooled += c
    res = {'status': 'NO_BIMODAL_TILE', 'tile_bmax': bmax, 'selected_tiles': [],
           'split_index': None, 'threshold': None, 'criterion': None}
    if sel:
        r = eta_all(pooled, x, cand)
        if r:
            emax = max(e for _, e in r)
            for s, e in r:
                if e >= emax - 1e-12:
                    res.update(status='OK', selected_tiles=sel, split_index=int(s),
                               threshold=float(edges[s + 1]), criterion=float(e))
                    break
    write(res)


if __name__ == '__main__':
    main()
