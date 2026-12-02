import json
import numpy as np
from pathlib import Path


def etas(counts, x, cand):
    # returns list of (s, eta) for defined candidates; None if histogram undefined
    tot = counts.sum()
    if tot <= 0 or np.count_nonzero(counts > 0) < 2:
        return None
    mu = (counts * x).sum() / tot
    xc = x - mu
    var = (counts * xc * xc).sum() / tot
    if var <= 0:
        return None
    cc = np.cumsum(counts)
    cs = np.cumsum(counts * xc)
    out = []
    for s in cand:
        c0 = cc[s]
        c1 = tot - c0
        if c0 <= 0 or c1 <= 0:
            continue
        m0 = cs[s] / c0
        m1 = (cs[-1] - cs[s]) / c1
        p0 = c0 / tot
        p1 = c1 / tot
        out.append((s, float(p0 * p1 * (m0 - m1) ** 2 / var)))
    return out


def invalid():
    return {"status": "INVALID_INPUT", "tile_bmax": None, "selected_tiles": None,
            "split_index": None, "threshold": None, "criterion": None}


def main():
    try:
        d = json.loads(Path('input.json').read_text(encoding='utf-8'))
        edges = np.array(d['bin_edges'], dtype=float)
        B = len(edges) - 1
        tiles = d['tiles']
        ok = B >= 1
        for t in tiles:
            if len(t['counts']) != B or t['valid_pixels'] > t['tile_pixels']:
                ok = False
            if any(c < 0 for c in t['counts']):
                ok = False
        if not ok:
            res = invalid()
            Path('result.json').write_text(json.dumps(res, allow_nan=False), encoding='utf-8')
            return
    except Exception:
        Path('result.json').write_text(json.dumps(invalid()), encoding='utf-8')
        return
    cutoff = float(d['bmax_cutoff'])
    lo, hi = d['threshold_range']
    x = (edges[:-1] + edges[1:]) / 2
    cand = [s for s in range(B - 1) if lo <= edges[s + 1] <= hi]
    bm = []
    sel = []
    pooled = np.zeros(B)
    for i, t in enumerate(tiles):
        b = None
        if 2 * t['valid_pixels'] >= t['tile_pixels']:
            c = np.array(t['counts'], dtype=float)
            r = etas(c, x, cand)
            if r:
                b = max(e for _, e in r)
        bm.append(b)
        if b is not None and b > cutoff:
            sel.append(i)
            pooled += np.array(t['counts'], dtype=float)
    res = {"status": "NO_BIMODAL_TILE", "tile_bmax": bm, "selected_tiles": [],
           "split_index": None, "threshold": None, "criterion": None}
    if sel:
        r = etas(pooled, x, cand)
        if r:
            m = max(e for _, e in r)
            for s, e in r:
                if e >= m - 1e-12:
                    res.update(status="OK", selected_tiles=sel, split_index=int(s),
                               threshold=float(edges[s + 1]), criterion=float(e))
                    break
    Path('result.json').write_text(json.dumps(res, allow_nan=False), encoding='utf-8')


main()
