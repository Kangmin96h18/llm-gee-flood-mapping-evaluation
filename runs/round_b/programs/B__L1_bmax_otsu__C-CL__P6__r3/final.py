import json, math
import numpy as np

def eta_all(counts, x, cands):
    tot = counts.sum()
    if tot <= 0 or np.count_nonzero(counts > 0) < 2:
        return {}
    mu = (counts * x).sum() / tot
    var = (counts * (x - mu) ** 2).sum() / tot
    if var <= 0:
        return {}
    out = {}
    for s in cands:
        c0 = counts[:s + 1].sum()
        c1 = counts[s + 1:].sum()
        if c0 <= 0 or c1 <= 0:
            continue
        m0 = (counts[:s + 1] * x[:s + 1]).sum() / c0
        m1 = (counts[s + 1:] * x[s + 1:]).sum() / c1
        p0 = c0 / tot
        p1 = c1 / tot
        out[s] = float(p0 * p1 * (m0 - m1) ** 2 / var)
    return out

def invalid():
    return {"status": "INVALID_INPUT", "tile_bmax": None, "selected_tiles": None,
            "split_index": None, "threshold": None, "criterion": None}

def run(d):
    edges = np.array(d['bin_edges'], dtype=float)
    B = len(edges) - 1
    tiles = d['tiles']
    if B < 1:
        return invalid()
    for t in tiles:
        if len(t['counts']) != B or any(c < 0 for c in t['counts']) or t['valid_pixels'] > t['tile_pixels']:
            return invalid()
    x = (edges[:-1] + edges[1:]) / 2
    lo, hi = d['threshold_range']
    cands = [s for s in range(B - 1) if lo <= edges[s + 1] <= hi]
    cut = d['bmax_cutoff']
    bm = []
    sel = []
    pooled = np.zeros(B)
    for i, t in enumerate(tiles):
        v = None
        if 2 * t['valid_pixels'] >= t['tile_pixels']:
            c = np.array(t['counts'], dtype=float)
            e = eta_all(c, x, cands)
            if e:
                v = max(e.values())
        bm.append(v)
        if v is not None and v > cut:
            sel.append(i)
            pooled += np.array(t['counts'], dtype=float)
    if not sel:
        return {"status": "NO_BIMODAL_TILE", "tile_bmax": bm, "selected_tiles": [],
                "split_index": None, "threshold": None, "criterion": None}
    e = eta_all(pooled, x, cands)
    if not e:
        return {"status": "NO_BIMODAL_TILE", "tile_bmax": bm, "selected_tiles": [],
                "split_index": None, "threshold": None, "criterion": None}
    m = max(e.values())
    s = min(k for k, v in e.items() if v >= m - 1e-12)
    return {"status": "OK", "tile_bmax": bm, "selected_tiles": sel,
            "split_index": int(s), "threshold": float(edges[s + 1]), "criterion": e[s]}

if __name__ == '__main__':
    d = json.load(open('input.json', encoding='utf-8'))
    try:
        r = run(d)
    except (KeyError, TypeError, ValueError):
        r = invalid()
    json.dump(r, open('result.json', 'w', encoding='utf-8'), allow_nan=False)
