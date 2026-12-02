import json
import numpy as np
from pathlib import Path

def eta_all(c, x, cands):
    # returns list of eta for candidates (None if undefined)
    tot = c.sum()
    if tot <= 0 or np.count_nonzero(c > 0) < 2:
        return None
    mu = (c * x).sum() / tot
    var = (c * (x - mu) ** 2).sum() / tot
    if var <= 0:
        return None
    out = {}
    for s in cands:
        c0 = c[:s+1].sum(); c1 = c[s+1:].sum()
        if c0 <= 0 or c1 <= 0:
            continue
        m0 = (c[:s+1] * x[:s+1]).sum() / c0
        m1 = (c[s+1:] * x[s+1:]).sum() / c1
        p0 = c0 / tot; p1 = c1 / tot
        out[s] = p0 * p1 * (m0 - m1) ** 2 / var
    return out

def write(r):
    Path('result.json').write_text(json.dumps(r, allow_nan=False), encoding='utf-8')

def invalid():
    write({"status": "INVALID_INPUT", "tile_bmax": None, "selected_tiles": None,
           "split_index": None, "threshold": None, "criterion": None})

def main():
    d = json.loads(Path('input.json').read_text(encoding='utf-8'))
    try:
        edges = np.array(d['bin_edges'], dtype=float)
        B = len(edges) - 1
        tiles = d['tiles']
        for t in tiles:
            if len(t['counts']) != B or any(v < 0 for v in t['counts']) or t['valid_pixels'] > t['tile_pixels']:
                return invalid()
        cutoff = d['bmax_cutoff']
        lo, hi = d['threshold_range']
    except Exception:
        return invalid()
    x = (edges[:-1] + edges[1:]) / 2
    cands = [s for s in range(B - 1) if lo <= edges[s+1] <= hi]
    bm = []; sel = []
    pooled = np.zeros(B)
    for i, t in enumerate(tiles):
        v = None
        if 2 * t['valid_pixels'] >= t['tile_pixels']:
            c = np.array(t['counts'], dtype=float)
            e = eta_all(c, x, cands)
            if e:
                v = float(max(e.values()))
        bm.append(v)
        if v is not None and v > cutoff:
            sel.append(i)
            pooled += np.array(t['counts'], dtype=float)
    if not sel:
        write({"status": "NO_BIMODAL_TILE", "tile_bmax": bm, "selected_tiles": [],
               "split_index": None, "threshold": None, "criterion": None})
        return
    e = eta_all(pooled, x, cands)
    if not e:
        write({"status": "NO_BIMODAL_TILE", "tile_bmax": bm, "selected_tiles": [],
               "split_index": None, "threshold": None, "criterion": None})
        return
    mx = max(e.values())
    s = min(k for k, v in e.items() if v >= mx - 1e-12)
    write({"status": "OK", "tile_bmax": bm, "selected_tiles": sel,
           "split_index": int(s), "threshold": float(edges[s+1]), "criterion": float(e[s])})

main()
