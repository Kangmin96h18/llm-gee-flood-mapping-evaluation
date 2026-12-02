import json
import numpy as np
from pathlib import Path

def eta_all(c, x, cands):
    # returns list of (s, eta) defined
    tot = c.sum()
    if tot <= 0 or np.count_nonzero(c > 0) < 2:
        return []
    mu = (c * x).sum() / tot
    var = (c * (x - mu) ** 2).sum() / tot
    if var <= 0:
        return []
    out = []
    for s in cands:
        n0 = c[:s + 1].sum()
        n1 = c[s + 1:].sum()
        if n0 <= 0 or n1 <= 0:
            continue
        m0 = (c[:s + 1] * x[:s + 1]).sum() / n0
        m1 = (c[s + 1:] * x[s + 1:]).sum() / n1
        p0 = n0 / tot
        p1 = n1 / tot
        out.append((s, p0 * p1 * (m0 - m1) ** 2 / var))
    return out

def invalid():
    Path('result.json').write_text(json.dumps({"status": "INVALID_INPUT", "tile_bmax": None, "selected_tiles": None, "split_index": None, "threshold": None, "criterion": None}), encoding='utf-8')

def main():
    d = json.loads(Path('input.json').read_text(encoding='utf-8'))
    try:
        e = np.array(d['bin_edges'], float)
        B = len(e) - 1
        tiles = d['tiles']
        for t in tiles:
            if len(t['counts']) != B or any(v < 0 for v in t['counts']) or t['valid_pixels'] > t['tile_pixels']:
                return invalid()
        if B < 1:
            return invalid()
    except Exception:
        return invalid()
    x = (e[:-1] + e[1:]) / 2
    lo, hi = d['threshold_range']
    cands = [s for s in range(B - 1) if lo <= e[s + 1] <= hi]
    cut = d['bmax_cutoff']
    bm = []
    sel = []
    pooled = np.zeros(B)
    for i, t in enumerate(tiles):
        c = np.array(t['counts'], float)
        b = None
        if 2 * t['valid_pixels'] >= t['tile_pixels']:
            r = eta_all(c, x, cands)
            if r:
                b = float(max(v for _, v in r))
        bm.append(b)
        if b is not None and b > cut:
            sel.append(i)
            pooled += c
    res = {"status": "NO_BIMODAL_TILE", "tile_bmax": bm, "selected_tiles": [], "split_index": None, "threshold": None, "criterion": None}
    if sel:
        r = eta_all(pooled, x, cands)
        if r:
            m = max(v for _, v in r)
            s, v = next((s, v) for s, v in r if v >= m - 1e-12)
            res.update(status="OK", selected_tiles=sel, split_index=int(s), threshold=float(e[s + 1]), criterion=float(v))
        else:
            res["selected_tiles"] = sel
    Path('result.json').write_text(json.dumps(res, allow_nan=False), encoding='utf-8')

main()
