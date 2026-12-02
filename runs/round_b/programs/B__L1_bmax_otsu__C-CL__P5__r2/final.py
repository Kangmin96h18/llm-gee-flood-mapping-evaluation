import json
import numpy as np
from pathlib import Path

def eta_all(c, x, cands):
    # returns list of (s, eta) for defined candidates; None if histogram undefined
    tot = c.sum()
    if tot <= 0 or np.count_nonzero(c > 0) < 2:
        return None
    mu = (c * x).sum() / tot
    var = (c * (x - mu) ** 2).sum() / tot
    if var <= 0:
        return None
    out = []
    for s in cands:
        c0 = c[:s + 1]; c1 = c[s + 1:]
        t0 = c0.sum(); t1 = c1.sum()
        if t0 <= 0 or t1 <= 0:
            continue
        m0 = (c0 * x[:s + 1]).sum() / t0
        m1 = (c1 * x[s + 1:]).sum() / t1
        out.append((s, (t0 / tot) * (t1 / tot) * (m0 - m1) ** 2 / var))
    return out

def main():
    d = json.loads(Path('input.json').read_text(encoding='utf-8'))
    try:
        e = np.array(d['bin_edges'], float)
        B = len(e) - 1
        tiles = d['tiles']
        for t in tiles:
            if len(t['counts']) != B or any(v < 0 for v in t['counts']) or t['valid_pixels'] > t['tile_pixels']:
                raise ValueError
        if B < 1:
            raise ValueError
    except Exception:
        Path('result.json').write_text(json.dumps({"status": "INVALID_INPUT", "tile_bmax": None, "selected_tiles": None, "split_index": None, "threshold": None, "criterion": None}))
        return
    x = (e[:-1] + e[1:]) / 2
    lo, hi = d['threshold_range']
    cands = [s for s in range(B - 1) if lo <= e[s + 1] <= hi]
    cut = d['bmax_cutoff']
    bm = []; sel = []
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
            sel.append(i); pooled += c
    res = {"status": "NO_BIMODAL_TILE", "tile_bmax": bm, "selected_tiles": [],
           "split_index": None, "threshold": None, "criterion": None}
    if sel:
        r = eta_all(pooled, x, cands)
        if r:
            mx = max(v for _, v in r)
            for s, v in r:
                if v >= mx - 1e-12:
                    res.update(status="OK", selected_tiles=sel, split_index=int(s),
                               threshold=float(e[s + 1]), criterion=float(v))
                    break
    Path('result.json').write_text(json.dumps(res, allow_nan=False), encoding='utf-8')

main()
