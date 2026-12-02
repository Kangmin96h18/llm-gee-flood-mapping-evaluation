import json, math
import numpy as np

def eta(c, x, cands):
    # returns list of (s, eta) for defined candidates; None if hist undefined
    tot = c.sum()
    if tot <= 0 or np.count_nonzero(c > 0) < 2:
        return None
    mu = (c * x).sum() / tot
    var = (c * (x - mu) ** 2).sum() / tot
    if var <= 0:
        return None
    out = []
    for s in cands:
        c0 = c[:s+1].sum(); c1 = c[s+1:].sum()
        if c0 <= 0 or c1 <= 0:
            continue
        m0 = (c[:s+1] * x[:s+1]).sum() / c0
        m1 = (c[s+1:] * x[s+1:]).sum() / c1
        p0 = c0 / tot; p1 = c1 / tot
        out.append((s, p0 * p1 * (m0 - m1) ** 2 / var))
    return out

def write(o):
    with open("result.json", "w", encoding="utf-8") as f:
        json.dump(o, f)

def invalid():
    write({"status": "INVALID_INPUT", "tile_bmax": None, "selected_tiles": None,
           "split_index": None, "threshold": None, "criterion": None})

def main():
    try:
        d = json.load(open("input.json", encoding="utf-8"))
        e = np.array(d["bin_edges"], float)
        B = len(e) - 1
        tiles = d["tiles"]
        cut = float(d["bmax_cutoff"])
        lo, hi = d["threshold_range"]
        if B < 1:
            return invalid()
        cl = []
        for t in tiles:
            c = np.array(t["counts"], float)
            if len(c) != B or (c < 0).any() or not np.isfinite(c).all():
                return invalid()
            if t["valid_pixels"] > t["tile_pixels"] or t["valid_pixels"] < 0 or t["tile_pixels"] <= 0:
                return invalid()
            cl.append(c)
    except Exception:
        return invalid()
    x = (e[:-1] + e[1:]) / 2
    cands = [s for s in range(B - 1) if lo <= e[s+1] <= hi]
    bm = []; sel = []
    for i, t in enumerate(tiles):
        v = None
        if 2 * t["valid_pixels"] >= t["tile_pixels"]:
            r = eta(cl[i], x, cands)
            if r:
                v = float(max(a for _, a in r))
        bm.append(v)
        if v is not None and v > cut:
            sel.append(i)
    if not sel:
        return write({"status": "NO_BIMODAL_TILE", "tile_bmax": bm, "selected_tiles": [],
                      "split_index": None, "threshold": None, "criterion": None})
    pooled = np.sum([cl[i] for i in sel], axis=0)
    r = eta(pooled, x, cands)
    if not r:
        return write({"status": "NO_BIMODAL_TILE", "tile_bmax": bm, "selected_tiles": [],
                      "split_index": None, "threshold": None, "criterion": None})
    mx = max(a for _, a in r)
    s, a = next((s, a) for s, a in r if a >= mx - 1e-12)
    write({"status": "OK", "tile_bmax": bm, "selected_tiles": sel,
           "split_index": int(s), "threshold": float(e[s+1]), "criterion": float(a)})

main()
