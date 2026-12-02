import json
import numpy as np

def write(o):
    with open("result.json","w",encoding="utf-8") as f:
        json.dump(o,f,allow_nan=False)

def invalid():
    write({"status":"INVALID_INPUT","tile_bmax":None,"selected_tiles":None,"split_index":None,"threshold":None,"criterion":None})

def etas(c, x, cands):
    # returns dict s->eta (defined only)
    tot = c.sum()
    if not tot > 0 or np.count_nonzero(c > 0) < 2:
        return {}
    mu = (c*x).sum()/tot
    var = (c*(x-mu)**2).sum()/tot
    if not var > 0:
        return {}
    out = {}
    for s in cands:
        c0 = c[:s+1].sum(); c1 = c[s+1:].sum()
        if c0 <= 0 or c1 <= 0:
            continue
        m0 = (c[:s+1]*x[:s+1]).sum()/c0
        m1 = (c[s+1:]*x[s+1:]).sum()/c1
        p0 = c0/tot; p1 = c1/tot
        out[s] = p0*p1*(m0-m1)**2/var
    return out

def main():
    try:
        d = json.load(open("input.json",encoding="utf-8"))
        e = np.array(d["bin_edges"],float)
        B = len(e)-1
        tiles = d["tiles"]
        lo, hi = d["threshold_range"]
        cut = d["bmax_cutoff"]
        if B < 1: return invalid()
        cs = []
        for t in tiles:
            c = np.array(t["counts"],float)
            if c.shape != (B,) or (c < 0).any() or not np.isfinite(c).all(): return invalid()
            if t["valid_pixels"] > t["tile_pixels"] or t["valid_pixels"] < 0 or t["tile_pixels"] <= 0: return invalid()
            cs.append(c)
    except Exception:
        return invalid()
    x = (e[:-1]+e[1:])/2
    cands = [s for s in range(B-1) if lo <= e[s+1] <= hi]
    bm = []; sel = []
    for i,t in enumerate(tiles):
        v = None
        if 2*t["valid_pixels"] >= t["tile_pixels"]:
            r = etas(cs[i], x, cands)
            if r: v = float(max(r.values()))
        bm.append(v)
        if v is not None and v > cut: sel.append(i)
    if not sel:
        write({"status":"NO_BIMODAL_TILE","tile_bmax":bm,"selected_tiles":[],"split_index":None,"threshold":None,"criterion":None})
        return
    pooled = np.sum([cs[i] for i in sel],axis=0)
    r = etas(pooled, x, cands)
    if not r:
        write({"status":"NO_BIMODAL_TILE","tile_bmax":bm,"selected_tiles":[],"split_index":None,"threshold":None,"criterion":None})
        return
    mx = max(r.values())
    s = min(k for k,v in r.items() if v >= mx-1e-12)
    write({"status":"OK","tile_bmax":bm,"selected_tiles":sel,"split_index":int(s),"threshold":float(e[s+1]),"criterion":float(r[s])})

main()
