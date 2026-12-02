
import json

TOL = 1e-12

def eta_spectrum(counts, centres, cands):
    total = float(sum(counts))
    if total <= 0.0:
        return []
    if sum(1 for c in counts if c > 0) < 2:
        return []
    muT = sum(c*x for c, x in zip(counts, centres)) / total
    sig = sum(c*(x-muT)**2 for c, x in zip(counts, centres)) / total
    if sig <= 0.0:
        return []
    res = []
    for s in cands:
        w0 = sum(counts[:s+1]); w1 = total - w0
        if w0 == 0 or w1 == 0:
            continue
        m0 = sum(c*x for c,x in zip(counts[:s+1], centres[:s+1]))/w0
        m1 = sum(c*x for c,x in zip(counts[s+1:], centres[s+1:]))/w1
        res = res + [(s, (w0/total)*(w1/total)*(m0-m1)**2/sig)]
    return res

def tile_bmax_one(t, centres, cands):
    counts = t["counts"]; vp = t["valid_pixels"]; tp = t["tile_pixels"]
    if 2*vp < tp or not cands:
        return None
    spec = eta_spectrum(counts, centres, cands)
    if not spec:
        return None
    return max(e for (s1, e) in spec)

def solve(data):
    edges = data["bin_edges"]; B = len(edges)-1
    centres = [0.5*(edges[i]+edges[i+1]) for i in range(B)]
    lo, hi = data["threshold_range"]
    cands = [s for s in range(B-1) if lo <= edges[s+1] <= hi]
    cutoff = data["bmax_cutoff"]
    bmaxes = [tile_bmax_one(t, centres, cands) for t in data["tiles"]]
    selected = [i for i, b in enumerate(bmaxes) if b is not None and b > cutoff]
    if not selected:
        return {"status": "NO_BIMODAL_TILE", "tile_bmax": bmaxes, "selected_tiles": [],
                "split_index": None, "threshold": None, "criterion": None}
    pooled = [sum(data["tiles"][i]["counts"][k] for i in selected) for k in range(B)]
    spec = eta_spectrum(pooled, centres, cands)
    eta_max = max(e for (s2, e) in spec)
    best = [ (s3,e) for (s3,e) in spec if e >= eta_max - TOL ][0]
    return {"status": "OK", "tile_bmax": bmaxes, "selected_tiles": selected,
            "split_index": best[0], "threshold": edges[best[0]+1], "criterion": best[1]}

ex1 = {"bin_edges": [0,1,2,3,4,5,6,7,8],
       "tiles": [{"counts": [10,10,10,0,0,10,10,10], "valid_pixels": 60, "tile_pixels": 100},
                 {"counts": [5,15,30,50,30,15,5,1], "valid_pixels": 151, "tile_pixels": 160}],
       "bmax_cutoff": 0.7, "threshold_range": [1,7]}
ex2 = {"bin_edges": [0,1,2,3,4,5,6,7,8],
       "tiles": [{"counts": [5,15,30,50,30,15,5,1], "valid_pixels": 151, "tile_pixels": 160}],
       "bmax_cutoff": 0.7, "threshold_range": [1,7]}
ex3 = {"bin_edges": [0,1,2,3,4], "tiles": [
        {"counts":[10,0,0,10],"valid_pixels":4,"tile_pixels":100},
        {"counts":[10,0,0,10],"valid_pixels":20,"tile_pixels":20}],
       "bmax_cutoff":0.5,"threshold_range":[0,4]}
ex4 = {"bin_edges": [0,1,2,3], "tiles":[{"counts":[5,0,0],"valid_pixels":5,"tile_pixels":5}],
       "bmax_cutoff":0.5,"threshold_range":[0,3]}
print(json.dumps(solve(ex1)))
print(json.dumps(solve(ex2)))
print(json.dumps(solve(ex3)))
print(json.dumps(solve(ex4)))
