import numpy as np, math, json

edges = [float(i) for i in range(9)]
B = len(edges) - 1
centers = np.array([(edges[i]+edges[i+1])/2.0 for i in range(B)])
lo, hi = 1.0, 7.0
cand = [s for s in range(B-1) if lo <= edges[s+1] <= hi]

def eta(counts):
    counts = np.asarray(counts, dtype=float)
    total = float(counts.sum())
    if total <= 0.0: return None
    if int((counts > 0.0).sum()) < 2: return None
    totx = float(counts.dot(centers))
    mu = totx/total
    var = float(counts.dot((centers-mu)**2))/total
    if var <= 0.0: return None
    cum = np.concatenate(([0.0], np.cumsum(counts)))
    cumx = np.concatenate(([0.0], np.cumsum(counts*centers)))
    out = []
    for s in cand:
        c0 = float(cum[s+1]); c1 = total - c0
        if c0 <= 0.0 or c1 <= 0.0: continue
        m0 = float(cumx[s+1])/c0; m1 = (totx - float(cumx[s+1]))/c1
        out.append([s, (c0/total)*(c1/total)*(m0-m1)**2/var])
    return out

bimodal = [50,60,55,2,1,45,60,50]
unimodal = [1,10,40,80,40,10,1,0]
res = {"cand": cand, "bimodal": eta(bimodal), "unimodal": eta(unimodal),
       "zero": eta([0]*8), "onebin": eta([0,0,5,0,0,0,0,0]),
       "pooled": eta(np.array(bimodal)+np.array(unimodal))}
print(json.dumps(res))
