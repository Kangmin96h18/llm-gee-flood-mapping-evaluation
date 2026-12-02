import math, json

edges = [float(i) for i in range(9)]
B = len(edges) - 1
centers = [(edges[i]+edges[i+1])/2.0 for i in range(B)]
lo, hi = 1.0, 7.0
cand = [s for s in range(B-1) if lo <= edges[s+1] <= hi]

def eta(counts):
    counts = [float(c) for c in counts]
    total = sum(counts)
    if total <= 0.0:
        return None
    if sum(1 for c in counts if c > 0.0) < 2:
        return None
    totx = sum(c*x for c, x in zip(counts, centers))
    mu = totx/total
    var = sum(c*(x-mu)**2 for c, x in zip(counts, centers))/total
    if var <= 0.0:
        return None
    pairs = []
    for s in cand:
        c0 = sum(counts[:s+1])
        c1 = total - c0
        if c0 > 0.0 and c1 > 0.0:
            m0 = sum(c*x for c, x in zip(counts[:s+1], centers[:s+1]))/c0
            m1 = sum(c*x for c, x in zip(counts[s+1:], centers[s+1:]))/c1
            pairs = pairs + [[s, (c0/total)*(c1/total)*(m0-m1)**2/var]]
    return pairs

bimodal = [50,60,55,2,1,45,60,50]
unimodal = [1,10,40,80,40,10,1,0]
print(json.dumps({"cand": cand,
                  "bimodal": eta(bimodal),
                  "unimodal": eta(unimodal),
                  "zero": eta([0]*8),
                  "onebin": eta([0,0,5,0,0,0,0,0])}))
