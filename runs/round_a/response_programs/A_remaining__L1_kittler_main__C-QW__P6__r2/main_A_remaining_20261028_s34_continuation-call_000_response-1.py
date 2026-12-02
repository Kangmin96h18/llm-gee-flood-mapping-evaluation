
import math

def kittler(edges, counts):
    b = len(counts)
    total = math.fsum(counts)
    if not (total > 0.0):
        return ('NO_VALID_SPLIT', None, None, None)
    centers = [0.5 * (edges[i] + edges[i + 1]) for i in range(b)]
    mu_all = math.fsum(c * x for c, x in zip(counts, centers)) / total
    s0 = [0.0]*(b+1); s1 = [0.0]*(b+1); s2 = [0.0]*(b+1); npos = [0]*(b+1)
    for i in range(b):
        c = counts[i]; dx = centers[i] - mu_all
        s0[i+1] = s0[i] + c
        s1[i+1] = s1[i] + c*dx
        s2[i+1] = s2[i] + c*dx*dx
        npos[i+1] = npos[i] + (1 if c > 0.0 else 0)
    cands = []
    for s in range(b-1):
        n0 = s0[s+1]; n1 = s0[b] - s0[s+1]
        if not (n0 > 0.0) or not (n1 > 0.0): continue
        if npos[s+1] < 2 or (npos[b] - npos[s+1]) < 2: continue
        m0 = s1[s+1]/n0; m1 = (s1[b]-s1[s+1])/n1
        v0 = s2[s+1]/n0 - m0*m0
        v1 = (s2[b]-s2[s+1])/n1 - m1*m1
        if not (v0 > 0.0) or not (v1 > 0.0): continue
        p0 = n0/total; p1 = n1/total
        j = 1.0 + 2.0*(p0*0.5*math.log(v0) + p1*0.5*math.log(v1)) - 2.0*(p0*math.log(p0) + p1*math.log(p1))
        if math.isfinite(j): cands.append((s, j))
    if not cands:
        return ('NO_VALID_SPLIT', None, None, None)
    jmin = min(j for _, j in cands)
    chosen = next(s for s, j in cands if j <= jmin + 1e-12)
    jch = dict(cands)[chosen]
    return ('OK', chosen, edges[chosen+1], jch)

print(kittler([0,1,2,3,4],[1,2,3,4]))
print(kittler([0,1,2,3,4],[0,0,0,0]))
print(kittler([0,1,2,3],[0,5,0]))
print(kittler([0,1],[3]))
# bimodal sanity: two tight clusters
import random
edges = [float(i) for i in range(21)]
counts = [100 if i in (4,5) else (0.5 if 2<=i<=8 else 0) for i in range(20)]
counts = [100*math.exp(-0.5*((i-4)/1.0)**2) + 100*math.exp(-0.5*((i-15)/1.0)**2) for i in range(20)]
print(kittler(edges, counts))
