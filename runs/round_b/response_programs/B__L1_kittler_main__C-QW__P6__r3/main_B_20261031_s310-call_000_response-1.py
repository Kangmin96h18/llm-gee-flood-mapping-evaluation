import json, math

def kittler(bin_edges, counts):
    B = len(counts)
    if B < 2:
        return None
    edges = [float(e) for e in bin_edges]
    centers = [0.5*(edges[i]+edges[i+1]) for i in range(B)]
    c = [float(v) for v in counts]
    total = math.fsum(c)
    if not (total > 0.0):
        return None
    pre = []
    n = mean = M2 = 0.0
    posc = 0
    for i in range(B):
        cb = c[i]
        if cb > 0.0:
            posc += 1
            xb = centers[i]
            delta = xb - mean
            nn = n + cb
            mn = mean + delta*cb/nn
            M2 = M2 + cb*delta*(xb - mn)
            mean, n = mn, nn
        pre.append((n, mean, M2, posc))
    suf = [None]*B
    n = mean = M2 = 0.0
    posc = 0
    for i in range(B-1, -1, -1):
        cb = c[i]
        if cb > 0.0:
            posc += 1
            xb = centers[i]
            delta = xb - mean
            nn = n + cb
            mn = mean + delta*cb/nn
            M2 = M2 + cb*delta*(xb - mn)
            mean, n = mn, nn
        suf[i] = (n, mean, M2, posc)
    Js = []
    for s in range(B-1):
        n0, _, M20, p0 = pre[s]
        n1, _, M21, p1 = suf[s+1]
        if p0 < 2 or p1 < 2 or n0 <= 0.0 or n1 <= 0.0:
            Js.append(None); continue
        v0 = M20/n0; v1 = M21/n1
        if not (v0 > 0.0) or not (v1 > 0.0):
            Js.append(None); continue
        P0 = n0/total; P1 = n1/total
        J = 1.0 + P0*math.log(v0) + P1*math.log(v1) - 2.0*(P0*math.log(P0)+P1*math.log(P1))
        Js.append(J)
    valid = [(s, J) for s, J in enumerate(Js) if J is not None and math.isfinite(J)]
    if not valid:
        return None
    Jmin = min(J for _, J in valid)
    for s, J in valid:
        if J <= Jmin + 1e-12:
            return (s, edges[s+1], J)
    return None

print(json.dumps({
 'case1': kittler([0,1,2,3,4],[1,2,3,4]),
 'zeros': kittler([0,1,2,3,4],[0,0,0,0]),
 'two': kittler([0,1,2],[1,1]),
 'uniform': kittler([0,1,2,3,4],[1,1,1,1]),
 'bimodal': kittler([0,1,2,3,4,5,6],[10,10,1,1,1,10,10]),
 'one_pos_each': kittler([0,1,2,3],[5,0,0,5]),
 'frac': kittler([-40,-30,-20,-10,0],[0.5,3.25,3.0,0.25]),
 'B1': kittler([0,1],[7]),
}, default=str))
