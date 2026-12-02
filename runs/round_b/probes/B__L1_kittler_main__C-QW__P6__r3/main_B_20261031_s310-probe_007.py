import json, math

def kittler(bin_edges, counts):
    B = len(counts)
    if B < 2:
        return None
    edges = [float(e) for e in bin_edges]
    centers = [0.5*(edges[i]+edges[i+1]) for i in range(B)]
    c = [float(v) for v in counts]
    total = sum(c)
    if not (total > 0.0):
        return None
    pre_n = [0.0]*B; pre_M2 = [0.0]*B; pre_p = [0]*B
    n = 0.0; mean = 0.0; M2 = 0.0; posc = 0
    for i in range(B):
        cb = c[i]
        if cb > 0.0:
            posc = posc + 1
            xb = centers[i]
            delta = xb - mean
            nn = n + cb
            mn = mean + delta*cb/nn
            M2 = M2 + cb*delta*(xb - mn)
            mean = mn; n = nn
        pre_n[i] = n; pre_M2[i] = M2; pre_p[i] = posc
    suf_n = [0.0]*B; suf_M2 = [0.0]*B; suf_p = [0]*B
    n = 0.0; mean = 0.0; M2 = 0.0; posc = 0
    for i in range(B-1, -1, -1):
        cb = c[i]
        if cb > 0.0:
            posc = posc + 1
            xb = centers[i]
            delta = xb - mean
            nn = n + cb
            mn = mean + delta*cb/nn
            M2 = M2 + cb*delta*(xb - mn)
            mean = mn; n = nn
        suf_n[i] = n; suf_M2[i] = M2; suf_p[i] = posc
    Js = [None]*(B-1)
    for s in range(B-1):
        n0 = pre_n[s]; n1 = suf_n[s+1]
        if pre_p[s] < 2 or suf_p[s+1] < 2 or n0 <= 0.0 or n1 <= 0.0:
            continue
        v0 = pre_M2[s]/n0; v1 = suf_M2[s+1]/n1
        if not (v0 > 0.0) or not (v1 > 0.0):
            continue
        P0 = n0/total; P1 = n1/total
        J = 1.0 + P0*math.log(v0) + P1*math.log(v1) - 2.0*(P0*math.log(P0)+P1*math.log(P1))
        if math.isfinite(J):
            Js[s] = J
    valid_s = [s for s in range(B-1) if Js[s] is not None]
    if len(valid_s) == 0:
        return None
    Jmin = min([Js[s] for s in valid_s])
    for s in valid_s:
        if Js[s] <= Jmin + 1e-12:
            return (s, edges[s+1], Js[s])
    return None

print(json.dumps({
 'case1': kittler([0,1,2,3,4],[1,2,3,4]),
 'zeros': kittler([0,1,2,3,4],[0,0,0,0]),
 'two': kittler([0,1,2],[1,1]),
 'uniform': kittler([0,1,2,3,4],[1,1,1,1]),
 'bimodal': kittler([0,1,2,3,4,5,6,7],[10,10,1,1,1,10,10]),
 'one_pos_each': kittler([0,1,2,3,4],[5,0,0,0,5]),
 'frac': kittler([-40,-30,-20,-10,0],[0.5,3.25,3.0,0.25]),
 'B1': kittler([0,1],[7]),
}, default=str))
