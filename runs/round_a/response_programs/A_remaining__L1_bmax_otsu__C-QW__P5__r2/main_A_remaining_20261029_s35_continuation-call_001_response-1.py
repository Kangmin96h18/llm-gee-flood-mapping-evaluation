import math, json

def compute_eta(counts, centers, edges):
    B = len(counts)
    n = B - 1
    defined = [False] * n
    eta = [0.0] * n
    T = math.fsum(counts)
    if T <= 0.0 or sum(1 for c in counts if c > 0.0) < 2:
        return defined, eta
    cx = [c * x for c, x in zip(counts, centers)]
    cx_total = math.fsum(cx)
    mT = cx_total / T
    var = math.fsum(c * (x - mT) ** 2 for c, x in zip(counts, centers)) / T
    if not (var > 0.0):
        return defined, eta
    c0 = 0.0; cx0 = 0.0
    for s in range(n):
        c0 += counts[s]; cx0 += cx[s]
        c1 = T - c0; cx1 = cx_total - cx0
        if c0 > 0.0 and c1 > 0.0:
            m0 = cx0 / c0; m1 = cx1 / c1
            eta[s] = (c0 / T) * (c1 / T) * (m0 - m1) ** 2 / var
            defined[s] = True
    return defined, eta

def run(edges_list, tiles, cutoff, lo, hi):
    B = len(edges_list) - 1
    centers = [0.5 * (edges_list[i] + edges_list[i + 1]) for i in range(B)]
    cand = [(lo <= edges_list[s + 1] <= hi) for s in range(B - 1)] if B >= 2 else []
    bmaxes, sel, selc = [], [], []
    for c, vp, tp in tiles:
        if 2 * vp < tp:
            bmaxes.append(None); continue
        defined, eta = compute_eta(c, centers, edges_list)
        d = [defined[s] and cand[s] for s in range(len(eta))]
        if not any(d):
            bmaxes.append(None); continue
        b = max(eta[s] for s in range(len(eta)) if d[s])
        bmaxes.append(b)
        if b > cutoff:
            sel.append(len(bmaxes) - 1); selc.append(c)
    if not sel:
        return 'NO_BIMODAL_TILE', bmaxes, [], None, None, None
    pooled = [math.fsum(t[i] for t in selc) for i in range(B)]
    defined, eta = compute_eta(pooled, centers, edges_list)
    d = [defined[s] and cand[s] for s in range(len(eta))]
    eta_max = max(eta[s] for s in range(len(eta)) if d[s])
    s = min(k for k in range(len(eta)) if d[k] and eta[k] >= eta_max - 1e-12)
    return 'OK', bmaxes, sel, s, edges_list[s + 1], eta[s]

print(run(list(range(9)),
          [([10, 20, 10, 0, 0, 10, 20, 10], 64, 64),
           ([1, 5, 15, 30, 15, 5, 1, 0], 64, 64)], 0.5, 1.0, 7.0))
print(run(list(range(9)), [([1, 5, 15, 30, 15, 5, 1, 0], 64, 64)], 0.5, 1.0, 7.0))
print(run([0.0, 1.0, 2.0], [([0, 0], 10, 10)], 0.1, 0.0, 2.0))
print(run([0.0, 1.0, 2.0, 3.0], [([0, 5, 0], 10, 10)], 0.1, 0.0, 3.0))
print(run(list(range(9)), [([10, 20, 10, 0, 0, 10, 20, 10], 10, 64)], 0.5, 1.0, 7.0))
print(run(list(range(9)),
          [([10.5, 20, 10, 0, 0, 10, 20, 10], 64, 64),
           ([0, 0, 5, 20, 20, 5, 0, 0], 64, 64)], 0.2, 1.0, 7.0))
