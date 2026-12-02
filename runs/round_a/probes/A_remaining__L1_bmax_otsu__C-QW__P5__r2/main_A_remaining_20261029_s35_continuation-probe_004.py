def compute_eta(counts, centers):
    n = len(counts) - 1
    T = float(sum(counts))
    if T <= 0.0 or sum(1 for c in counts if c > 0.0) < 2:
        return ([False] * n, [0.0] * n)
    cx = [c * x for c, x in zip(counts, centers)]
    cxT = sum(cx)
    mT = cxT / T
    var = sum(c * (x - mT) ** 2 for c, x in zip(counts, centers)) / T
    if not var > 0.0:
        return ([False] * n, [0.0] * n)
    c0s = [float(sum(counts[:s + 1])) for s in range(n)]
    cx0s = [sum(cx[:s + 1]) for s in range(n)]
    c1s = [T - v for v in c0s]
    cx1s = [cxT - v for v in cx0s]
    defined = [a > 0.0 and b > 0.0 for a, b in zip(c0s, c1s)]
    eta = [((a / T) * (b / T) * ((p / a) - (q / b)) ** 2 / var) if d else 0.0
           for a, b, p, q, d in zip(c0s, c1s, cx0s, cx1s, defined)]
    return (defined, eta)

def run(edges, tiles, cutoff, lo, hi):
    B = len(edges) - 1
    centers = [0.5 * (edges[i] + edges[i + 1]) for i in range(B)]
    cand = [(lo <= edges[s + 1] and edges[s + 1] <= hi) for s in range(B - 1)]
    bmaxes = []
    for c, vp, tp in tiles:
        if 2 * vp < tp:
            bmaxes = bmaxes + [None]
        else:
            defined, eta = compute_eta(c, centers)
            d = [(defined[s] and cand[s]) for s in range(len(eta))]
            if sum(1 for v in d if v) == 0:
                bmaxes = bmaxes + [None]
            else:
                bmaxes = bmaxes + [max(eta[s] for s in range(len(eta)) if d[s])]
    sel = [i for i in range(len(bmaxes)) if bmaxes[i] is not None and bmaxes[i] > cutoff]
    if len(sel) == 0:
        return ('NO_BIMODAL_TILE', bmaxes, [], None, None, None)
    pooled = [float(sum(tiles[i][0][j] for i in sel)) for j in range(B)]
    defined, eta = compute_eta(pooled, centers)
    d = [(defined[s] and cand[s]) for s in range(len(eta))]
    eta_max = max(eta[s] for s in range(len(eta)) if d[s])
    s = min(k for k in range(len(eta)) if d[k] and eta[k] >= eta_max - 1e-12)
    return ('OK', bmaxes, sel, s, float(edges[s + 1]), eta[s])

E = [float(v) for v in range(9)]
print(run(E, [([10, 20, 10, 0, 0, 10, 20, 10], 64, 64),
              ([1, 5, 15, 30, 15, 5, 1, 0], 64, 64)], 0.5, 1.0, 7.0))
print(run(E, [([1, 5, 15, 30, 15, 5, 1, 0], 64, 64)], 0.5, 1.0, 7.0))
print(run([0.0, 1.0, 2.0], [([0, 0], 10, 10)], 0.1, 0.0, 2.0))
print(run([0.0, 1.0, 2.0, 3.0], [([0, 5, 0], 10, 10)], 0.1, 0.0, 3.0))
print(run(E, [([10, 20, 10, 0, 0, 10, 20, 10], 10, 64)], 0.5, 1.0, 7.0))
print(run(E, [([10.5, 20, 10, 0, 0, 10, 20, 10], 64, 64),
              ([0, 0, 5, 20, 20, 5, 0, 0], 64, 64)], 0.2, 1.0, 7.0))
print(run(E, [([0, 0, 0, 0, 40, 0, 0, 0], 64, 64)], 0.1, 1.0, 7.0))
