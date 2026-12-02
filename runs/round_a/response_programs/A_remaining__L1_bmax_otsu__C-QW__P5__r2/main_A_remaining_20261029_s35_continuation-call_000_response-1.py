import numpy as np

def compute_eta(counts, centers, edges):
    B = counts.size
    defined = np.zeros(B - 1, dtype=bool)
    eta = np.zeros(B - 1, dtype=float)
    T = float(counts.sum())
    if T <= 0.0 or int(np.count_nonzero(counts > 0.0)) < 2:
        return defined, eta
    cx_total = float((counts * centers).sum())
    mT = cx_total / T
    var = float((counts * (centers - mT) ** 2).sum()) / T
    if not (var > 0.0):
        return defined, eta
    c0 = np.cumsum(counts)[: B - 1]
    cx0 = np.cumsum(counts * centers)[: B - 1]
    c1 = T - c0
    cx1 = cx_total - cx0
    ok = (c0 > 0.0) & (c1 > 0.0)
    m0 = cx0[ok] / c0[ok]
    m1 = cx1[ok] / c1[ok]
    vals = (c0[ok] / T) * (c1[ok] / T) * (m0 - m1) ** 2 / var
    eta[ok] = vals
    defined[ok] = True
    return defined, eta

def run(edges_list, tiles, cutoff, lo, hi):
    edges = np.array(edges_list, dtype=float)
    B = edges.size - 1
    centers = 0.5 * (edges[:-1] + edges[1:])
    cand = (edges[1:B] >= lo) & (edges[1:B] <= hi) if B >= 2 else np.zeros(0, dtype=bool)
    bmaxes, sel, selc = [], [], []
    for c_list, vp, tp in tiles:
        c = np.array(c_list, dtype=float)
        if 2 * vp < tp:
            bmaxes.append(None); continue
        defined, eta = compute_eta(c, centers, edges)
        d = defined & cand
        if not np.any(d):
            bmaxes.append(None); continue
        b = float(eta[d].max()); bmaxes.append(b)
        if b > cutoff:
            sel.append(len(bmaxes) - 1); selc.append(c)
    if not sel:
        return 'NO_BIMODAL_TILE', bmaxes, [], None, None, None
    pooled = np.sum(np.vstack(selc), axis=0)
    defined, eta = compute_eta(pooled, centers, edges)
    d = defined & cand
    eta_max = float(eta[d].max())
    tol = d & (eta >= eta_max - 1e-12)
    s = int(np.argmax(tol))
    return 'OK', bmaxes, sel, s, float(edges[s + 1]), float(eta[s])

# Public check 1 reconstruction
print(run(list(range(9)),
          [([10, 20, 10, 0, 0, 10, 20, 10], 64, 64),
           ([1, 5, 15, 30, 15, 5, 1, 0], 64, 64)],
          0.5, 1.0, 7.0))
# Public check 2 reconstruction (single unimodal)
print(run(list(range(9)), [([1, 5, 15, 30, 15, 5, 1, 0], 64, 64)], 0.5, 1.0, 7.0))
# Edge: all-zero counts tile -> Bmax None, NO_BIMODAL_TILE
print(run([0.0, 1.0, 2.0], [([0, 0], 10, 10)], 0.1, 0.0, 2.0))
# Edge: single positive bin -> undefined
print(run([0.0, 1.0, 2.0, 3.0], [([0, 5, 0], 10, 10)], 0.1, 0.0, 3.0))
# Edge: ineligible tile (2*vp < tp)
print(run(list(range(9)), [([10, 20, 10, 0, 0, 10, 20, 10], 10, 64)], 0.5, 1.0, 7.0))
# Edge: fractional counts and pooled selection of two tiles
print(run(list(range(9)),
          [([10.5, 20, 10, 0, 0, 10, 20, 10], 64, 64),
           ([0, 0, 5, 20, 20, 5, 0, 0], 64, 64)],
          0.2, 1.0, 7.0))
