import math

def compute(counts, centers, candidates):
    T = sum(counts)
    if T <= 0:
        return None
    if sum(1 for c in counts if c > 0) < 2:
        return None
    muT = sum(c * x for c, x in zip(counts, centers))
    mean = muT / T
    s2 = sum(c * (x - mean) ** 2 for c, x in zip(counts, centers)) / T
    if s2 <= 0:
        return None
    cs = set(candidates)
    w0s = [sum(counts[:s + 1]) for s in range(len(counts) - 1)]
    mu0s = [sum(c * x for c, x in zip(counts[:s + 1], centers[:s + 1])) for s in range(len(counts) - 1)]
    out = {}
    for s in range(len(counts) - 1):
        if s in cs:
            w0 = w0s[s]
            w1 = T - w0
            if w0 > 0 and w1 > 0:
                m0 = mu0s[s] / w0
                m1 = (muT - mu0s[s]) / w1
                out[s] = (w0 / T) * (w1 / T) * (m0 - m1) ** 2 / s2
    return out if out else None

edges = [float(i) for i in range(9)]
B = 8
centers = [0.5 * (edges[i] + edges[i + 1]) for i in range(B)]
lo, hi = 1.0, 7.0
cands = [s for s in range(B - 1) if lo <= edges[s + 1] <= hi]
tiles = [
    ([10, 10, 10, 0, 0, 10, 10, 10], 60, 64),
    ([0, 0, 5, 290, 5, 0, 0, 0], 300, 300),
    ([10, 0, 0, 0, 0, 0, 0, 10], 20, 100),
]
cut = 0.5

def bmax_of(t):
    c, vp, tp = t
    if 2 * vp < tp:
        return None
    e = compute(c, centers, cands)
    return max(e.values()) if e else None

bmaxes = [bmax_of(t) for t in tiles]
sel = [i for i, b in enumerate(bmaxes) if b is not None and b > cut]
pooled = [sum(tiles[i][0][k] for i in sel) for k in range(B)] if sel else None
res = None
if pooled is not None:
    e = compute(pooled, centers, cands)
    if e:
        best = max(e.values())
        good = [s for s in cands if s in e and e[s] >= best - 1e-12]
        if good:
            s = min(good)
            res = (s, edges[s + 1], e[s])
print({'candidates': cands, 'bmaxes': bmaxes, 'selected': sel, 'otsu': res})
