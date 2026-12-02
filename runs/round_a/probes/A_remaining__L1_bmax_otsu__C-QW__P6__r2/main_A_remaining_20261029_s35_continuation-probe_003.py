
edges = [float(e) for e in range(9)]
B = len(edges) - 1
centers = [0.5 * (edges[i] + edges[i + 1]) for i in range(B)]
lo, hi = 1.0, 7.0
cand_s = [s for s in range(B - 1) if lo <= edges[s + 1] <= hi]

def eta_candidates(counts, centers, cand_s):
    n = len(counts)
    total = sum(counts)
    if total <= 0:
        return []
    if sum(1 for c in counts if c > 0) < 2:
        return []
    cx = [counts[i] * centers[i] for i in range(n)]
    pre_w = [sum(counts[0:i]) for i in range(n + 1)]
    pre_x = [sum(cx[0:i]) for i in range(n + 1)]
    mean = pre_w[n] and pre_x[n] / total
    var = sum(counts[i] * (centers[i] - mean) ** 2 for i in range(n)) / total
    if var <= 0:
        return []
    out = []
    for s in cand_s:
        w0 = pre_w[s + 1]
        w1 = total - w0
        if w0 > 0 and w1 > 0:
            m0 = pre_x[s + 1] / w0
            m1 = (pre_x[n] - pre_x[s + 1]) / w1
            eta = (w0 * w1 / (total * total)) * (m0 - m1) ** 2 / var
            out = out + [(s, eta)]
    return out

tiles = [
    ([100, 100, 100, 0, 0, 100, 100, 100], 600, 600),
    ([10, 20, 40, 60, 60, 40, 20, 10], 250, 600),
    ([0, 0, 0, 0, 0, 0, 0, 0], 0, 600),
    ([0, 0, 0, 50, 0, 0, 0, 0], 50, 600),
    ([100, 100, 100, 0, 0, 100, 100, 100], 100, 600),
]
cutoff = 0.5
bmaxes = []
selected = []
pooled = [0.0] * B
for i in range(len(tiles)):
    cs, vp, tp = tiles[i]
    counts = [float(c) for c in cs]
    eligible = 2 * vp >= tp
    bmax = None
    if eligible:
        cands = eta_candidates(counts, centers, cand_s)
        if len(cands) > 0:
            bmax = max(pair[1] for pair in cands)
    bmaxes = bmaxes + [bmax]
    if bmax is not None and bmax > cutoff:
        selected = selected + [i]
        pooled = [pooled[j] + counts[j] for j in range(B)]

print('cand_s', cand_s)
print('bmaxes', bmaxes)
print('selected', selected)
if len(selected) > 0:
    cands = eta_candidates(pooled, centers, cand_s)
    eta_max = max(pair[1] for pair in cands)
    good = [pair for pair in cands if pair[1] >= eta_max - 1e-12]
    s_best = good[0][0]
    print('split', s_best, 'threshold', edges[s_best + 1], 'criterion', good[0][1], 'eta_max', eta_max)
