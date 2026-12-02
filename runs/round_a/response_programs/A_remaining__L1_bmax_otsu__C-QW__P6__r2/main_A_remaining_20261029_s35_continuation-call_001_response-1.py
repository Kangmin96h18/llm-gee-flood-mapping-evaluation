
edges = [float(e) for e in range(9)]
B = len(edges) - 1
centers = [0.5 * (edges[i] + edges[i + 1]) for i in range(B)]
lo, hi = 1.0, 7.0
cand_s = [s for s in range(B - 1) if lo <= edges[s + 1] <= hi]

def eta_candidates(counts, centers, cand_s):
    B = len(counts)
    total = sum(counts)
    if total <= 0:
        return []
    if sum(1 for c in counts if c > 0) < 2:
        return []
    pre_w = [sum(counts[:i]) for i in range(B + 1)]
    cx = [c * x for c, x in zip(counts, centers)]
    pre_x = [sum(cx[:i]) for i in range(B + 1)]
    mean = pre_x[B] / total
    var = sum(c * (x - mean) ** 2 for c, x in zip(counts, centers)) / total
    if var <= 0:
        return []
    out = []
    for s in cand_s:
        w0 = pre_w[s + 1]
        w1 = total - w0
        if w0 <= 0 or w1 <= 0:
            continue
        m0 = pre_x[s + 1] / w0
        m1 = (pre_x[B] - pre_x[s + 1]) / w1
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
for i, (cs, vp, tp) in enumerate(tiles):
    counts = [float(c) for c in cs]
    eligible = 2 * vp >= tp
    bmax = None
    if eligible:
        cands = eta_candidates(counts, centers, cand_s)
        if cands:
            bmax = max(e for _, e in cands)
    bmaxes = bmaxes + [bmax]
    if bmax is not None and bmax > cutoff:
        selected = selected + [i]
        pooled = [p + c for p, c in zip(pooled, counts)]

print('cand_s', cand_s)
print('bmaxes', bmaxes)
print('selected', selected)
if selected:
    cands = eta_candidates(pooled, centers, cand_s)
    eta_max = max(e for _, e in cands)
    pick = [(s, e) for s, e in cands if e >= eta_max - 1e-12][0]
    print('split', pick[0], 'threshold', edges[pick[0] + 1], 'criterion', pick[1], 'eta_max', eta_max)
