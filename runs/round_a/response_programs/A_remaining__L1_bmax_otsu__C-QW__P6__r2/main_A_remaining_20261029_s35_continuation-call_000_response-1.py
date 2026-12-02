
import math

def eta_candidates(counts, centers, cand_s):
    B = len(counts)
    total = sum(counts)
    if total <= 0:
        return None
    if sum(1 for c in counts if c > 0) < 2:
        return None
    pre_w = [0.0]*(B+1)
    pre_x = [0.0]*(B+1)
    for i in range(B):
        pre_w[i+1] = pre_w[i] + counts[i]
        pre_x[i+1] = pre_x[i] + counts[i]*centers[i]
    mean = pre_x[B]/total
    var = sum(c*(x-mean)**2 for c, x in zip(counts, centers))/total
    if var <= 0:
        return None
    out = []
    for s in cand_s:
        w0 = pre_w[s+1]; w1 = total - w0
        if w0 <= 0 or w1 <= 0:
            continue
        m0 = pre_x[s+1]/w0
        m1 = (pre_x[B]-pre_x[s+1])/w1
        eta = (w0*w1/(total*total))*(m0-m1)**2/var
        out.append((s, eta))
    return out

edges = [float(e) for e in range(9)]
B = len(edges)-1
centers = [0.5*(edges[i]+edges[i+1]) for i in range(B)]
lo, hi = 1.0, 7.0
cand_s = [s for s in range(B-1) if lo <= edges[s+1] <= hi]
print('cand_s', cand_s)

tiles = [
    {'counts': [100,100,100,0,0,100,100,100], 'valid_pixels': 600, 'tile_pixels': 600},
    {'counts': [10,20,40,60,60,40,20,10], 'valid_pixels': 250, 'tile_pixels': 600},
    {'counts': [0]*8, 'valid_pixels': 0, 'tile_pixels': 600},
    {'counts': [0,0,0,50,0,0,0,0], 'valid_pixels': 50, 'tile_pixels': 600},
    {'counts': [100,100,100,0,0,100,100,100], 'valid_pixels': 100, 'tile_pixels': 600},
]
cutoff = 0.5
bmaxes = []
selected = []
pooled = [0.0]*B
for i, t in enumerate(tiles):
    counts = [float(c) for c in t['counts']]
    eligible = 2*t['valid_pixels'] >= t['tile_pixels']
    bmax = None
    if eligible:
        cands = eta_candidates(counts, centers, cand_s)
        if cands:
            bmax = max(e for _, e in cands)
    bmaxes.append(bmax)
    if bmax is not None and bmax > cutoff:
        selected.append(i)
        for j in range(B):
            pooled[j] += counts[j]
print('bmaxes', bmaxes)
print('selected', selected)

if selected:
    cands = eta_candidates(pooled, centers, cand_s)
    eta_max = max(e for _, e in cands)
    s, eta = next((s, e) for s, e in cands if e >= eta_max - 1e-12)
    print('split', s, 'threshold', edges[s+1], 'criterion', eta, 'eta_max', eta_max)
