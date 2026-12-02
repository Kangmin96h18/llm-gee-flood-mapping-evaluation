
import numpy as np, math, random

def candidates(counts, edges, lo, hi):
    c = np.asarray(counts, dtype=float)
    e = np.asarray(edges, dtype=float)
    B = c.size
    total = float(c.sum())
    if not math.isfinite(total) or total <= 0.0:
        return None
    if int(np.count_nonzero(c > 0.0)) < 2:
        return None
    centres = 0.5 * (e[:-1] + e[1:])
    mu = float(np.dot(c, centres) / total)
    sigma2 = float(np.dot(c, (centres - mu) ** 2) / total)
    if not math.isfinite(sigma2) or sigma2 <= 0.0:
        return None
    cw = np.concatenate(([0.0], np.cumsum(c)))
    cwx = np.concatenate(([0.0], np.cumsum(c * centres)))
    idxs, etas = [], []
    for s in range(B - 1):
        edge = float(e[s + 1])
        if edge < lo or edge > hi:
            continue
        w0 = float(cw[s + 1]); w1 = total - w0
        if w0 <= 0.0 or w1 <= 0.0:
            continue
        m0 = float(cwx[s + 1]) / w0
        m1 = float(cwx[-1] - cwx[s + 1]) / w1
        eta = (w0 / total) * (w1 / total) * (m0 - m1) ** 2 / sigma2
        idxs.append(s); etas.append(eta)
    return idxs, etas

def naive(counts, edges, lo, hi):
    c = list(map(float, counts)); e = list(map(float, edges)); B = len(c)
    x = [0.5*(e[i]+e[i+1]) for i in range(B)]
    tot = sum(c)
    if tot == 0 or sum(1 for v in c if v > 0) < 2:
        return None
    mu = sum(ci*xi for ci, xi in zip(c, x))/tot
    s2 = sum(ci*(xi-mu)**2 for ci, xi in zip(c, x))/tot
    out_i, out_e = [], []
    for s in range(B-1):
        if not (lo <= e[s+1] <= hi): continue
        w0 = sum(c[:s+1]); w1 = sum(c[s+1:])
        if w0 == 0 or w1 == 0: continue
        m0 = sum(ci*xi for ci, xi in zip(c[:s+1], x[:s+1]))/w0
        m1 = sum(ci*xi for ci, xi in zip(c[s+1:], x[s+1:]))/w1
        out_i.append(s); out_e.append((w0/tot)*(w1/tot)*(m0-m1)**2/s2)
    return out_i, out_e

edges = list(range(9))
bimodal = [0,5,5,0,0,5,5,0]
unimodal = [0,1,3,8,20,8,3,1]
print(candidates(bimodal, edges, 1, 7))
print(naive(bimodal, edges, 1, 7))
print(candidates(unimodal, edges, 1, 7))
print("max unimodal eta:", max(candidates(unimodal, edges, 1, 7)[1]))
random.seed(0)
ok = True
for _ in range(300):
    B = random.randint(1, 9)
    e0 = random.uniform(-50, 50)
    es = [e0]
    for _ in range(B):
        es.append(es[-1] + random.uniform(0.1, 10))
    cs = [random.choice([0,0,0,1]) * random.uniform(0, 5) if random.random() < 0.3 else random.uniform(0, 10) for _ in range(B)]
    cs = [round(v, 3) for v in cs]
    lo = es[0] + random.uniform(0, (es[-1]-es[0])*0.3)
    hi = lo + random.uniform(0, es[-1]-lo)
    a = candidates(cs, es, lo, hi); b = naive(cs, es, lo, hi)
    if (a is None) != (b is None):
        ok = False; print("mismatch none", cs, es, lo, hi); break
    if a is None: continue
    if a[0] != b[0] or any(abs(u-v) > 1e-9 for u, v in zip(a[1], b[1])):
        ok = False; print("mismatch", cs, es, lo, hi, a, b); break
print("crosscheck ok:", ok)
print("empty hist:", candidates([0,0,0],[0,1,2,3],0,3), candidates([5,0,0],[0,1,2,3],0,3))
