
import math, random

def candidates(counts, edges, lo, hi):
    c = [float(v) for v in counts]; e = [float(v) for v in edges]
    B = len(c)
    total = math.fsum(c)
    if not math.isfinite(total) or total <= 0.0:
        return None
    if sum(1 for v in c if v > 0.0) < 2:
        return None
    x = [0.5*(e[i]+e[i+1]) for i in range(B)]
    mu = math.fsum(ci*xi for ci, xi in zip(c, x))/total
    sigma2 = math.fsum(ci*(xi-mu)**2 for ci, xi in zip(c, x))/total
    if not math.isfinite(sigma2) or sigma2 <= 0.0:
        return None
    cw = [0.0]*(B+1); cwx = [0.0]*(B+1)
    for i in range(B):
        cw[i+1] = cw[i] + c[i]
        cwx[i+1] = cwx[i] + c[i]*x[i]
    idxs, etas = [], []
    for s in range(B-1):
        edge = e[s+1]
        if edge < lo or edge > hi:
            continue
        w0 = cw[s+1]; w1 = total - w0
        if w0 <= 0.0 or w1 <= 0.0:
            continue
        m0 = cwx[s+1]/w0
        m1 = (cwx[B]-cwx[s+1])/w1
        eta = (w0/total)*(w1/total)*(m0-m1)**2/sigma2
        if not math.isfinite(eta):
            continue
        idxs.append(s); etas.append(eta)
    return idxs, etas

edges = list(range(9))
bimodal = [0,5,5,0,0,5,5,0]
unimodal = [0,1,3,8,20,8,3,1]
r = candidates(bimodal, edges, 1, 7)
print("bimodal", r)
print("argmax smallest s:", r[0][max(range(len(r[1])), key=lambda j: r[1][j])])
u = candidates(unimodal, edges, 1, 7)
print("unimodal", u, "Bmax", max(u[1]))
print("empty", candidates([0,0,0],[0,1,2,3],0,3), candidates([5,0,0],[0,1,2,3],0,3))
print("range excl", candidates(bimodal, edges, 3.5, 7))
random.seed(1)
for _ in range(5):
    B = random.randint(2, 8)
    es = [0.0]
    for _ in range(B): es.append(es[-1]+random.uniform(0.5,5))
    cs = [random.choice([0,0,random.uniform(0.1,9)]) for _ in range(B)]
    res = candidates(cs, es, es[0], es[-1])
    if res is None:
        print("none", cs); continue
    m = max(res[1])
    k = min(j for j,v in enumerate(res[1]) if v >= m-1e-12)
    print("s=",res[0][k],"eta=",res[1][k])
