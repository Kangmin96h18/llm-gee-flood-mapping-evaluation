
import math, json

def candidates(counts, edges, lo, hi):
    c = [float(v) for v in counts]; e = [float(v) for v in edges]
    B = len(c)
    total = sum(c)
    if total <= 0.0:
        return None
    if sum(1 for v in c if v > 0.0) < 2:
        return None
    x = [0.5*(e[i]+e[i+1]) for i in range(B)]
    mu = sum(ci*xi for ci, xi in zip(c, x))/total
    sigma2 = sum(ci*(xi-mu)**2 for ci, xi in zip(c, x))/total
    if sigma2 <= 0.0:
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
        idxs.append(s); etas.append(eta)
    return idxs, etas

edges = list(range(9))
bimodal = [0,5,5,0,0,5,5,0]
unimodal = [0,1,3,8,20,8,3,1]
r = candidates(bimodal, edges, 1, 7)
print("bimodal idxs", r[0])
print("bimodal etas", [round(v,12) for v in r[1]])
m = max(r[1]); k = min(j for j,v in enumerate(r[1]) if v >= m-1e-12)
print("chosen s", r[0][k], "threshold", edges[r[0][k]+1], "crit", r[1][k])
u = candidates(unimodal, edges, 1, 7)
print("unimodal Bmax", max(u[1]))
print("empty", candidates([0,0,0],[0,1,2,3],0,3), candidates([5,0,0],[0,1,2,3],0,3), candidates([5,5],[0,1,2],0,2))
print("range excl", candidates(bimodal, edges, 3.5, 7))
pooled = [a+b for a,b in zip(bimodal, [1,1,1,1,1,1,1,1])]
p = candidates(pooled, edges, 1, 7)
print("pooled", p[0], [round(v,9) for v in p[1]])
# alt formula check: eta via between-class variance = sum over classes
def alt(counts, edges, s):
    c=[float(v) for v in counts]; e=[float(v) for v in edges]; B=len(c)
    x=[0.5*(e[i]+e[i+1]) for i in range(B)]
    tot=sum(c); mu=sum(ci*xi for ci,xi in zip(c,x))/tot
    s2=sum(ci*(xi-mu)**2 for ci,xi in zip(c,x))/tot
    w0=sum(c[:s+1]); w1=sum(c[s+1:])
    m0=sum(ci*xi for ci,xi in zip(c[:s+1],x[:s+1]))/w0
    m1=sum(ci*xi for ci,xi in zip(c[s+1:],x[s+1:]))/w1
    return (w0/tot)*(m0-mu)**2/s2 + (w1/tot)*(m1-mu)**2/s2
print("alt compare", [alt(bimodal, edges, s) for s in r[0]])
