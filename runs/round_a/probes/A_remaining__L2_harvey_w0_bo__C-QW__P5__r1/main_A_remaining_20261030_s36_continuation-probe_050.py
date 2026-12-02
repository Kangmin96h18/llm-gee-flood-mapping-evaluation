import json
edges = [-40 + i*(50.0/256) for i in range(257)]
centers = [(edges[i]+edges[i+1])/2.0 for i in range(256)]
counts = [0.0]*256
counts[102] = 100.0
counts[163] = 100.0
total = sum(counts)
twx = sum(c*x for c,x in zip(counts, centers))
mean = twx/total
var = sum(c*(x-mean)*(x-mean) for c,x in zip(counts, centers))/total
lo = -30.0; hi = -5.0
cands = [s for s in range(255) if lo <= edges[s+1] <= hi]
cumw = [sum(counts[:s+1]) for s in range(255)]
cumx = [sum(counts[k]*centers[k] for k in range(s+1)) for s in range(255)]
etas = {}
for s in cands:
    w0 = cumw[s]; w1 = total - w0
    if w0 > 0.0 and w1 > 0.0:
        m0 = cumx[s]/w0; m1 = (twx-cumx[s])/w1
        etas[s] = (w0/total)*(w1/total)*(m0-m1)*(m0-m1)/var
bmax = max(etas.values())
best = min(s for s in sorted(etas) if etas[s] >= bmax - 1e-12)
uni = [1.0]*256
t2 = sum(uni); tw2 = sum(c*x for c,x in zip(uni, centers)); mn2 = tw2/t2
v2 = sum(c*(x-mn2)*(x-mn2) for c,x in zip(uni, centers))/t2
cw = [sum(uni[:s+1]) for s in range(255)]
cx = [sum(uni[k]*centers[k] for k in range(s+1)) for s in range(255)]
e2 = {}
for s in cands:
    w0 = cw[s]; w1 = t2 - w0
    if w0 > 0.0 and w1 > 0.0:
        m0 = cx[s]/w0; m1 = (tw2-cx[s])/w1
        e2[s] = (w0/t2)*(w1/t2)*(m0-m1)*(m0-m1)/v2
print(json.dumps({'bmax': bmax, 'best': best, 'threshold': edges[best+1],
                  'criterion': etas[best], 'n_defined': len(etas),
                  'uni_max': max(e2.values()), 'cand_first': cands[0], 'cand_last': cands[-1]}))
