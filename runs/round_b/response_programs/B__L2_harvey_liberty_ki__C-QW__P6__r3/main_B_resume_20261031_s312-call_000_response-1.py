import math

def kittler_split(counts, bin_edges, threshold_range):
    c = [float(x) for x in counts]
    e = [float(x) for x in bin_edges]
    lo = float(threshold_range[0]); hi = float(threshold_range[1])
    B = len(c)
    if B < 1: raise ValueError('counts must contain at least one bin')
    if len(e) != B + 1: raise ValueError('bin_edges must contain len(counts)+1 edges')
    for x in c:
        if not math.isfinite(x) or x < 0.0: raise ValueError('bad count')
    for x in e:
        if not math.isfinite(x): raise ValueError('bad edge')
    for i in range(B):
        if e[i+1] <= e[i]: raise ValueError('edges not increasing')
    no = {'status':'NO_VALID_SPLIT','split_index':None,'threshold':None,'criterion':None}
    total = math.fsum(c)
    if total <= 0.0: return no
    centres = [0.5*(e[i]+e[i+1]) for i in range(B)]
    cand = []
    for s in range(B-1):
        t = e[s+1]
        if t < lo or t > hi: continue
        c0 = c[:s+1]; c1 = c[s+1:]
        x0 = centres[:s+1]; x1 = centres[s+1:]
        n0 = math.fsum(c0); n1 = math.fsum(c1)
        if n0 <= 0.0 or n1 <= 0.0: continue
        pos0 = sum(1 for v in c0 if v > 0.0)
        pos1 = sum(1 for v in c1 if v > 0.0)
        if pos0 < 2 or pos1 < 2: continue
        mu0 = math.fsum(ci*xi for ci,xi in zip(c0,x0))/n0
        mu1 = math.fsum(ci*xi for ci,xi in zip(c1,x1))/n1
        v0 = math.fsum(ci*(xi-mu0)**2 for ci,xi in zip(c0,x0))/n0
        v1 = math.fsum(ci*(xi-mu1)**2 for ci,xi in zip(c1,x1))/n1
        if v0 <= 0.0 or v1 <= 0.0: continue
        P0 = n0/total; P1 = n1/total
        J = 1.0 + 2.0*(P0*math.log(math.sqrt(v0)) + P1*math.log(math.sqrt(v1))) - 2.0*(P0*math.log(P0) + P1*math.log(P1))
        if not math.isfinite(J): continue
        cand.append((s, J))
    if not cand: return no
    jmin = min(J for _,J in cand)
    for s,J in cand:
        if J <= jmin + 1e-12:
            return {'status':'OK','split_index':int(s),'threshold':float(e[s+1]),'criterion':float(J)}
    return no

edges = [-40 + i*50/256 for i in range(257)]
print('all-zero:', kittler_split([0]*256, edges, [-30,-5]))
c = [0]*256; c[100]=50; c[160]=50
print('single-bin classes:', kittler_split(c, edges, [-30,-5]))
c = [0]*256
for i,w in [(98,5),(99,20),(100,40),(101,20),(102,5),(158,3),(159,15),(160,60),(161,15),(162,3)]:
    c[i]=w
r = kittler_split(c, edges, [-30,-5])
print('bimodal:', r, 'expected threshold edges[103]=', edges[103])
print('range excludes:', kittler_split(c, edges, [-5,-1]))
c3=[0.0]*256; c3[100]=1.5; c3[101]=2.5; c3[160]=0.5; c3[161]=3.5
print('fractional:', kittler_split(c3, edges, [-30,-5]))
print('tiny B:', kittler_split([5], [0.0,1.0], [0.0,1.0]))
e4=[0.0,1.0,2.0,3.0,4.0]
print('B=4 (expect NO_VALID_SPLIT):', kittler_split([2.0,3.0,0.0,5.0], e4, [0.0,4.0]))
print('B=4b (expect OK s=1 t=2.0):', kittler_split([2.0,3.0,1.0,5.0], e4, [0.0,4.0]))
