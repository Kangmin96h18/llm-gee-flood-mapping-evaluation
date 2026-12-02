import math

def candidate(s, c, centres, e, total, lo, hi):
    t = e[s+1]
    if t < lo or t > hi:
        return None
    c0 = c[:s+1]; c1 = c[s+1:]
    x0 = centres[:s+1]; x1 = centres[s+1:]
    n0 = float(sum(c0)); n1 = float(sum(c1))
    if n0 <= 0.0 or n1 <= 0.0:
        return None
    pos0 = sum(1 for v in c0 if v > 0.0)
    pos1 = sum(1 for v in c1 if v > 0.0)
    if pos0 < 2 or pos1 < 2:
        return None
    mu0 = sum(ci*xi for ci,xi in zip(c0,x0))/n0
    mu1 = sum(ci*xi for ci,xi in zip(c1,x1))/n1
    v0 = sum(ci*(xi-mu0)**2 for ci,xi in zip(c0,x0))/n0
    v1 = sum(ci*(xi-mu1)**2 for ci,xi in zip(c1,x1))/n1
    if v0 <= 0.0 or v1 <= 0.0:
        return None
    P0 = n0/total; P1 = n1/total
    sd0 = math.sqrt(v0); sd1 = math.sqrt(v1)
    J = 1.0 + 2.0*(P0*math.log(sd0) + P1*math.log(sd1)) - 2.0*(P0*math.log(P0) + P1*math.log(P1))
    if J != J:
        return None
    return (s, J)

def kittler_split(counts, bin_edges, threshold_range):
    c = [float(x) for x in counts]
    e = [float(x) for x in bin_edges]
    lo = float(threshold_range[0]); hi = float(threshold_range[1])
    B = len(c)
    if B < 1 or len(e) != B + 1:
        raise ValueError('bad shape')
    no = {'status':'NO_VALID_SPLIT','split_index':None,'threshold':None,'criterion':None}
    total = float(sum(c))
    if total <= 0.0:
        return no
    centres = [0.5*(e[i]+e[i+1]) for i in range(B)]
    cand = [x for x in (candidate(s, c, centres, e, total, lo, hi) for s in range(B-1)) if x is not None]
    if len(cand) == 0:
        return no
    jmin = min([pair[1] for pair in cand])
    ok = [pair for pair in cand if pair[1] <= jmin + 1e-12]
    best = ok[0]
    return {'status':'OK','split_index':int(best[0]),'threshold':float(e[best[0]+1]),'criterion':float(best[1])}

edges = [-40 + i*50/256 for i in range(257)]
print('all-zero:', kittler_split([0]*256, edges, [-30,-5]))
ca = [0]*256; ca[100]=50; ca[160]=50
print('single-bin classes:', kittler_split(ca, edges, [-30,-5]))
cb = [0]*256
for pair in [(98,5),(99,20),(100,40),(101,20),(102,5),(158,3),(159,15),(160,60),(161,15),(162,3)]:
    cb[pair[0]] = pair[1]
print('bimodal:', kittler_split(cb, edges, [-30,-5]), 'edges[103]=', edges[103])
print('range excludes:', kittler_split(cb, edges, [-5,-1]))
c3=[0.0]*256; c3[100]=1.5; c3[101]=2.5; c3[160]=0.5; c3[161]=3.5
print('fractional:', kittler_split(c3, edges, [-30,-5]))
print('tiny B:', kittler_split([5], [0.0,1.0], [0.0,1.0]))
e4=[0.0,1.0,2.0,3.0,4.0]
print('B=4 (expect NO_VALID_SPLIT):', kittler_split([2.0,3.0,0.0,5.0], e4, [0.0,4.0]))
print('B=4b (expect OK s=1 t=2.0):', kittler_split([2.0,3.0,1.0,5.0], e4, [0.0,4.0]))
