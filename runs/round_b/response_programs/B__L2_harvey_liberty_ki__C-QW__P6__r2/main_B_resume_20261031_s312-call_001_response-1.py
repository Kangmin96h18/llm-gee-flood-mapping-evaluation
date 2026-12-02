import math, json

def kittler_split(counts, bin_edges, threshold_range):
    c = [float(v) for v in counts]
    e = [float(v) for v in bin_edges]
    B = len(c)
    if B < 1: raise ValueError('B<1')
    if len(e) != B + 1: raise ValueError('edge len')
    for v in c:
        if not math.isfinite(v) or v < 0.0: raise ValueError('counts')
    for v in e:
        if not math.isfinite(v): raise ValueError('edges')
    for i in range(B):
        if not (e[i] < e[i+1]): raise ValueError('edges increasing')
    lo = float(threshold_range[0]); hi = float(threshold_range[1])
    no_split = {'status':'NO_VALID_SPLIT','split_index':None,'threshold':None,'criterion':None}
    centres = [(e[i]+e[i+1])*0.5 for i in range(B)]
    positive = [1 if v > 0.0 else 0 for v in c]
    candidates = []
    for s in range(B-1):
        edge = e[s+1]
        if edge < lo or edge > hi: continue
        c0 = c[:s+1]; c1 = c[s+1:]
        if sum(positive[:s+1]) < 2 or sum(positive[s+1:]) < 2: continue
        n0 = math.fsum(c0); n1 = math.fsum(c1)
        if n0 <= 0.0 or n1 <= 0.0: continue
        x0 = centres[:s+1]; x1 = centres[s+1:]
        m0 = math.fsum(ci*xi for ci,xi in zip(c0,x0))/n0
        m1 = math.fsum(ci*xi for ci,xi in zip(c1,x1))/n1
        v0 = math.fsum(ci*(xi-m0)**2 for ci,xi in zip(c0,x0))/n0
        v1 = math.fsum(ci*(xi-m1)**2 for ci,xi in zip(c1,x1))/n1
        if v0 <= 0.0 or v1 <= 0.0: continue
        tot = n0+n1; P0 = n0/tot; P1 = n1/tot
        J = 1.0 + 2.0*(P0*math.log(math.sqrt(v0)) + P1*math.log(math.sqrt(v1))) - 2.0*(P0*math.log(P0) + P1*math.log(P1))
        candidates.append((s,J))
    if not candidates: return no_split
    jmin = min(J for _,J in candidates)
    for s,J in candidates:
        if J <= jmin + 1e-12:
            return {'status':'OK','split_index':int(s),'threshold':float(e[s+1]),'criterion':float(J)}
    return no_split

def brute(counts, edges, lo, hi):
    B = len(counts); res = []
    for s in range(B-1):
        if not (lo <= edges[s+1] <= hi): continue
        def stats(c, x):
            n = sum(c); pn = sum(1 for v in c if v > 0)
            if pn < 2 or n <= 0: return None
            m = sum(ci*xi for ci,xi in zip(c,x))/n
            var = sum(ci*xi*xi for ci,xi in zip(c,x))/n - m*m
            return n, var
        x0 = [(edges[i]+edges[i+1])/2 for i in range(s+1)]
        x1 = [(edges[i]+edges[i+1])/2 for i in range(s+1,B)]
        a = stats(counts[:s+1], x0); b = stats(counts[s+1:], x1)
        if a is None or b is None or a[1] <= 0 or b[1] <= 0: continue
        tot = a[0]+b[0]; P0 = a[0]/tot; P1 = b[0]/tot
        J = 1 + 2*(P0*math.log(math.sqrt(a[1])) + P1*math.log(math.sqrt(b[1]))) - 2*(P0*math.log(P0) + P1*math.log(P1))
        res.append((s, edges[s+1], J))
    if not res: return None
    jmin = min(r[2] for r in res)
    for r in res:
        if r[2] <= jmin + 1e-12: return r
    return None

edges = [-40 + i*(50/256) for i in range(257)]
centres = [(edges[i]+edges[i+1])/2 for i in range(256)]
counts = [1000*math.exp(-(x+20)**2/4) + 900*math.exp(-(x+12)**2/6) for x in centres]
r1 = kittler_split(counts, edges, [-30,-5]); b1 = brute(counts, edges, -30, -5)

# deterministic pseudo-random cross-checks
seed = 12345
def nxt():
    global seed
    seed = (1103515245*seed + 12345) % 2147483648
    return seed / 2147483648.0

agree = True; maxdiff = 0.0; nok = 0
for t in range(30):
    B = [8, 64, 256][t % 3]
    ed = [i*(40.0/B) - 30 for i in range(B+1)]
    rc = [nxt()*100 for _ in range(B)]
    if t % 4 == 0:
        for i in range(0, B, 2): rc[i] = 0.0
    if t % 5 == 0:
        rc = [0.0]*B
        for i in (B//5, B//4, 3*B//4, 4*B//5): rc[i] = 3.0
    lo, hi = -20, 5
    a = kittler_split(rc, ed, [lo,hi]); bb = brute(rc, ed, lo, hi)
    if bb is None:
        if a['status'] != 'NO_VALID_SPLIT': agree = False
    else:
        nok += 1
        if a['status'] != 'OK' or a['split_index'] != bb[0] or abs(a['threshold']-bb[1]) > 1e-12:
            agree = False
        else:
            maxdiff = max(maxdiff, abs(a['criterion']-bb[2]))

c2 = [0]*256; c2[60] = 5; c2[100] = 7
c4 = [0]*256; c4[60] = 5; c4[70] = 3; c4[100] = 7; c4[110] = 2
out = {
 'bimodal': r1, 'bimodal_brute': list(b1) if b1 else None,
 'agree': agree, 'max_crit_diff': maxdiff, 'n_ok_cases': nok,
 'zeros': kittler_split([0]*256, edges, [-30,-5]),
 'twobins': kittler_split(c2, edges, [-30,-5]),
 'fourbins': kittler_split(c4, edges, [-30,-5]),
 'tinyB': kittler_split([1,1], [0,1,2], [0.5,1.5]),
 'B1': kittler_split([5], [0,1], [0,1]),
 'incl': kittler_split([3,1,4,1], [0,1,2,3,4], [1,2]),
}
print(json.dumps(out))
