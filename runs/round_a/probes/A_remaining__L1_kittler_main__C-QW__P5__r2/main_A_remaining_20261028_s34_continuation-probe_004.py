import math

TOL = 1e-12

def class_stats(counts, centres, lo, hi):
    n = sum(counts[lo:hi])
    posn = len([i for i in range(lo, hi) if counts[i] > 0.0])
    if n <= 0.0 or posn < 2:
        return None
    mu = sum(counts[i]*centres[i] for i in range(lo, hi)) / n
    vv = sum(counts[i]*(centres[i]-mu)*(centres[i]-mu) for i in range(lo, hi)) / n
    if not vv > 0.0:
        return None
    return (n, mu, vv)

def jslow(counts, bin_edges, s):
    B = len(counts)
    centres = [0.5*(bin_edges[i]+bin_edges[i+1]) for i in range(B)]
    total = sum(counts)
    if total <= 0.0:
        return None
    a = class_stats(counts, centres, 0, s+1)
    b = class_stats(counts, centres, s+1, B)
    if a is None or b is None:
        return None
    n0 = a[0]; v0 = a[2]
    n1 = b[0]; v1 = b[2]
    p0 = n0/total; p1 = n1/total
    j = 1.0 + 2.0*(p0*math.log(math.sqrt(v0)) + p1*math.log(math.sqrt(v1))) - 2.0*(p0*math.log(p0) + p1*math.log(p1))
    if not math.isfinite(j):
        return None
    return j

def slow_kittler(counts, bin_edges):
    B = len(counts)
    if B < 2:
        return None
    js = [jslow(counts, bin_edges, s) for s in range(B-1)]
    vals = [j for j in js if j is not None]
    if len(vals) == 0:
        return None
    jm = min(vals)
    sel = [s for s in range(B-1) if js[s] is not None and js[s] <= jm + TOL]
    s = min(sel)
    return (s, js[s], bin_edges[s+1])

def jfast(counts, centres, total, postot, pn, py, py2, ppos, qn, qz, qz2, s):
    k = s+1
    if ppos[k] < 2 or postot - ppos[k] < 2:
        return None
    n0 = pn[k]; n1 = qn[k]
    if not (n0 > 0.0 and n1 > 0.0):
        return None
    m0 = py[k]/n0; m1 = qz[k]/n1
    v0 = py2[k]/n0 - m0*m0
    v1 = qz2[k]/n1 - m1*m1
    if not (v0 > 0.0 and v1 > 0.0):
        return None
    p0 = n0/total; p1 = n1/total
    j = 1.0 + 2.0*(p0*math.log(math.sqrt(v0)) + p1*math.log(math.sqrt(v1))) - 2.0*(p0*math.log(p0) + p1*math.log(p1))
    if not math.isfinite(j):
        return None
    return j

def fast_kittler(counts, bin_edges):
    B = len(counts)
    if B < 2:
        return None
    centres = [0.5*(bin_edges[i]+bin_edges[i+1]) for i in range(B)]
    total = sum(counts)
    if not total > 0.0:
        return None
    left = centres[0]; right = centres[B-1]
    yv = [centres[i]-left for i in range(B)]
    zv = [right-centres[i] for i in range(B)]
    pn = [sum(counts[:k]) for k in range(B+1)]
    py = [sum(counts[i]*yv[i] for i in range(k)) for k in range(B+1)]
    py2 = [sum(counts[i]*yv[i]*yv[i] for i in range(k)) for k in range(B+1)]
    ppos = [len([i for i in range(k) if counts[i] > 0.0]) for k in range(B+1)]
    qn = [sum(counts[k:]) for k in range(B+1)]
    qz = [sum(counts[i]*zv[i] for i in range(k, B)) for k in range(B+1)]
    qz2 = [sum(counts[i]*zv[i]*zv[i] for i in range(k, B)) for k in range(B+1)]
    js = [jfast(counts, centres, total, ppos[B], pn, py, py2, ppos, qn, qz, qz2, s) for s in range(B-1)]
    vals = [j for j in js if j is not None]
    if len(vals) == 0:
        return None
    jm = min(vals)
    sel = [s for s in range(B-1) if js[s] is not None and js[s] <= jm + TOL]
    s = min(sel)
    return (s, js[s], bin_edges[s+1])

print("check1 fast", fast_kittler([1,2,3,4],[0,1,2,3,4]))
print("check1 slow", slow_kittler([1,2,3,4],[0,1,2,3,4]))
print("check2", fast_kittler([0,0,0,0],[0,1,2,3,4]), slow_kittler([0,0,0,0],[0,1,2,3,4]))
print("uniform4", fast_kittler([1,1,1,1],[0,1,2,3,4]), slow_kittler([1,1,1,1],[0,1,2,3,4]))
print("sym6", fast_kittler([1,2,3,3,2,1],[0,1,2,3,4,5,6]), slow_kittler([1,2,3,3,2,1],[0,1,2,3,4,5,6]))
print("zeros_between", fast_kittler([5,0,5,0,5],[0,1,2,3,4,5]), slow_kittler([5,0,5,0,5],[0,1,2,3,4,5]))
print("zero_mid", fast_kittler([5,5,0,5,5],[0,1,2,3,4,5]), slow_kittler([5,5,0,5,5],[0,1,2,3,4,5]))
print("two_bins", fast_kittler([3,4],[0,1,2]), slow_kittler([3,4],[0,1,2]))
print("one_bin", fast_kittler([7],[0,1]), slow_kittler([7],[0,1]))
print("frac", fast_kittler([0.5,0.0,2.25,7.125,3.5],[10.0,10.5,11.0,11.5,12.0,12.5]), slow_kittler([0.5,0.0,2.25,7.125,3.5],[10.0,10.5,11.0,11.5,12.0,12.5]))

def rndn(a):
    x = (a*6364136223846793005 + 1442695040888963407) % 2**64
    return (x >> 33) / 2**31

def trial(t):
    B = 2 + int(rndn(t*1000+0)*16)
    steps = [rndn(t*1000+i+1)*4+1e-3 for i in range(B+1)]
    x0 = rndn(t*1000+99)*20-10
    edges = [x0 + sum(steps[:k]) for k in range(B+2)]
    mode = rndn(t*1000+500)
    rs = [rndn(t*1000+600+i) for i in range(B)]
    if mode < 0.33:
        counts = [(0.0 if r < 0.4 else r*50) for r in rs]
    elif mode < 0.66:
        counts = [r*r*200 for r in rs]
    else:
        counts = [int(r*30) for r in rs]
    a = fast_kittler(counts, edges)
    b = slow_kittler(counts, edges)
    if (a is None) != (b is None):
        return ("NONE-MISMATCH", counts, edges, a, b)
    if a is None:
        return None
    if a[0] != b[0] or abs(a[1]-b[1]) > 1e-9 or abs(a[2]-b[2]) > 1e-12:
        return ("VAL-MISMATCH", counts, edges, a, b)
    return None

results = [trial(t) for t in range(250)]
bad = [r for r in results if r is not None]
print("bad", len(bad))
print("first bad", bad[:1])

def trial_offset(t):
    B = 3 + int(rndn(t*77+1)*10)
    edges = [1000000.0 + i*0.001 + rndn(t*77+i+2)*1e-5 for i in range(B+1)]
    edges = [e + sum(edges[:0]) for e in edges]
    counts = [rndn(t*77+i+400)*10 for i in range(B)]
    a = fast_kittler(counts, edges)
    b = slow_kittler(counts, edges)
    if (a is None) != (b is None):
        return ("NONE-MISMATCH", counts, edges, a, b)
    if a is None:
        return None
    if a[0] != b[0] or abs(a[1]-b[1]) > 1e-9:
        return ("VAL-MISMATCH", counts, edges, a, b, abs(a[1]-b[1]))
    return None

res2 = [trial_offset(t) for t in range(150)]
bad2 = [r for r in res2 if r is not None]
print("bad_offset", len(bad2))
print("first bad offset", bad2[:1])