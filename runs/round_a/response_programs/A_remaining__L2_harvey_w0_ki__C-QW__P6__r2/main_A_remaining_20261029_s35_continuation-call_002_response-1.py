import math, json

def class_stats(c, x):
    pos = sum(1 for v in c if v > 0.0)
    n = sum(c)
    if pos < 2 or not (n > 0.0):
        return None
    m = sum(ci * xi for ci, xi in zip(c, x)) / n
    var = sum(ci * (xi - m) ** 2 for ci, xi in zip(c, x)) / n
    if not (var > 0.0):
        return None
    return (n, m, var)

def J_of(c, x, s):
    edge_ok = True
    a = class_stats(c[:s+1], x[:s+1])
    b = class_stats(c[s+1:], x[s+1:])
    if a is None or b is None:
        return None
    n0, m0, v0 = a
    n1, m1, v1 = b
    total = n0 + n1
    P0 = n0 / total
    P1 = n1 / total
    J = (1.0 + 2.0 * (P0 * math.log(math.sqrt(v0)) + P1 * math.log(math.sqrt(v1)))
         - 2.0 * (P0 * math.log(P0) + P1 * math.log(P1)))
    return J if math.isfinite(J) else None

def kittler(c, e, lo, hi):
    B = len(c)
    x = [0.5 * (e[i] + e[i+1]) for i in range(B)]
    cand = [(s, J_of(c, x, s)) for s in range(B-1) if lo <= e[s+1] <= hi]
    good = [(s, J) for (s, J) in cand if J is not None]
    if len(good) == 0:
        return {"status": "NO_VALID_SPLIT", "split_index": None, "threshold": None, "criterion": None}
    jm = min([J for (_, J) in good])
    sel = [(s, J) for (s, J) in good if J <= jm + 1e-12]
    s, J = sel[0]
    return {"status": "OK", "split_index": int(s), "threshold": float(e[s+1]), "criterion": float(J)}

edges = [-40.0 + i * (50.0 / 256.0) for i in range(257)]
ok_map = all(int(round(((-40.0 + i * (50.0/256.0)) + 40.0) * 256 / 50)) == i for i in range(256))

pre = []
r_pre = kittler([float(v) for v in pre], edges, -30.0, -5.0)

syn = [1000*math.exp(-((0.5*(edges[i]+edges[i+1])+20.0)**2)/32.0) + 1000*math.exp(-((0.5*(edges[i]+edges[i+1])+8.0)**2)/32.0) for i in range(256)]
r_syn = kittler(syn, edges, -30.0, -5.0)

zero = kittler([0.0]*256, edges, -30.0, -5.0)
t1 = kittler([1.0,1,10,10], [0,1,2,3,4], 1, 3)
t2 = kittler([5.0,5], [0,1,2], 1, 1)
t3 = kittler([0.0,5,5,0], [0,1,2,3,4], 2, 3)
t4 = kittler([7.0], [0,1], 0, 1)
t5 = kittler([10.0,10,10,10], [0,1,2,3,4], 3, 3)
t6 = kittler([0.5,2.5,3.0,0.25], [0,1,2,3,4], 1, 4)
print(json.dumps({'ok_map': ok_map, 'pre_len': len(pre), 'r_pre': r_pre, 'r_syn': r_syn,
                  'zero': zero, 't1': t1, 't2': t2, 't3': t3, 't4': t4, 't5': t5, 't6': t6}))
