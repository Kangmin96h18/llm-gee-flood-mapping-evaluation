import math, json

def kittler_split(counts, bin_edges, threshold_range):
    c = [float(v) for v in counts]
    e = [float(v) for v in bin_edges]
    lo = float(threshold_range[0])
    hi = float(threshold_range[1])
    B = len(c)
    if B < 1:
        raise ValueError("counts must have at least one bin")
    if len(e) != B + 1:
        raise ValueError("bin_edges must have exactly len(counts)+1 entries")
    for v in c:
        if not math.isfinite(v) or v < 0.0:
            raise ValueError("counts must be finite and nonnegative")
    for v in e:
        if not math.isfinite(v):
            raise ValueError("bin edges must be finite")
    for i in range(B):
        if e[i + 1] <= e[i]:
            raise ValueError("bin edges must be strictly increasing")
    centres = [0.5 * (e[i] + e[i + 1]) for i in range(B)]
    candidates = []
    for s in range(B - 1):
        edge = e[s + 1]
        if edge < lo or edge > hi:
            continue
        c0 = c[:s + 1]; c1 = c[s + 1:]
        x0 = centres[:s + 1]; x1 = centres[s + 1:]
        pos0 = sum(1 for v in c0 if v > 0.0)
        pos1 = sum(1 for v in c1 if v > 0.0)
        if pos0 < 2 or pos1 < 2:
            continue
        n0 = math.fsum(c0); n1 = math.fsum(c1)
        if not (n0 > 0.0) or not (n1 > 0.0):
            continue
        total = n0 + n1
        m0 = math.fsum(ci * xi for ci, xi in zip(c0, x0)) / n0
        m1 = math.fsum(ci * xi for ci, xi in zip(c1, x1)) / n1
        v0 = math.fsum(ci * (xi - m0) ** 2 for ci, xi in zip(c0, x0)) / n0
        v1 = math.fsum(ci * (xi - m1) ** 2 for ci, xi in zip(c1, x1)) / n1
        if not (v0 > 0.0) or not (v1 > 0.0):
            continue
        P0 = n0 / total; P1 = n1 / total
        J = (1.0 + 2.0 * (P0 * math.log(math.sqrt(v0)) + P1 * math.log(math.sqrt(v1)))
             - 2.0 * (P0 * math.log(P0) + P1 * math.log(P1)))
        if not math.isfinite(J):
            continue
        candidates.append((s, J))
    if not candidates:
        return {"status": "NO_VALID_SPLIT", "split_index": None, "threshold": None, "criterion": None}
    j_min = min(j for _, j in candidates)
    for s, J in candidates:
        if J <= j_min + 1e-12:
            return {"status": "OK", "split_index": int(s), "threshold": float(e[s + 1]), "criterion": float(J)}
    return {"status": "NO_VALID_SPLIT", "split_index": None, "threshold": None, "criterion": None}

edges = [-40.0 + i * (50.0 / 256.0) for i in range(257)]
# round-trip bin mapping check
ok_map = all(int(round(((-40.0 + i * (50.0/256.0)) + 40.0) * 256 / 50)) == i for i in range(256))

pre = []
r_pre = kittler_split(pre, edges, (-30.0, -5.0))

# synthetic bimodal
syn = [0.0]*256
for i in range(256):
    x = 0.5*(edges[i]+edges[i+1])
    syn[i] = 1000*math.exp(-((x+20.0)**2)/(2*16.0)) + 1000*math.exp(-((x+8.0)**2)/(2*16.0))
r_syn = kittler_split(syn, edges, (-30.0, -5.0))

zero = kittler_split([0]*256, edges, (-30.0, -5.0))
t1 = kittler_split([1,1,10,10], [0,1,2,3,4], [1,3])          # expect s=1 threshold=2
t2 = kittler_split([5,5], [0,1,2], [1,1])                     # expect NO_VALID_SPLIT
t3 = kittler_split([0,5,5,0], [0,1,2,3,4], [2,3])             # expect NO_VALID_SPLIT
t4 = kittler_split([7], [0,1], [0,1])                          # B=1 -> NO_VALID_SPLIT
# candidate range restriction: only s with edge in [lo,hi]
t5 = kittler_split([10,10,10,10], [0,1,2,3,4], [3,3])         # s=2 -> threshold 3
# fractional counts allowed
t6 = kittler_split([0.5,2.5,3.0,0.25], [0,1,2,3,4], [1,4])
print(json.dumps({'ok_map': ok_map, 'pre_len': len(pre), 'r_pre': r_pre, 'r_syn': r_syn,
                  'zero': zero, 't1': t1, 't2': t2, 't3': t3, 't4': t4, 't5': t5, 't6': t6}))
