import math

def kittler_split(counts, bin_edges, threshold_range):
    try:
        c = [float(v) for v in counts]
        e = [float(v) for v in bin_edges]
        lo = float(threshold_range[0])
        hi = float(threshold_range[1])
    except (TypeError, ValueError, IndexError, KeyError):
        raise ValueError("numeric inputs required")
    B = len(c)
    if B < 1:
        raise ValueError("counts must contain at least one bin")
    if len(e) != B + 1:
        raise ValueError("bin_edges must contain exactly len(counts)+1 edges")
    if any((not math.isfinite(v)) or v < 0.0 for v in c):
        raise ValueError("counts must be finite and nonnegative")
    if any(not math.isfinite(v) for v in e):
        raise ValueError("bin_edges must be finite")
    if any(e[i + 1] <= e[i] for i in range(B)):
        raise ValueError("bin_edges must be increasing")
    if not math.isfinite(lo) or not math.isfinite(hi) or lo > hi:
        raise ValueError("threshold_range must be finite with lo <= hi")

    def stats(idxs):
        pos = sum(1 for i in idxs if c[i] > 0.0)
        n = sum(c[i] for i in idxs)
        if pos < 2 or not n > 0.0:
            return None
        x = [0.5 * (e[i] + e[i + 1]) for i in idxs]
        w = [c[i] for i in idxs]
        m = sum(wi * xi for wi, xi in zip(w, x)) / n
        v = sum(wi * (xi - m) ** 2 for wi, xi in zip(w, x)) / n
        if not v > 0.0:
            return None
        return (n, v)

    total = sum(c)
    if not total > 0.0:
        return {"status": "NO_VALID_SPLIT", "split_index": None, "threshold": None, "criterion": None}

    def candidate(s):
        if not (lo <= e[s + 1] <= hi):
            return None
        a = stats(range(0, s + 1))
        b = stats(range(s + 1, B))
        if a is None or b is None:
            return None
        p0 = a[0] / total
        p1 = b[0] / total
        j = (1.0
             + 2.0 * (p0 * math.log(math.sqrt(a[1])) + p1 * math.log(math.sqrt(b[1])))
             - 2.0 * (p0 * math.log(p0) + p1 * math.log(p1)))
        return (s, j)

    cands = [t for t in (candidate(s) for s in range(B - 1)) if t is not None]
    if len(cands) == 0:
        return {"status": "NO_VALID_SPLIT", "split_index": None, "threshold": None, "criterion": None}
    jmin = min(t[1] for t in cands)
    best = [t for t in cands if t[1] <= jmin + 1e-12][0]
    return {"status": "OK", "split_index": int(best[0]), "threshold": float(e[best[0] + 1]), "criterion": float(best[1])}

edges = [-40.0 + i * 50.0 / 256.0 for i in range(257)]
print("zeros:", kittler_split([0] * 256, edges, [-30, -5]))
c2 = [0] * 256
c2[100] = 5; c2[101] = 7; c2[150] = 3; c2[151] = 4
print("tie:", kittler_split(c2, edges, [-30, -5]))
print("B=1:", kittler_split([1.0], [0.0, 1.0], [0.0, 1.0]))
print("no-cand:", kittler_split([1.0, 2.0, 1.0], [0.0, 1.0, 2.0, 3.0], [0.5, 1.5]))
g = [1000.0 * math.exp(-0.5 * (((-40.0 + (i + 0.5) * 50.0 / 256.0) + 20.0) / 3.0) ** 2)
     + 900.0 * math.exp(-0.5 * (((-40.0 + (i + 0.5) * 50.0 / 256.0) + 10.0) / 2.5) ** 2)
     for i in range(256)]
print("bimodal:", kittler_split(g, edges, [-30, -5]))
h = [0.0] * 256
for i in range(60, 200):
    h[i] = 100.0
h[20] = 50.0
print("range-excl:", kittler_split(h, edges, [-30, -5]))
