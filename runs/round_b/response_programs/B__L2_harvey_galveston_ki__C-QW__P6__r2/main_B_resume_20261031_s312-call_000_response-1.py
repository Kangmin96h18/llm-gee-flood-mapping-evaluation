import math

def kittler_split(counts, bin_edges, threshold_range):
    if hasattr(counts, "tolist"):
        counts = counts.tolist()
    if hasattr(bin_edges, "tolist"):
        bin_edges = bin_edges.tolist()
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
    centres = [0.5 * (e[i] + e[i + 1]) for i in range(B)]
    total = math.fsum(c)
    if not total > 0.0:
        return {"status": "NO_VALID_SPLIT", "split_index": None, "threshold": None, "criterion": None}
    candidates = []
    for s in range(B - 1):
        if not (lo <= e[s + 1] <= hi):
            continue
        i0 = range(0, s + 1)
        i1 = range(s + 1, B)
        if sum(1 for i in i0 if c[i] > 0.0) < 2 or sum(1 for i in i1 if c[i] > 0.0) < 2:
            continue
        n0 = math.fsum(c[i] for i in i0)
        n1 = math.fsum(c[i] for i in i1)
        if n0 <= 0.0 or n1 <= 0.0:
            continue
        m0 = math.fsum(c[i] * centres[i] for i in i0) / n0
        m1 = math.fsum(c[i] * centres[i] for i in i1) / n1
        v0 = math.fsum(c[i] * (centres[i] - m0) ** 2 for i in i0) / n0
        v1 = math.fsum(c[i] * (centres[i] - m1) ** 2 for i in i1) / n1
        if not (v0 > 0.0 and v1 > 0.0):
            continue
        p0 = n0 / total
        p1 = n1 / total
        j = 1.0 + 2.0 * (p0 * math.log(math.sqrt(v0)) + p1 * math.log(math.sqrt(v1))) - 2.0 * (p0 * math.log(p0) + p1 * math.log(p1))
        candidates.append((s, j))
    if not candidates:
        return {"status": "NO_VALID_SPLIT", "split_index": None, "threshold": None, "criterion": None}
    jmin = min(j for _, j in candidates)
    s_sel, j_sel = next((s, j) for s, j in candidates if j <= jmin + 1e-12)
    return {"status": "OK", "split_index": int(s_sel), "threshold": float(e[s_sel + 1]), "criterion": float(j_sel)}

edges = [-40.0 + i * 50.0 / 256.0 for i in range(257)]
print("zeros:", kittler_split([0] * 256, edges, [-30, -5]))
c2 = [0] * 256
c2[100] = 5; c2[101] = 7; c2[150] = 3; c2[151] = 4
print("tie:", kittler_split(c2, edges, [-30, -5]))
print("B=1:", kittler_split([1.0], [0.0, 1.0], [0.0, 1.0]))
print("no-cand:", kittler_split([1.0, 2.0, 1.0], [0.0, 1.0, 2.0, 3.0], [0.5, 1.5]))
g = []
for i in range(256):
    x = -40.0 + (i + 0.5) * 50.0 / 256.0
    g.append(1000.0 * math.exp(-0.5 * ((x + 20.0) / 3.0) ** 2) + 900.0 * math.exp(-0.5 * ((x + 10.0) / 2.5) ** 2))
print("bimodal:", kittler_split(g, edges, [-30, -5]))
