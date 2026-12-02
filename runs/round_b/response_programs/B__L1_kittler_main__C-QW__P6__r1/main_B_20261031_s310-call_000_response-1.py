
import math, json

def kittler(edges, counts):
    B = len(counts)
    centres = [0.5 * (edges[i] + edges[i + 1]) for i in range(B)]
    total = math.fsum(counts)
    if not (total > 0.0):
        return None
    candidates = []
    for s in range(B - 1):
        c0 = counts[: s + 1]
        c1 = counts[s + 1:]
        x0 = centres[: s + 1]
        x1 = centres[s + 1:]
        n0 = math.fsum(c0)
        n1 = total - n0
        if not (n0 > 0.0) or not (n1 > 0.0):
            continue
        pos0 = sum(1 for c in c0 if c > 0.0)
        pos1 = sum(1 for c in c1 if c > 0.0)
        if pos0 < 2 or pos1 < 2:
            continue
        m0 = math.fsum(ci * xi for ci, xi in zip(c0, x0)) / n0
        m1 = math.fsum(ci * xi for ci, xi in zip(c1, x1)) / n1
        v0 = math.fsum(ci * (xi - m0) ** 2 for ci, xi in zip(c0, x0)) / n0
        v1 = math.fsum(ci * (xi - m1) ** 2 for ci, xi in zip(c1, x1)) / n1
        if not (v0 > 0.0) or not (v1 > 0.0):
            continue
        P0 = n0 / total
        P1 = n1 / total
        J = (1.0 + (P0 * math.log(v0) + P1 * math.log(v1))
             - 2.0 * (P0 * math.log(P0) + P1 * math.log(P1)))
        if math.isfinite(J):
            candidates.append((s, J))
    if not candidates:
        return None
    Jmin = min(J for _, J in candidates)
    for s, J in candidates:
        if J <= Jmin + 1e-12:
            return {'split_index': s, 'threshold': edges[s + 1], 'criterion': J}
    return None

print(kittler([0,1,2,3,4], [1,2,3,4]))
print(kittler([0,1,2,3,4], [0,0,0,0]))
# bimodal-ish: two tight clusters
print(kittler([0,1,2,3,4,5,6], [5,5,0,0,4,4,0]))
# one class single positive bin only -> invalid split at extremes
print(kittler([0,1,2,3], [3,0,0,3]))
# tie scenario symmetric
print(kittler([-2,-1,0,1,2], [1,1,0,1,1]))
