
import math

def split_J(counts, centres, total, s):
    c0 = counts[: s + 1]
    c1 = counts[s + 1:]
    x0 = centres[: s + 1]
    x1 = centres[s + 1:]
    n0 = sum(c0)
    n1 = total - n0
    if not (n0 > 0.0) or not (n1 > 0.0):
        return None
    pos0 = sum(1 for c in c0 if c > 0.0)
    pos1 = sum(1 for c in c1 if c > 0.0)
    if pos0 < 2 or pos1 < 2:
        return None
    m0 = sum(ci * xi for ci, xi in zip(c0, x0)) / n0
    m1 = sum(ci * xi for ci, xi in zip(c1, x1)) / n1
    v0 = sum(ci * (xi - m0) ** 2 for ci, xi in zip(c0, x0)) / n0
    v1 = sum(ci * (xi - m1) ** 2 for ci, xi in zip(c1, x1)) / n1
    if not (v0 > 0.0) or not (v1 > 0.0):
        return None
    P0 = n0 / total
    P1 = n1 / total
    J = (1.0 + (P0 * math.log(v0) + P1 * math.log(v1))
         - 2.0 * (P0 * math.log(P0) + P1 * math.log(P1)))
    return J if math.isfinite(J) else None

def kittler(edges, counts):
    B = len(counts)
    centres = [0.5 * (edges[i] + edges[i + 1]) for i in range(B)]
    total = sum(counts)
    if not (total > 0.0):
        return None
    cand = []
    for s in range(B - 1):
        J = split_J(counts, centres, total, s)
        if J is not None:
            cand = cand + [(s, J)]
    if not cand:
        return None
    Jmin = min(J for pair in cand for J in [pair[1]])
    ok = [pair for pair in cand if pair[1] <= Jmin + 1e-12]
    s = ok[0][0]
    return (s, edges[s + 1], ok[0][1])

print(kittler([0,1,2,3,4], [1,2,3,4]))
print(kittler([0,1,2,3,4], [0,0,0,0]))
print(kittler([0,1,2,3,4,5,6], [5,5,0,0,4,4,0]))
print(kittler([0,1,2,3], [3,0,0,3]))
print(kittler([-2,-1,0,1,2], [1,1,0,1,1]))
print(kittler([0,1], [7]))
print(kittler([0,1,2], [2,2]))
