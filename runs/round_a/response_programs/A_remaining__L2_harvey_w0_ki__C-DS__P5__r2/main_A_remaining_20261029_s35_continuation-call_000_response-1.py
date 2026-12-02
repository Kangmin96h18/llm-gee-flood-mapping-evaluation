
import math

def kittler_split(counts, bin_edges, threshold_range):
    B = len(counts)
    if B < 1 or len(bin_edges) != B + 1:
        raise ValueError("length mismatch")
    c = [float(v) for v in counts]
    e = [float(v) for v in bin_edges]
    for v in c:
        if not math.isfinite(v) or v < 0.0:
            raise ValueError("bad count")
    for v in e:
        if not math.isfinite(v):
            raise ValueError("bad edge")
    for i in range(B):
        if not e[i] < e[i + 1]:
            raise ValueError("edges not increasing")
    lo = float(threshold_range[0]); hi = float(threshold_range[1])
    total = math.fsum(c)
    none = {"status": "NO_VALID_SPLIT", "split_index": None, "threshold": None, "criterion": None}
    if total <= 0.0:
        return none
    centers = [(e[i] + e[i + 1]) / 2.0 for i in range(B)]
    valid = []
    def stats(a, b):
        n = math.fsum(c[i] for i in range(a, b + 1))
        if n <= 0.0:
            return None
        pos = sum(1 for i in range(a, b + 1) if c[i] > 0.0)
        if pos < 2:
            return None
        mean = math.fsum(c[i] * centers[i] for i in range(a, b + 1)) / n
        var = math.fsum(c[i] * (centers[i] - mean) ** 2 for i in range(a, b + 1)) / n
        return n, var
    for s in range(B - 1):
        boundary = e[s + 1]
        if boundary < lo or boundary > hi:
            continue
        st0 = stats(0, s)
        st1 = stats(s + 1, B - 1)
        if st0 is None or st1 is None:
            continue
        n0, v0 = st0; n1, v1 = st1
        p0 = n0 / total; p1 = n1 / total
        J = (1.0 + 2.0 * (p0 * math.log(math.sqrt(v0)) + p1 * math.log(math.sqrt(v1)))
             - 2.0 * (p0 * math.log(p0) + p1 * math.log(p1)))
        valid.append((s, J))
    if not valid:
        return none
    jmin = min(j for _, j in valid)
    for s, J in valid:
        if J <= jmin + 1e-12:
            return {"status": "OK", "split_index": int(s), "threshold": float(e[s + 1]), "criterion": float(J)}
    return none

print(kittler_split([0]*4, [-2,-1,0,1,2], [-2,2]))
print(kittler_split([1,1,1,1], [0,1,2,3,4], [0,4]))
print(kittler_split([5,0,0,5], [0,1,2,3,4], [0,4]))
print(kittler_split([1,0,5,0,1], [-2,-1,0,1,2,3], [-2,3]))
