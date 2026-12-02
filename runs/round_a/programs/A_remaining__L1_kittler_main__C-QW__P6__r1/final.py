"""Histogram-based Kittler minimum-error thresholding (MET).

Reads  input.json  from the current working directory:
    {"bin_edges": [B+1 strictly increasing finite numbers],
     "counts":    [B non-negative finite numbers, B >= 1]}
Writes result.json:
    {"status": "OK" | "NO_VALID_SPLIT" | "INVALID_INPUT",
     "split_index": int | None,
     "threshold":   float | None,
     "criterion":   float | None}

Method
------
Bin centres x_i = (edge_i + edge_{i+1}) / 2.  For every split s = 0..B-2,
class 0 holds bins 0..s and class 1 holds bins s+1..B-1.  Per class:
count share P, count-weighted mean and population variance (no sample
correction).  A class is invalid when it is empty or has non-positive
variance; per the specification, the variance is zero exactly when fewer
than two of the class bins carry a positive count, so validity is decided
by counting positive bins (never by a floating-point variance test).

Objective: J = 1 + 2[P0 ln(s0) + P1 ln(s1)] - 2[P0 ln(P0) + P1 ln(P1)].
Among valid splits, the smallest s with J(s) <= J_min + 1e-12 is chosen and
threshold = bin_edges[s+1].

Scanning uses left/right cumulative moments (O(B)) with the centres shifted
by the global weighted mean for numerical stability; the reported criterion
(and any split whose fast variance looks degenerate) is recomputed with an
exact two-pass fsum calculation.  Malformed input yields INVALID_INPUT with
null numeric fields and exit code 0.
"""
import json
import math
from pathlib import Path

INPUT_PATH = Path("input.json")
OUTPUT_PATH = Path("result.json")
TIE_TOL = 1e-12


def make_result(status, split_index=None, threshold=None, criterion=None):
    return {
        "status": status,
        "split_index": split_index,
        "threshold": threshold,
        "criterion": criterion,
    }


def to_finite_floats(values):
    if isinstance(values, (str, bytes)) or not isinstance(values, (list, tuple)):
        raise ValueError("expected a JSON array of numbers")
    out = []
    for v in values:
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            raise ValueError("non-numeric entry")
        f = float(v)
        if not math.isfinite(f):
            raise ValueError("non-finite entry")
        out.append(f)
    return out


def criterion_value(p0, p1, var0, var1):
    sig0 = math.sqrt(var0)
    sig1 = math.sqrt(var1)
    return (1.0
            + 2.0 * (p0 * math.log(sig0) + p1 * math.log(sig1))
            - 2.0 * (p0 * math.log(p0) + p1 * math.log(p1)))


def exact_split_stats(counts, d, lo, hi):
    """Two-pass, fsum-based count/variance for bins [lo, hi) on shifted centres."""
    n = math.fsum(counts[lo:hi])
    mean = math.fsum(counts[i] * d[i] for i in range(lo, hi)) / n
    var = math.fsum(counts[i] * (d[i] - mean) * (d[i] - mean)
                    for i in range(lo, hi)) / n
    return n, var


def usable_variance(var0, var1):
    return (var0 > 0.0 and var1 > 0.0
            and math.isfinite(var0) and math.isfinite(var1))


def kittler(edges, counts):
    b = len(counts)
    if b < 1 or len(edges) != b + 1:
        return make_result("INVALID_INPUT")
    for i in range(b):
        if not edges[i] < edges[i + 1]:
            return make_result("INVALID_INPUT")
    for c in counts:
        if c < 0.0:
            return make_result("INVALID_INPUT")

    # centres computed as a shift-free midpoint to avoid overflow
    centers = [edges[i] + 0.5 * (edges[i + 1] - edges[i]) for i in range(b)]
    total = math.fsum(counts)
    if not total > 0.0:
        return make_result("NO_VALID_SPLIT")

    # shift origin to the global weighted mean for numerical stability
    gmean = math.fsum(c * x for c, x in zip(counts, centers)) / total
    d = [x - gmean for x in centers]

    # cumulative class-0 statistics over bins 0..s
    l_n = [0.0] * b
    l_1 = [0.0] * b
    l_2 = [0.0] * b
    l_p = [0] * b
    n = 0.0
    s1 = 0.0
    s2 = 0.0
    p = 0
    for i in range(b):
        c = counts[i]
        if c > 0.0:
            p += 1
        n += c
        dd = d[i]
        s1 += c * dd
        s2 += c * dd * dd
        l_n[i] = n
        l_1[i] = s1
        l_2[i] = s2
        l_p[i] = p

    # cumulative class-1 statistics over bins s+1..b-1
    r_n = [0.0] * b
    r_1 = [0.0] * b
    r_2 = [0.0] * b
    r_p = [0] * b
    n = 0.0
    s1 = 0.0
    s2 = 0.0
    p = 0
    for i in range(b - 1, -1, -1):
        c = counts[i]
        if c > 0.0:
            p += 1
        n += c
        dd = d[i]
        s1 += c * dd
        s2 += c * dd * dd
        r_n[i] = n
        r_1[i] = s1
        r_2[i] = s2
        r_p[i] = p

    # single pass keeping the smallest s with J(s) <= running minimum + tol
    best_s = None
    best_j = None
    min_j = None
    for s in range(b - 1):
        # validity: each class needs at least two bins with positive count
        if l_p[s] < 2 or r_p[s + 1] < 2:
            continue
        n0 = l_n[s]
        n1 = r_n[s + 1]
        m0 = l_1[s] / n0
        var0 = l_2[s] / n0 - m0 * m0
        m1 = r_1[s + 1] / n1
        var1 = r_2[s + 1] / n1 - m1 * m1
        if not usable_variance(var0, var1):
            # true variances are positive here (>=2 positive bins per class);
            # the fast path may have cancelled, so recompute exactly
            n0, var0 = exact_split_stats(counts, d, 0, s + 1)
            n1, var1 = exact_split_stats(counts, d, s + 1, b)
            if not usable_variance(var0, var1):
                continue
        try:
            j = criterion_value(n0 / total, n1 / total, var0, var1)
        except (ValueError, OverflowError):
            continue
        if not math.isfinite(j):
            continue
        if best_s is None:
            best_s = s
            best_j = j
            min_j = j
        elif j < min_j:
            min_j = j
            if best_j > min_j + TIE_TOL:
                best_s = s
                best_j = j

    if best_s is None:
        return make_result("NO_VALID_SPLIT")

    # report the criterion at the chosen split with the exact computation
    n0, var0 = exact_split_stats(counts, d, 0, best_s + 1)
    n1, var1 = exact_split_stats(counts, d, best_s + 1, b)
    j = best_j
    if usable_variance(var0, var1):
        try:
            jx = criterion_value(n0 / total, n1 / total, var0, var1)
        except (ValueError, OverflowError):
            jx = None
        if jx is not None and math.isfinite(jx):
            j = jx

    return make_result("OK", int(best_s), float(edges[best_s + 1]), float(j))


def main():
    try:
        data = json.loads(INPUT_PATH.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            raise ValueError("input must be a JSON object")
        edges = to_finite_floats(data["bin_edges"])
        counts = to_finite_floats(data["counts"])
        result = kittler(edges, counts)
    except Exception:
        result = make_result("INVALID_INPUT")

    # final safety: never emit NaN/Infinity or malformed fields
    for key in ("threshold", "criterion"):
        v = result[key]
        if v is not None and not (isinstance(v, float) and math.isfinite(v)):
            result = make_result("INVALID_INPUT")
            break
    if result["split_index"] is not None and not isinstance(result["split_index"], int):
        result = make_result("INVALID_INPUT")
    try:
        payload = json.dumps(result, allow_nan=False)
    except (ValueError, TypeError):
        payload = json.dumps(make_result("INVALID_INPUT"), allow_nan=False)
    OUTPUT_PATH.write_text(payload, encoding="utf-8")


if __name__ == "__main__":
    main()