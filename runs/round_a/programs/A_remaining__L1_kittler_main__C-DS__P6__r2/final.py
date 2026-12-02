import json
import math
from pathlib import Path


def _is_finite_number(value):
    if isinstance(value, bool):
        return False
    if isinstance(value, (int, float)):
        try:
            return math.isfinite(float(value))
        except (OverflowError, ValueError):
            return False
    return False


def _invalid():
    return {
        "status": "INVALID_INPUT",
        "split_index": None,
        "threshold": None,
        "criterion": None,
    }


def _no_split():
    return {
        "status": "NO_VALID_SPLIT",
        "split_index": None,
        "threshold": None,
        "criterion": None,
    }


def _welford_forward(centers, weights, B):
    """Prefix (W, mean, M2, n_positive) for bins 0..i-1."""
    pw = [0.0] * (B + 1)
    pm = [0.0] * (B + 1)
    pM = [0.0] * (B + 1)
    pn = [0] * (B + 1)
    w, m, M, n = 0.0, 0.0, 0.0, 0
    for i in range(B):
        c = weights[i]
        x = centers[i]
        if c > 0.0:
            n += 1
            wn = w + c
            delta = x - m
            m = m + (c * delta) / wn
            M = M + c * delta * (x - m)
            w = wn
        pw[i + 1] = w
        pm[i + 1] = m
        pM[i + 1] = M
        pn[i + 1] = n
    return pw, pm, pM, pn


def _welford_backward(centers, weights, B):
    """Suffix (W, mean, M2, n_positive) for bins j..B-1, indexed by j."""
    sw = [0.0] * (B + 1)
    sm = [0.0] * (B + 1)
    sM = [0.0] * (B + 1)
    sn = [0] * (B + 1)
    w, m, M, n = 0.0, 0.0, 0.0, 0
    for i in range(B - 1, -1, -1):
        c = weights[i]
        x = centers[i]
        if c > 0.0:
            n += 1
            wn = w + c
            delta = x - m
            m = m + (c * delta) / wn
            M = M + c * delta * (x - m)
            w = wn
        sw[i] = w
        sm[i] = m
        sM[i] = M
        sn[i] = n
    return sw, sm, sM, sn


def solve(data):
    if not isinstance(data, dict):
        return _invalid()

    edges = data.get("bin_edges")
    counts = data.get("counts")

    if not isinstance(edges, list) or not isinstance(counts, list):
        return _invalid()

    B = len(counts)
    if B < 1 or len(edges) != B + 1:
        return _invalid()

    edge_vals = []
    for e in edges:
        if not _is_finite_number(e):
            return _invalid()
        edge_vals.append(float(e))
    for i in range(B):
        if not edge_vals[i] < edge_vals[i + 1]:
            return _invalid()

    weight_vals = []
    for c in counts:
        if not _is_finite_number(c):
            return _invalid()
        cf = float(c)
        if cf < 0.0:
            return _invalid()
        weight_vals.append(cf)

    try:
        total = math.fsum(weight_vals)
    except (OverflowError, ValueError):
        return _invalid()
    if not math.isfinite(total) or total <= 0.0:
        return _no_split()

    centers = [
        edge_vals[i] + (edge_vals[i + 1] - edge_vals[i]) / 2.0 for i in range(B)
    ]

    pw, pm, pM, pn = _welford_forward(centers, weight_vals, B)
    sw, sm, sM, sn = _welford_backward(centers, weight_vals, B)

    candidates = []
    for s in range(B - 1):
        k = s + 1
        W0 = pw[k]
        W1 = sw[k]
        n0 = pn[k]
        n1 = sn[k]
        if n0 < 2 or n1 < 2:
            continue
        if not (W0 > 0.0 and W1 > 0.0):
            continue
        var0 = pM[k] / W0
        var1 = sM[k] / W1
        if not (math.isfinite(var0) and math.isfinite(var1)):
            continue
        if not (var0 > 0.0 and var1 > 0.0):
            continue
        P0 = W0 / total
        P1 = W1 / total
        if not (P0 > 0.0 and P1 > 0.0):
            continue
        # 2*P*ln(sigma) = P*ln(variance)
        J = (
            1.0
            + (P0 * math.log(var0) + P1 * math.log(var1))
            - 2.0 * (P0 * math.log(P0) + P1 * math.log(P1))
        )
        if not math.isfinite(J):
            continue
        candidates.append((s, J))

    if not candidates:
        return _no_split()

    j_min = min(J for _, J in candidates)
    limit = j_min + 1e-12
    for s, J in candidates:
        if J <= limit:
            return {
                "status": "OK",
                "split_index": int(s),
                "threshold": float(edge_vals[s + 1]),
                "criterion": float(J),
            }

    # Unreachable fallback (the minimum always satisfies the limit).
    s, J = candidates[0]
    return {
        "status": "OK",
        "split_index": int(s),
        "threshold": float(edge_vals[s + 1]),
        "criterion": float(J),
    }


def main():
    result = _invalid()
    try:
        data = json.loads(Path("input.json").read_text(encoding="utf-8"))
    except Exception:
        data = None
    try:
        computed = solve(data)
        if isinstance(computed, dict):
            result = computed
    except Exception:
        result = _invalid()
    Path("result.json").write_text(
        json.dumps(result, allow_nan=False), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
