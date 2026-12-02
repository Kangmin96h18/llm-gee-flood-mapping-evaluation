import json
import math
from pathlib import Path


def invalid_input():
    return {
        "status": "INVALID_INPUT",
        "split_index": None,
        "threshold": None,
        "criterion": None,
    }


def no_valid_split():
    return {
        "status": "NO_VALID_SPLIT",
        "split_index": None,
        "threshold": None,
        "criterion": None,
    }


def solve(data):
    try:
        edges_raw = data["bin_edges"]
        counts_raw = data["counts"]
    except Exception:
        return invalid_input()

    if not isinstance(edges_raw, list) or not isinstance(counts_raw, list):
        return invalid_input()

    if len(edges_raw) != len(counts_raw) + 1:
        return invalid_input()

    B = len(counts_raw)
    if B < 1:
        return invalid_input()

    try:
        edges = [float(v) for v in edges_raw]
        counts = [float(v) for v in counts_raw]
    except Exception:
        return invalid_input()

    if any(not math.isfinite(v) for v in edges):
        return invalid_input()
    if any(not math.isfinite(v) for v in counts):
        return invalid_input()
    if any(c < 0.0 for c in counts):
        return invalid_input()

    # Input promises strictly increasing edges. Keep this as robustness.
    if any(edges[i] >= edges[i + 1] for i in range(B)):
        return invalid_input()

    total_count = math.fsum(counts)
    if total_count <= 0.0:
        return no_valid_split()

    centres = [(edges[i] + edges[i + 1]) / 2.0 for i in range(B)]

    # Shifting the centres improves numerical stability; variance is shift-invariant.
    ref = edges[0] / 2.0 + edges[-1] / 2.0
    x = [v - ref for v in centres]

    # Suffix statistics for class 1: bins k .. B-1.
    suffix_n = [0.0] * (B + 1)
    suffix_m2 = [0.0] * (B + 1)
    suffix_pos = [0] * (B + 1)

    n = 0.0
    mean = 0.0
    m2 = 0.0
    pos = 0

    for k in range(B - 1, -1, -1):
        c = counts[k]
        if c > 0.0:
            if n == 0.0:
                n = c
                mean = x[k]
                m2 = 0.0
                pos = 1
            else:
                new_n = n + c
                delta = x[k] - mean
                new_mean = mean + (c / new_n) * delta
                m2 += c * delta * (x[k] - new_mean)
                mean = new_mean
                n = new_n
                pos += 1

        suffix_n[k] = n
        suffix_m2[k] = m2
        suffix_pos[k] = pos

    def criterion_for(n0, m20, n1, m21):
        p0 = n0 / total_count
        p1 = n1 / total_count
        sigma0 = math.sqrt(m20 / n0)
        sigma1 = math.sqrt(m21 / n1)

        return (
            1.0
            + 2.0 * (p0 * math.log(sigma0) + p1 * math.log(sigma1))
            - 2.0 * (p0 * math.log(p0) + p1 * math.log(p1))
        )

    def valid_splits():
        n0 = 0.0
        mean0 = 0.0
        m20 = 0.0
        pos0 = 0

        for s in range(B - 1):
            c = counts[s]
            if c > 0.0:
                if n0 == 0.0:
                    n0 = c
                    mean0 = x[s]
                    m20 = 0.0
                    pos0 = 1
                else:
                    new_n0 = n0 + c
                    delta = x[s] - mean0
                    new_mean0 = mean0 + (c / new_n0) * delta
                    m20 += c * delta * (x[s] - new_mean0)
                    mean0 = new_mean0
                    n0 = new_n0
                    pos0 += 1

            k = s + 1
            n1 = suffix_n[k]
            m21 = suffix_m2[k]
            pos1 = suffix_pos[k]

            if pos0 >= 2 and pos1 >= 2 and n0 > 0.0 and n1 > 0.0:
                try:
                    j = criterion_for(n0, m20, n1, m21)
                except (ValueError, ZeroDivisionError, OverflowError):
                    continue
                if math.isfinite(j):
                    yield s, j

    min_j = None
    found = False

    for _, j in valid_splits():
        found = True
        if min_j is None or j < min_j:
            min_j = j

    if not found or min_j is None:
        return no_valid_split()

    limit = min_j + 1e-12

    for s, j in valid_splits():
        if j <= limit:
            return {
                "status": "OK",
                "split_index": s,
                "threshold": float(edges[s + 1]),
                "criterion": float(j),
            }

    return no_valid_split()


def main():
    try:
        data = json.loads(Path("input.json").read_text(encoding="utf-8"))
        result = solve(data)
    except Exception:
        result = invalid_input()

    try:
        Path("result.json").write_text(
            json.dumps(result, allow_nan=False),
            encoding="utf-8",
        )
    except Exception:
        Path("result.json").write_text(
            json.dumps(invalid_input(), allow_nan=False),
            encoding="utf-8",
        )


if __name__ == "__main__":
    main()
