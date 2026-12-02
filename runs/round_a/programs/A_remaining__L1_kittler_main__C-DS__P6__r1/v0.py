import json
import math
from pathlib import Path


def _invalid_result():
    return {
        "status": "INVALID_INPUT",
        "split_index": None,
        "threshold": None,
        "criterion": None,
    }


def _no_valid_result():
    return {
        "status": "NO_VALID_SPLIT",
        "split_index": None,
        "threshold": None,
        "criterion": None,
    }


def _welford_update(n, mean, m2, weight, value):
    if weight <= 0.0:
        return n, mean, m2
    new_n = n + weight
    delta = value - mean
    new_mean = mean + delta * weight / new_n
    m2 = m2 + weight * delta * (value - new_mean)
    return new_n, new_mean, m2


def solve(data):
    if not isinstance(data, dict):
        return _invalid_result()

    try:
        raw_edges = data["bin_edges"]
        raw_counts = data["counts"]
    except (KeyError, TypeError):
        return _invalid_result()

    if not isinstance(raw_edges, list) or not isinstance(raw_counts, list):
        return _invalid_result()

    b = len(raw_counts)
    if b < 1 or len(raw_edges) != b + 1:
        return _invalid_result()

    edges = []
    for value in raw_edges:
        if isinstance(value, bool):
            return _invalid_result()
        try:
            number = float(value)
        except (TypeError, ValueError, OverflowError):
            return _invalid_result()
        if not math.isfinite(number):
            return _invalid_result()
        edges.append(number)

    counts = []
    for value in raw_counts:
        if isinstance(value, bool):
            return _invalid_result()
        try:
            number = float(value)
        except (TypeError, ValueError, OverflowError):
            return _invalid_result()
        if not math.isfinite(number) or number < 0.0:
            return _invalid_result()
        counts.append(number)

    for i in range(b):
        if not edges[i] < edges[i + 1]:
            return _invalid_result()

    max_count = max(counts)
    if max_count == 0.0:
        return _no_valid_result()

    # Scaling by the largest count keeps the running weights bounded while
    # leaving class probabilities, means and variances unchanged.
    weights = [count / max_count for count in counts]
    positive = [count > 0.0 for count in counts]

    centers = [0.5 * edges[i] + 0.5 * edges[i + 1] for i in range(b)]

    # Suffix statistics for class 1, for every possible first bin s + 1.
    suffix_n = [0.0] * (b + 1)
    suffix_mean = [0.0] * (b + 1)
    suffix_m2 = [0.0] * (b + 1)
    suffix_positive = [0] * (b + 1)

    for i in range(b - 1, -1, -1):
        n = suffix_n[i + 1]
        mean = suffix_mean[i + 1]
        m2 = suffix_m2[i + 1]
        pos = suffix_positive[i + 1]

        if positive[i]:
            pos += 1
            n, mean, m2 = _welford_update(n, mean, m2, weights[i], centers[i])

        suffix_n[i] = n
        suffix_mean[i] = mean
        suffix_m2[i] = m2
        suffix_positive[i] = pos

    candidates = []
    n0 = 0.0
    mean0 = 0.0
    m20 = 0.0
    pos0 = 0

    for s in range(b - 1):
        if positive[s]:
            pos0 += 1
            n0, mean0, m20 = _welford_update(n0, mean0, m20, weights[s], centers[s])

        n1 = suffix_n[s + 1]
        m21 = suffix_m2[s + 1]
        pos1 = suffix_positive[s + 1]

        if pos0 < 2 or pos1 < 2:
            continue

        denom = n0 + n1
        if denom <= 0.0:
            continue

        p0 = n0 / denom
        p1 = n1 / denom
        var0 = m20 / n0
        var1 = m21 / n1

        # Validity is determined by positive-bin counts above.  Under normal
        # finite input these variances are positive.
        sigma0 = math.sqrt(var0)
        sigma1 = math.sqrt(var1)

        criterion = (
            1.0
            + 2.0 * (p0 * math.log(sigma0) + p1 * math.log(sigma1))
            - 2.0 * (p0 * math.log(p0) + p1 * math.log(p1))
        )

        if math.isfinite(criterion):
            candidates.append((s, criterion))

    if not candidates:
        return _no_valid_result()

    best = min(value for _, value in candidates)
    selected_s, selected_j = next(
        (s, value) for s, value in candidates if value <= best + 1e-12
    )

    return {
        "status": "OK",
        "split_index": selected_s,
        "threshold": float(edges[selected_s + 1]),
        "criterion": float(selected_j),
    }


def main():
    try:
        data = json.loads(Path("input.json").read_text(encoding="utf-8"))
        result = solve(data)
    except Exception:
        result = _invalid_result()

    try:
        text = json.dumps(result, allow_nan=False)
    except (TypeError, ValueError):
        text = json.dumps(_invalid_result(), allow_nan=False)

    Path("result.json").write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
