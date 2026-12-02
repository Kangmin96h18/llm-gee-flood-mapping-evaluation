import json
from pathlib import Path

import numpy as np


def outcome(status, split_index=None, threshold=None, criterion=None):
    return {
        "status": status,
        "split_index": split_index,
        "threshold": threshold,
        "criterion": criterion,
    }


def solve(data):
    try:
        raw_edges = data["bin_edges"]
        raw_counts = data["counts"]
        if not isinstance(raw_edges, list) or not isinstance(raw_counts, list):
            return outcome("INVALID_INPUT")

        edges = np.asarray(raw_edges, dtype=np.longdouble)
        counts = np.asarray(raw_counts, dtype=np.longdouble)

        if (
            edges.ndim != 1
            or counts.ndim != 1
            or counts.size < 1
            or edges.size != counts.size + 1
            or not np.all(np.isfinite(edges))
            or not np.all(np.isfinite(counts))
            or np.any(counts < 0)
            or np.any(edges[1:] <= edges[:-1])
        ):
            return outcome("INVALID_INPUT")
    except (KeyError, TypeError, ValueError, OverflowError):
        return outcome("INVALID_INPUT")

    n = counts.size
    positive = counts > 0
    positive_prefix = np.cumsum(positive, dtype=np.int64)
    number_positive = int(positive_prefix[-1])

    # Both classes must contain at least two positive-count bins.
    if number_positive < 4:
        return outcome("NO_VALID_SPLIT")

    valid = (positive_prefix[:-1] >= 2) & (
        number_positive - positive_prefix[:-1] >= 2
    )
    if not np.any(valid):
        return outcome("NO_VALID_SPLIT")

    # Translate before forming centres to avoid losing small bin spacings
    # when all edges have a large common offset.
    shifted_edges = edges - edges[0]
    centres = shifted_edges[:-1] / 2 + shifted_edges[1:] / 2

    left_weight = np.empty(n, dtype=np.longdouble)
    left_m2 = np.empty(n, dtype=np.longdouble)
    right_weight = np.empty(n, dtype=np.longdouble)
    right_m2 = np.empty(n, dtype=np.longdouble)

    # Weighted online central moments, independently in each direction.
    # The pairwise merging formula avoids subtracting raw second moments.
    zero = np.longdouble(0)
    weight = zero
    mean = zero
    m2 = zero
    for i in range(n):
        w = counts[i]
        if w > 0:
            if weight == 0:
                weight = w
                mean = centres[i]
            else:
                new_weight = weight + w
                delta = centres[i] - mean
                m2 += delta * delta * (weight * (w / new_weight))
                mean += delta * (w / new_weight)
                weight = new_weight
        left_weight[i] = weight
        left_m2[i] = m2

    weight = zero
    mean = zero
    m2 = zero
    for i in range(n - 1, -1, -1):
        w = counts[i]
        if w > 0:
            if weight == 0:
                weight = w
                mean = centres[i]
            else:
                new_weight = weight + w
                delta = centres[i] - mean
                m2 += delta * delta * (weight * (w / new_weight))
                mean += delta * (w / new_weight)
                weight = new_weight
        right_weight[i] = weight
        right_m2[i] = m2

    indices = np.flatnonzero(valid)
    w0 = left_weight[indices]
    w1 = right_weight[indices + 1]
    total = w0 + w1
    p0 = w0 / total
    p1 = w1 / total

    # 2*ln(sigma) = ln(variance). Validity is determined solely
    # by positive-bin support, not by a floating-point variance test.
    log_var0 = np.log(left_m2[indices]) - np.log(w0)
    log_var1 = np.log(right_m2[indices + 1]) - np.log(w1)
    criteria = (
        np.longdouble(1)
        + p0 * log_var0
        + p1 * log_var1
        - 2 * (p0 * np.log(p0) + p1 * np.log(p1))
    )

    minimum = np.min(criteria)
    eligible = np.flatnonzero(
        criteria <= minimum + np.longdouble("1e-12")
    )
    selected_position = int(eligible[0])
    split = int(indices[selected_position])

    return outcome(
        "OK",
        split_index=split,
        threshold=float(edges[split + 1]),
        criterion=float(criteria[selected_position]),
    )


def main():
    data = json.loads(Path("input.json").read_text(encoding="utf-8"))
    result = solve(data)
    Path("result.json").write_text(
        json.dumps(result, allow_nan=False),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
