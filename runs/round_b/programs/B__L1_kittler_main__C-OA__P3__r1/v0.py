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


def cumulative_statistics(weights, gaps):
    """
    Weighted online population statistics, anchored at the newest bin centre.
    gaps[j] is the positive distance between consecutive centres in this pass.
    """
    n = len(weights)
    totals = np.empty(n, dtype=np.longdouble)
    log_variances = np.empty(n, dtype=np.longdouble)
    log_variances[0] = -np.inf

    total = weights[0]
    mean_offset = np.longdouble(0)
    m2 = np.longdouble(0)
    totals[0] = total

    for j in range(1, n):
        weight = weights[j]
        new_total = total + weight
        delta = gaps[j - 1] - mean_offset

        # This form avoids subtracting nearly equal second moments.
        m2 += delta * delta * total * (weight / new_total)
        mean_offset = -delta * (total / new_total)
        total = new_total

        totals[j] = total
        log_variances[j] = np.log(m2) - np.log(total)

    return totals, log_variances


def solve(data):
    try:
        raw_edges = data["bin_edges"]
        raw_counts = data["counts"]
        edges = np.asarray(raw_edges, dtype=np.longdouble)
        counts = np.asarray(raw_counts, dtype=np.longdouble)

        if (
            edges.ndim != 1
            or counts.ndim != 1
            or len(counts) < 1
            or len(edges) != len(counts) + 1
            or not np.all(np.isfinite(edges))
            or not np.all(np.isfinite(counts))
            or np.any(counts < 0)
            or not np.all(edges[1:] > edges[:-1])
        ):
            return outcome("INVALID_INPUT")
    except (KeyError, TypeError, ValueError, OverflowError):
        return outcome("INVALID_INPUT")

    positive = np.flatnonzero(counts > 0)

    # Both classes must contain at least two positive-count bins.
    if len(positive) < 4:
        return outcome("NO_VALID_SPLIT")

    weights = counts[positive]

    # Differences of bin centres, computed without forming large absolute
    # centres or adding potentially overflowing ordinary double values.
    previous = positive[:-1]
    following = positive[1:]
    gaps = (
        (edges[following] - edges[previous])
        + (edges[following + 1] - edges[previous + 1])
    ) / np.longdouble(2)

    left_weights, left_logvars = cumulative_statistics(weights, gaps)
    right_weights, right_logvars = cumulative_statistics(
        weights[::-1], gaps[::-1]
    )

    n = len(positive)

    # k is the number of positive-count bins in class 0.
    k = np.arange(2, n - 1)
    w0 = left_weights[k - 1]
    w1 = right_weights[n - k - 1]
    total = w0 + w1
    p0 = w0 / total
    p1 = w1 / total

    # 2 * ln(sigma) equals ln(population variance).
    criteria = (
        np.longdouble(1)
        + p0 * left_logvars[k - 1]
        + p1 * right_logvars[n - k - 1]
        - np.longdouble(2) * (p0 * np.log(p0) + p1 * np.log(p1))
    )

    minimum = np.min(criteria)
    tolerance = np.longdouble("1e-12")
    selected = int(np.flatnonzero(criteria <= minimum + tolerance)[0])

    # Zero-count bins do not alter the objective. The earliest split having
    # this partition is the index of its final positive-count bin.
    split_index = int(positive[int(k[selected]) - 1])
    criterion = float(criteria[selected])

    return outcome(
        "OK",
        split_index=split_index,
        threshold=raw_edges[split_index + 1],
        criterion=criterion,
    )


def main():
    data = json.loads(Path("input.json").read_text(encoding="utf-8"))
    result = solve(data)
    Path("result.json").write_text(
        json.dumps(result, ensure_ascii=False, allow_nan=False),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
