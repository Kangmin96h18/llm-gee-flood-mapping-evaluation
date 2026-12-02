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
        edges = np.asarray(data["bin_edges"], dtype=np.longdouble)
        counts = np.asarray(data["counts"], dtype=np.longdouble)
    except (KeyError, TypeError, ValueError, OverflowError):
        return outcome("INVALID_INPUT")

    if (
        edges.ndim != 1
        or counts.ndim != 1
        or len(counts) < 1
        or len(edges) != len(counts) + 1
        or not np.all(np.isfinite(edges))
        or not np.all(np.isfinite(counts))
        or np.any(counts < 0)
        or np.any(edges[1:] <= edges[:-1])
    ):
        return outcome("INVALID_INPUT")

    positive = np.flatnonzero(counts > 0)
    if len(positive) < 4:
        return outcome("NO_VALID_SPLIT")

    # Scaling all weights equally leaves shares, means and variances unchanged.
    weights = counts / counts.max()
    size = len(counts)
    ld = np.longdouble

    prefix_weight = np.zeros(size, dtype=ld)
    prefix_log_variance = np.full(size, np.nan, dtype=ld)

    # Anchor coordinates near the first occupied bin. Subtracting the anchor
    # before averaging edges preserves small spacings at large offsets.
    anchor = edges[int(positive[0])]
    weight = ld(0)
    mean = ld(0)
    m2 = ld(0)
    occupied = 0

    for i in range(size):
        w = weights[i]
        if w > 0:
            x = ((edges[i] - anchor) + (edges[i + 1] - anchor)) / 2
            if occupied == 0:
                weight = w
                mean = x
            else:
                new_weight = weight + w
                delta = x - mean
                m2 += delta * delta * (weight / new_weight) * w
                mean += delta * (w / new_weight)
                weight = new_weight
            occupied += 1

        prefix_weight[i] = weight
        if occupied >= 2:
            # Positive support, rather than a rounded variance comparison,
            # determines whether this class is valid.
            prefix_log_variance[i] = np.log(m2) - np.log(weight)

    criteria = np.full(size - 1, np.inf, dtype=ld)
    anchor = edges[int(positive[-1]) + 1]
    weight = ld(0)
    mean = ld(0)
    m2 = ld(0)
    occupied = 0

    for i in range(size - 1, 0, -1):
        w = weights[i]
        if w > 0:
            x = ((edges[i] - anchor) + (edges[i + 1] - anchor)) / 2
            if occupied == 0:
                weight = w
                mean = x
            else:
                new_weight = weight + w
                delta = x - mean
                m2 += delta * delta * (weight / new_weight) * w
                mean += delta * (w / new_weight)
                weight = new_weight
            occupied += 1

        s = i - 1
        if occupied < 2 or np.isnan(prefix_log_variance[s]):
            continue

        w0 = prefix_weight[s]
        total = w0 + weight
        p0 = w0 / total
        p1 = weight / total
        log_var1 = np.log(m2) - np.log(weight)

        # 2 * log(sigma) equals log(population variance).
        criteria[s] = (
            1
            + p0 * prefix_log_variance[s]
            + p1 * log_var1
            - 2 * (p0 * np.log(p0) + p1 * np.log(p1))
        )

    finite = np.isfinite(criteria)
    if not np.any(finite):
        return outcome("NO_VALID_SPLIT")

    minimum = np.min(criteria[finite])
    eligible = np.flatnonzero(finite & (criteria <= minimum + ld("1e-12")))
    split = int(eligible[0])

    return outcome(
        "OK",
        split_index=split,
        threshold=float(edges[split + 1]),
        criterion=float(criteria[split]),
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
