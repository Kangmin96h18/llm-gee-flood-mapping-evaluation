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
        or counts.size < 1
        or edges.size != counts.size + 1
        or not np.all(np.isfinite(edges))
        or not np.all(np.isfinite(counts))
        or np.any(counts < 0)
        or not np.all(edges[1:] > edges[:-1])
    ):
        return outcome("INVALID_INPUT")

    n = counts.size
    if n < 4 or np.count_nonzero(counts) < 4:
        return outcome("NO_VALID_SPLIT")

    # Extended precision avoids overflow in midpoint and moment calculations.
    half = np.longdouble("0.5")
    centres = edges[:-1] * half + edges[1:] * half
    centres = centres - centres[0]
    total = np.sum(counts, dtype=np.longdouble)

    left_weights = np.zeros(n, dtype=np.longdouble)
    left_log_variances = np.full(n, np.nan, dtype=np.longdouble)

    weight = np.longdouble(0)
    mean = np.longdouble(0)
    moment = np.longdouble(0)
    support = 0

    # Weighted online population moments. The pairwise update for the second
    # moment avoids subtracting two nearly equal raw second moments.
    for i in range(n):
        w = counts[i]
        if w > 0:
            support += 1
            if weight == 0:
                weight = w
                mean = centres[i]
            else:
                new_weight = weight + w
                delta = centres[i] - mean
                moment += delta * delta * (weight * (w / new_weight))
                mean += delta * (w / new_weight)
                weight = new_weight

        left_weights[i] = weight
        if support >= 2:
            left_log_variances[i] = np.log(moment) - np.log(weight)

    criteria = np.full(n - 1, np.inf, dtype=np.longdouble)
    weight = np.longdouble(0)
    mean = np.longdouble(0)
    moment = np.longdouble(0)
    support = 0

    # At iteration i, the right class contains bins i through n-1, so the
    # corresponding split index is i-1.
    for i in range(n - 1, 0, -1):
        w = counts[i]
        if w > 0:
            support += 1
            if weight == 0:
                weight = w
                mean = centres[i]
            else:
                new_weight = weight + w
                delta = centres[i] - mean
                moment += delta * delta * (weight * (w / new_weight))
                mean += delta * (w / new_weight)
                weight = new_weight

        s = i - 1
        if support < 2 or np.isnan(left_log_variances[s]):
            continue

        p0 = left_weights[s] / total
        p1 = weight / total
        log_variance1 = np.log(moment) - np.log(weight)

        # 2 * log(sigma) = log(population variance).
        criteria[s] = (
            1
            + p0 * left_log_variances[s]
            + p1 * log_variance1
            - 2 * (p0 * np.log(p0) + p1 * np.log(p1))
        )

    minimum = np.min(criteria)
    if not np.isfinite(minimum):
        return outcome("NO_VALID_SPLIT")

    eligible = criteria <= minimum + np.longdouble("1e-12")
    split = int(np.argmax(eligible))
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
        json.dumps(result, allow_nan=False),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
