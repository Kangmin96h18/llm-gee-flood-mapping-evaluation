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
            or len(counts) < 1
            or len(edges) != len(counts) + 1
            or not np.all(np.isfinite(edges))
            or not np.all(np.isfinite(counts))
            or np.any(counts < 0)
            or np.any(edges[1:] <= edges[:-1])
        ):
            return outcome("INVALID_INPUT")
    except (KeyError, TypeError, ValueError, OverflowError):
        return outcome("INVALID_INPUT")

    size = len(counts)
    if np.count_nonzero(counts > 0) < 4:
        return outcome("NO_VALID_SPLIT")

    # Extended precision also avoids overflow when forming bin centres.
    centres = edges[:-1] / 2 + edges[1:] / 2

    prefix_weight = np.zeros(size, dtype=np.longdouble)
    prefix_log_variance = np.full(size, np.nan, dtype=np.longdouble)

    weight = np.longdouble(0)
    mean = np.longdouble(0)
    moment = np.longdouble(0)
    occupied = 0

    # Weighted online central moments avoid subtracting nearly equal
    # raw second moments.
    for i in range(size):
        w = counts[i]
        if w > 0:
            occupied += 1
            if weight == 0:
                weight = w
                mean = centres[i]
            else:
                new_weight = weight + w
                delta = centres[i] - mean
                moment += delta * delta * (weight / new_weight) * w
                mean += delta * (w / new_weight)
                weight = new_weight

        prefix_weight[i] = weight
        if occupied >= 2:
            prefix_log_variance[i] = np.log(moment) - np.log(weight)

    criteria = np.full(size - 1, np.inf, dtype=np.longdouble)
    weight = np.longdouble(0)
    mean = np.longdouble(0)
    moment = np.longdouble(0)
    occupied = 0

    # At iteration i, the suffix is bins i..B-1, so the split is i-1.
    for i in range(size - 1, 0, -1):
        w = counts[i]
        if w > 0:
            occupied += 1
            if weight == 0:
                weight = w
                mean = centres[i]
            else:
                new_weight = weight + w
                delta = centres[i] - mean
                moment += delta * delta * (weight / new_weight) * w
                mean += delta * (w / new_weight)
                weight = new_weight

        s = i - 1
        # Validity is determined by occupied bins, not rounded variance.
        if occupied < 2 or np.isnan(prefix_log_variance[s]):
            continue

        w0 = prefix_weight[s]
        total = w0 + weight
        p0 = w0 / total
        p1 = weight / total
        log_variance1 = np.log(moment) - np.log(weight)

        criteria[s] = (
            1
            + p0 * prefix_log_variance[s]
            + p1 * log_variance1
            - 2 * (p0 * np.log(p0) + p1 * np.log(p1))
        )

    minimum = np.min(criteria)
    if not np.isfinite(minimum):
        return outcome("NO_VALID_SPLIT")

    tolerance = np.longdouble("1e-12")
    selected = int(np.flatnonzero(criteria <= minimum + tolerance)[0])

    return outcome(
        "OK",
        selected,
        float(edges[selected + 1]),
        float(criteria[selected]),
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
