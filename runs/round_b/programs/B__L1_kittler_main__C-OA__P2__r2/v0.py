import json
import math
from pathlib import Path

import numpy as np


def outcome(status, split_index=None, threshold=None, criterion=None):
    return {
        "status": status,
        "split_index": split_index,
        "threshold": threshold,
        "criterion": criterion,
    }


def cumulative_statistics(centres, counts, reverse=False):
    """Return class weights and log population variances for each endpoint."""
    size = len(counts)
    weights = np.zeros(size, dtype=np.longdouble)
    log_variances = np.full(size, np.nan, dtype=np.longdouble)

    weight = np.longdouble(0)
    mean = np.longdouble(0)
    m2 = np.longdouble(0)
    origin = None
    positive_bins = 0

    indices = range(size - 1, -1, -1) if reverse else range(size)
    for i in indices:
        count = counts[i]
        if count > 0:
            positive_bins += 1
            if origin is None:
                origin = centres[i]
                weight = count
            else:
                value = centres[i] - origin
                new_weight = weight + count
                delta = value - mean

                # Weighted Welford update; no subtraction of raw moments.
                m2 += delta * delta * (weight * (count / new_weight))
                mean += delta * (count / new_weight)
                weight = new_weight

        weights[i] = weight

        # Validity is determined by positive-count bin support, not by
        # comparing a numerically computed variance with zero.
        if positive_bins >= 2:
            log_variances[i] = np.log(m2) - np.log(weight)

    return weights, log_variances


def solve(data):
    if not isinstance(data, dict):
        return outcome("INVALID_INPUT")

    try:
        raw_edges = data["bin_edges"]
        raw_counts = data["counts"]
        if not isinstance(raw_edges, list) or not isinstance(raw_counts, list):
            return outcome("INVALID_INPUT")
        if len(raw_counts) < 1 or len(raw_edges) != len(raw_counts) + 1:
            return outcome("INVALID_INPUT")

        edges_float = [float(value) for value in raw_edges]
        counts_float = [float(value) for value in raw_counts]

        if any(not math.isfinite(value) for value in edges_float):
            return outcome("INVALID_INPUT")
        if any(not math.isfinite(value) or value < 0 for value in counts_float):
            return outcome("INVALID_INPUT")
        if any(a >= b for a, b in zip(edges_float, edges_float[1:])):
            return outcome("INVALID_INPUT")
    except (KeyError, TypeError, ValueError, OverflowError):
        return outcome("INVALID_INPUT")

    if sum(value > 0 for value in counts_float) < 4:
        return outcome("NO_VALID_SPLIT")

    # Extended precision avoids overflow in centres, weights, and squared
    # deviations for finite double-precision input values.
    edges = np.asarray(edges_float, dtype=np.longdouble)
    counts = np.asarray(counts_float, dtype=np.longdouble)
    centres = (edges[:-1] + edges[1:]) / np.longdouble(2)

    left_weights, left_logvars = cumulative_statistics(centres, counts)
    right_weights, right_logvars = cumulative_statistics(
        centres, counts, reverse=True
    )

    valid = ~np.isnan(left_logvars[:-1]) & ~np.isnan(right_logvars[1:])
    candidates = np.flatnonzero(valid)
    if candidates.size == 0:
        return outcome("NO_VALID_SPLIT")

    w0 = left_weights[candidates]
    w1 = right_weights[candidates + 1]
    total = w0 + w1
    p0 = w0 / total
    p1 = w1 / total

    # 2 * ln(sigma) = ln(variance).
    criteria = (
        np.longdouble(1)
        + p0 * left_logvars[candidates]
        + p1 * right_logvars[candidates + 1]
        - np.longdouble(2) * (p0 * np.log(p0) + p1 * np.log(p1))
    )

    minimum = np.min(criteria)
    selected_position = int(
        np.flatnonzero(criteria <= minimum + np.longdouble("1e-12"))[0]
    )
    split = int(candidates[selected_position])

    return outcome(
        "OK",
        split_index=split,
        threshold=edges_float[split + 1],
        criterion=float(criteria[selected_position]),
    )


def main():
    try:
        data = json.loads(Path("input.json").read_text(encoding="utf-8"))
    except (json.JSONDecodeError, UnicodeError):
        result = outcome("INVALID_INPUT")
    else:
        result = solve(data)

    Path("result.json").write_text(
        json.dumps(result, allow_nan=False),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
