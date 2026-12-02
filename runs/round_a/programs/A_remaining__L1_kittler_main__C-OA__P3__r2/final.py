import json
from pathlib import Path

import numpy as np


def empty_result(status):
    return {
        "status": status,
        "split_index": None,
        "threshold": None,
        "criterion": None,
    }


def cumulative_statistics(values, weights):
    """Stable weighted population moments for every prefix."""
    size = len(weights)
    masses = np.empty(size, dtype=np.longdouble)
    log_variances = np.zeros(size, dtype=np.longdouble)
    positive_bins = np.empty(size, dtype=np.int64)

    mass = np.longdouble(0)
    mean = np.longdouble(0)
    m2 = np.longdouble(0)
    positive = 0

    for i in range(size):
        weight = weights[i]
        if weight > 0:
            positive += 1
            if mass == 0:
                mass = weight
                mean = values[i]
            else:
                new_mass = mass + weight
                delta = values[i] - mean
                # Weighted Welford update, with no variance floor.
                m2 += delta * delta * (weight * (mass / new_mass))
                mean += delta * (weight / new_mass)
                mass = new_mass

        masses[i] = mass
        positive_bins[i] = positive

        # Validity depends on the number of positive-count bins, not on
        # a floating-point comparison of the calculated variance.
        if positive >= 2:
            log_variances[i] = np.log(m2) - np.log(mass)

    return masses, log_variances, positive_bins


def solve(data):
    try:
        raw_edges = data["bin_edges"]
        counts = np.asarray(data["counts"], dtype=np.longdouble)
        edges = np.asarray(raw_edges, dtype=np.longdouble)

        if (
            counts.ndim != 1
            or edges.ndim != 1
            or len(counts) < 1
            or len(edges) != len(counts) + 1
            or not np.all(np.isfinite(counts))
            or not np.all(np.isfinite(edges))
            or np.any(counts < 0)
            or not np.all(edges[1:] > edges[:-1])
        ):
            return empty_result("INVALID_INPUT")
    except (KeyError, TypeError, ValueError, OverflowError):
        return empty_result("INVALID_INPUT")

    if np.count_nonzero(counts > 0) < 4:
        return empty_result("NO_VALID_SPLIT")

    # Extended precision avoids overflow in centres and moment calculations.
    centres = edges[:-1] / np.longdouble(2) + edges[1:] / np.longdouble(2)
    centres = centres - centres[0]

    left_mass, left_logvar, left_positive = cumulative_statistics(
        centres, counts
    )
    right_mass, right_logvar, right_positive = cumulative_statistics(
        centres[::-1], counts[::-1]
    )
    right_mass = right_mass[::-1]
    right_logvar = right_logvar[::-1]
    right_positive = right_positive[::-1]

    valid = (left_positive[:-1] >= 2) & (right_positive[1:] >= 2)
    indices = np.flatnonzero(valid)
    if len(indices) == 0:
        return empty_result("NO_VALID_SPLIT")

    total = np.sum(counts, dtype=np.longdouble)
    p0 = left_mass[indices] / total
    p1 = right_mass[indices + 1] / total

    # 2 * ln(sigma) = ln(population variance).
    criteria = (
        np.longdouble(1)
        + p0 * left_logvar[indices]
        + p1 * right_logvar[indices + 1]
        - np.longdouble(2) * (p0 * np.log(p0) + p1 * np.log(p1))
    )

    minimum = np.min(criteria)
    eligible = np.flatnonzero(
        criteria <= minimum + np.longdouble("1e-12")
    )
    chosen_position = int(eligible[0])
    split = int(indices[chosen_position])

    return {
        "status": "OK",
        "split_index": split,
        "threshold": float(edges[split + 1]),
        "criterion": float(criteria[chosen_position]),
    }


def main():
    data = json.loads(Path("input.json").read_text(encoding="utf-8"))
    result = solve(data)
    Path("result.json").write_text(
        json.dumps(result, allow_nan=False),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
