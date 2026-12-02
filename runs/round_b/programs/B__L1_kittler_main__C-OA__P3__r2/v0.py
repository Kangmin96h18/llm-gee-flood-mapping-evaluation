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


def cumulative_statistics(centres, counts):
    """Weighted population statistics for every prefix, without subtraction."""
    size = len(counts)
    masses = np.zeros(size, dtype=np.longdouble)
    log_variances = np.zeros(size, dtype=np.longdouble)
    positive_bins = np.zeros(size, dtype=np.int64)

    mass = np.longdouble(0)
    mean = np.longdouble(0)
    moment = np.longdouble(0)
    anchor = None
    number_positive = 0

    for i in range(size):
        weight = counts[i]
        if weight > 0:
            number_positive += 1
            if anchor is None:
                anchor = centres[i]
                mass = weight
            else:
                value = centres[i] - anchor
                new_mass = mass + weight
                delta = value - mean

                # The weighted online second-moment formula uses only
                # nonnegative contributions, avoiding cancellation.
                moment += delta * delta * (mass / new_mass) * weight
                mean += delta * (weight / new_mass)
                mass = new_mass

        masses[i] = mass
        positive_bins[i] = number_positive
        if number_positive >= 2:
            log_variances[i] = np.log(moment) - np.log(mass)

    return masses, log_variances, positive_bins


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
        or not np.all(edges[1:] > edges[:-1])
    ):
        return outcome("INVALID_INPUT")

    size = len(counts)
    if size < 4 or np.count_nonzero(counts > 0) < 4:
        return outcome("NO_VALID_SPLIT")

    # Extended precision also avoids overflow when forming bin centres.
    centres = edges[:-1] / 2 + edges[1:] / 2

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
    splits = np.flatnonzero(valid)
    if len(splits) == 0:
        return outcome("NO_VALID_SPLIT")

    mass0 = left_mass[splits]
    mass1 = right_mass[splits + 1]
    total = mass0 + mass1
    p0 = mass0 / total
    p1 = mass1 / total

    # 2*ln(sigma) = ln(population variance).
    criteria = (
        np.longdouble(1)
        + p0 * left_logvar[splits]
        + p1 * right_logvar[splits + 1]
        - 2 * (p0 * np.log(p0) + p1 * np.log(p1))
    )

    minimum = np.min(criteria)
    eligible = np.flatnonzero(
        criteria <= minimum + np.longdouble("1e-12")
    )
    selected_position = int(eligible[0])
    split = int(splits[selected_position])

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
        json.dumps(result, ensure_ascii=False, allow_nan=False),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
