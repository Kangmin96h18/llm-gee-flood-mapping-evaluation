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


def running_statistics(centres, counts):
    """Return cumulative masses, log population variances, and validity."""
    size = len(counts)
    masses = np.zeros(size, dtype=np.longdouble)
    log_variances = np.zeros(size, dtype=np.longdouble)
    valid = np.zeros(size, dtype=bool)

    mass = np.longdouble(0)
    moment = np.longdouble(0)
    previous_centre = np.longdouble(0)
    mean_offset = np.longdouble(0)
    log_variance = np.longdouble(0)
    positive_bins = 0

    for i in range(size):
        weight = counts[i]
        if weight > 0:
            centre = centres[i]
            positive_bins += 1

            if positive_bins == 1:
                mass = weight
                previous_centre = centre
                mean_offset = np.longdouble(0)
            else:
                new_mass = mass + weight

                # Represent the mean relative to the most recently added
                # centre, avoiding subtraction of large absolute means.
                delta = (centre - previous_centre) - mean_offset
                old_share = mass / new_mass
                moment += delta * delta * old_share * weight
                mean_offset = -delta * old_share
                previous_centre = centre
                mass = new_mass

                log_variance = np.log(moment) - np.log(mass)

        masses[i] = mass
        if positive_bins >= 2:
            valid[i] = True
            log_variances[i] = log_variance

    return masses, log_variances, valid


def solve(data):
    try:
        raw_edges = data["bin_edges"]
        raw_counts = data["counts"]
        if not isinstance(raw_edges, list) or not isinstance(raw_counts, list):
            return empty_result("INVALID_INPUT")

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
            return empty_result("INVALID_INPUT")
    except (KeyError, TypeError, ValueError, OverflowError):
        return empty_result("INVALID_INPUT")

    if np.count_nonzero(counts > 0) < 4:
        return empty_result("NO_VALID_SPLIT")

    half = np.longdouble("0.5")
    centres = edges[:-1] * half + edges[1:] * half

    left_mass, left_logvar, left_valid = running_statistics(centres, counts)
    right_mass, right_logvar, right_valid = running_statistics(
        centres[::-1], counts[::-1]
    )
    right_mass = right_mass[::-1]
    right_logvar = right_logvar[::-1]
    right_valid = right_valid[::-1]

    valid = left_valid[:-1] & right_valid[1:]
    candidates = np.flatnonzero(valid)
    if candidates.size == 0:
        return empty_result("NO_VALID_SPLIT")

    total = left_mass[-1]
    p0 = left_mass[candidates] / total
    p1 = right_mass[candidates + 1] / total

    # 2 * ln(sigma) = ln(population variance).
    criteria = (
        np.longdouble(1)
        + p0 * left_logvar[candidates]
        + p1 * right_logvar[candidates + 1]
        - np.longdouble(2) * (p0 * np.log(p0) + p1 * np.log(p1))
    )

    minimum = np.min(criteria)
    eligible = np.flatnonzero(
        criteria <= minimum + np.longdouble("1e-12")
    )
    selected_position = int(eligible[0])
    split = int(candidates[selected_position])

    return {
        "status": "OK",
        "split_index": split,
        "threshold": raw_edges[split + 1],
        "criterion": float(criteria[selected_position]),
    }


def main():
    try:
        data = json.loads(Path("input.json").read_text(encoding="utf-8"))
        result = solve(data)
    except (json.JSONDecodeError, TypeError):
        result = empty_result("INVALID_INPUT")

    Path("result.json").write_text(
        json.dumps(result, ensure_ascii=False, allow_nan=False),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
