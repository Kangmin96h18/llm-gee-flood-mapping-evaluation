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
        edges = np.asarray(raw_edges, dtype=np.longdouble)
        counts = np.asarray(raw_counts, dtype=np.longdouble)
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
        or np.any(edges[1:] <= edges[:-1])
    ):
        return outcome("INVALID_INPUT")

    positive = counts > 0
    if np.count_nonzero(positive) < 4:
        return outcome("NO_VALID_SPLIT")

    # Scaling all counts equally preserves both shares and variances.
    weights = counts / np.max(counts)
    centers = edges[:-1] / 2 + edges[1:] / 2
    n = counts.size

    def summaries(indices):
        """Stable weighted moments for each prefix in the given direction."""
        masses = np.empty(n, dtype=np.longdouble)
        log_variances = np.full(n, np.nan, dtype=np.longdouble)

        mass = np.longdouble(0)
        mean = np.longdouble(0)
        m2 = np.longdouble(0)
        support = 0

        for i in indices:
            weight = weights[i]
            if positive[i]:
                if support == 0:
                    mass = weight
                    mean = centers[i]
                else:
                    new_mass = mass + weight
                    delta = centers[i] - mean
                    # Parallel-moment update against a single weighted point.
                    # Unlike E[x^2] - E[x]^2, this avoids cancellation.
                    m2 += delta * delta * (mass / new_mass) * weight
                    mean += delta * (weight / new_mass)
                    mass = new_mass
                support += 1

            masses[i] = mass
            # Validity depends on positive-bin support, not a rounded variance.
            if support >= 2:
                log_variances[i] = np.log(m2) - np.log(mass)

        return masses, log_variances

    left_mass, left_logvar = summaries(range(n))
    right_mass, right_logvar = summaries(range(n - 1, -1, -1))

    valid = np.isfinite(left_logvar[:-1]) & np.isfinite(right_logvar[1:])
    splits = np.flatnonzero(valid)
    if splits.size == 0:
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
    position = int(eligible[0])
    split = int(splits[position])

    return outcome(
        "OK",
        split_index=split,
        threshold=float(edges[split + 1]),
        criterion=float(criteria[position]),
    )


def main():
    try:
        data = json.loads(Path("input.json").read_text(encoding="utf-8"))
    except (ValueError, UnicodeError):
        result = outcome("INVALID_INPUT")
    else:
        result = solve(data)

    Path("result.json").write_text(
        json.dumps(result, ensure_ascii=False, allow_nan=False),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
