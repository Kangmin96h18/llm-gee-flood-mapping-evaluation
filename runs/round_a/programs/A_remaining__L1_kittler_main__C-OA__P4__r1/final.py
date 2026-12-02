import json
import math
import numpy as np


def empty_result(status):
    return {"status": status, "split_index": None, "threshold": None, "criterion": None}


def cumulative_moments(x, w):
    """Stable weighted population second central moment, for every prefix."""
    n = len(w)
    mass = np.empty(n, dtype=np.longdouble)
    moment = np.empty(n, dtype=np.longdouble)
    total = np.longdouble(0)
    mean = np.longdouble(0)
    m2 = np.longdouble(0)
    origin = x[0]
    for i in range(n):
        z = x[i] - origin
        wi = w[i]
        new_total = total + wi
        delta = z - mean
        # This form avoids subtracting two almost equal raw moments, and
        # also avoids computing z - the newly updated mean.
        m2 += delta * delta * (total / new_total) * wi
        mean += delta * (wi / new_total)
        total = new_total
        mass[i] = total
        moment[i] = m2
    return mass, moment


def solve(data):
    try:
        raw_edges = data["bin_edges"]
        edges = np.asarray(raw_edges, dtype=np.longdouble)
        counts = np.asarray(data["counts"], dtype=np.longdouble)
        if (edges.ndim != 1 or counts.ndim != 1 or len(counts) < 1
                or len(edges) != len(counts) + 1
                or not np.all(np.isfinite(edges))
                or not np.all(np.isfinite(counts))
                or np.any(counts < 0)
                or np.any(edges[1:] <= edges[:-1])):
            return empty_result("INVALID_INPUT")
    except (KeyError, TypeError, ValueError, OverflowError):
        return empty_result("INVALID_INPUT")

    positive = np.flatnonzero(counts > 0)
    # Each class must contain at least two positive-count bins.
    if len(positive) < 4:
        return empty_result("NO_VALID_SPLIT")

    x = edges[positive] / 2 + edges[positive + 1] / 2
    w = counts[positive]
    w = w / np.max(w)
    left_mass, left_m2 = cumulative_moments(x, w)
    reverse_mass, reverse_m2 = cumulative_moments(x[::-1], w[::-1])
    right_mass = reverse_mass[::-1]
    right_m2 = reverse_m2[::-1]

    # k is the number of positive bins in class 0. Splits within a run
    # of zero-count bins have identical statistics, so use its first split.
    k = np.arange(2, len(positive) - 1)
    a = left_mass[k - 1]
    b = right_mass[k]
    total = a + b
    p = a / total
    q = b / total
    log_v0 = np.log(left_m2[k - 1]) - np.log(a)
    log_v1 = np.log(right_m2[k]) - np.log(b)
    criterion = (1 + p * log_v0 + q * log_v1
                 - 2 * (p * np.log(p) + q * np.log(q)))
    minimum = np.min(criterion)
    selected = int(np.flatnonzero(criterion <= minimum + np.longdouble('1e-12'))[0])
    split = int(positive[int(k[selected]) - 1])
    return {"status": "OK", "split_index": split,
            "threshold": raw_edges[split + 1],
            "criterion": float(criterion[selected])}


def main():
    with open("input.json", "r", encoding="utf-8") as stream:
        data = json.load(stream)
    result = solve(data)
    with open("result.json", "w", encoding="utf-8") as stream:
        json.dump(result, stream, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
