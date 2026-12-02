import json
import math
import numpy as np


def write_result(status, split_index=None, threshold=None, criterion=None):
    result = {
        "status": status,
        "split_index": split_index,
        "threshold": threshold,
        "criterion": criterion,
    }
    with open("result.json", "w", encoding="utf-8") as f:
        json.dump(result, f, allow_nan=False)


def main():
    with open("input.json", "r", encoding="utf-8") as f:
        data = json.load(f)

    try:
        raw_edges = data["bin_edges"]
        edges = np.asarray(raw_edges, dtype=np.longdouble)
        counts = np.asarray(data["counts"], dtype=np.longdouble)

        valid = (
            edges.ndim == 1
            and counts.ndim == 1
            and counts.size >= 1
            and edges.size == counts.size + 1
            and np.all(np.isfinite(edges))
            and np.all(np.isfinite(counts))
            and np.all(counts >= 0)
            and np.all(edges[1:] > edges[:-1])
        )
    except (KeyError, TypeError, ValueError, OverflowError):
        valid = False

    if not valid:
        write_result("INVALID_INPUT")
        return

    size = counts.size
    positive_indices = np.flatnonzero(counts > 0)

    # Both classes must contain at least two positive-count bins.
    if positive_indices.size < 4:
        write_result("NO_VALID_SPLIT")
        return

    centers = edges[:-1] / 2 + edges[1:] / 2

    # Weighted online central moments avoid subtracting nearly equal
    # raw second moments. Extended precision also protects dynamic range.
    suffix_weight = np.zeros(size + 1, dtype=np.longdouble)
    suffix_m2 = np.zeros(size + 1, dtype=np.longdouble)
    suffix_positive = np.zeros(size + 1, dtype=np.int64)

    weight = np.longdouble(0)
    mean = np.longdouble(0)
    m2 = np.longdouble(0)
    positive = 0

    for i in range(size - 1, -1, -1):
        w = counts[i]
        if w > 0:
            if positive == 0:
                weight = w
                mean = centers[i]
            else:
                new_weight = weight + w
                delta = centers[i] - mean
                m2 += delta * delta * (w * (weight / new_weight))
                mean += delta * (w / new_weight)
                weight = new_weight
            positive += 1

        suffix_weight[i] = weight
        suffix_m2[i] = m2
        suffix_positive[i] = positive

    objectives = np.full(size - 1, np.longdouble(np.inf),
                         dtype=np.longdouble)

    weight = np.longdouble(0)
    mean = np.longdouble(0)
    m2 = np.longdouble(0)
    positive = 0

    for s in range(size - 1):
        w = counts[s]
        if w > 0:
            if positive == 0:
                weight = w
                mean = centers[s]
            else:
                new_weight = weight + w
                delta = centers[s] - mean
                m2 += delta * delta * (w * (weight / new_weight))
                mean += delta * (w / new_weight)
                weight = new_weight
            positive += 1

        # Validity is determined by positive-bin counts, not rounded variance.
        if positive < 2 or suffix_positive[s + 1] < 2:
            continue

        other_weight = suffix_weight[s + 1]
        total_weight = weight + other_weight
        p0 = weight / total_weight
        p1 = other_weight / total_weight

        log_var0 = np.log(m2) - np.log(weight)
        log_var1 = (
            np.log(suffix_m2[s + 1]) - np.log(other_weight)
        )

        objectives[s] = (
            1
            + p0 * log_var0
            + p1 * log_var1
            - 2 * (p0 * np.log(p0) + p1 * np.log(p1))
        )

    minimum = np.min(objectives)
    if not np.isfinite(minimum):
        write_result("NO_VALID_SPLIT")
        return

    eligible = np.flatnonzero(
        objectives <= minimum + np.longdouble("1e-12")
    )
    split = int(eligible[0])
    criterion = float(objectives[split])
    threshold = float(edges[split + 1])

    if not (math.isfinite(criterion) and math.isfinite(threshold)):
        raise ArithmeticError("Non-finite output")

    write_result("OK", split, threshold, criterion)


if __name__ == "__main__":
    main()
