import json
import math
import numpy as np


def solve(data):
    invalid = {"status": "INVALID_INPUT", "split_index": None, "threshold": None, "criterion": None}
    no_split = {"status": "NO_VALID_SPLIT", "split_index": None, "threshold": None, "criterion": None}
    try:
        raw_edges = data["bin_edges"]
        edges = np.asarray(raw_edges, dtype=np.longdouble)
        counts = np.asarray(data["counts"], dtype=np.longdouble)
        if (edges.ndim != 1 or counts.ndim != 1 or len(counts) < 1
                or len(edges) != len(counts) + 1
                or not np.all(np.isfinite(edges))
                or not np.all(np.isfinite(counts))
                or np.any(counts < 0) or np.any(edges[1:] <= edges[:-1])):
            return invalid
    except (KeyError, TypeError, ValueError, OverflowError):
        return invalid

    n = len(counts)
    if n < 4 or np.count_nonzero(counts) < 4:
        return no_split
    # Extended precision also prevents overflow in sums, squared distances,
    # and weight products for finite double-precision input data.
    x = edges[:-1] / 2 + edges[1:] / 2

    def accumulate(indices):
        weights = np.zeros(n, dtype=np.longdouble)
        moments = np.zeros(n, dtype=np.longdouble)
        support = np.zeros(n, dtype=np.int64)
        weight = np.longdouble(0)
        moment = np.longdouble(0)
        mean = np.longdouble(0)
        origin = np.longdouble(0)
        positives = 0
        for i in indices:
            w = counts[i]
            if w > 0:
                if positives == 0:
                    origin = x[i]
                    weight = w
                else:
                    z = x[i] - origin
                    delta = z - mean
                    new_weight = weight + w
                    moment += delta * delta * (weight * w / new_weight)
                    mean += delta * (w / new_weight)
                    weight = new_weight
                positives += 1
            weights[i] = weight
            moments[i] = moment
            support[i] = positives
        return weights, moments, support

    left_w, left_m, left_k = accumulate(range(n))
    right_w, right_m, right_k = accumulate(range(n - 1, -1, -1))
    valid = (left_k[:-1] >= 2) & (right_k[1:] >= 2)
    indices = np.flatnonzero(valid)
    if len(indices) == 0:
        return no_split
    w0 = left_w[indices]
    w1 = right_w[indices + 1]
    total = w0 + w1
    p0 = w0 / total
    p1 = w1 / total
    # 2*log(sigma) = log(population variance).
    log_v0 = np.log(left_m[indices]) - np.log(w0)
    log_v1 = np.log(right_m[indices + 1]) - np.log(w1)
    values = (1 + p0 * log_v0 + p1 * log_v1
              - 2 * (p0 * np.log(p0) + p1 * np.log(p1)))
    minimum = np.min(values)
    chosen = int(np.flatnonzero(values <= minimum + np.longdouble('1e-12'))[0])
    split = int(indices[chosen])
    criterion = float(values[chosen])
    if not math.isfinite(criterion):
        raise ArithmeticError('Non-finite criterion')
    return {"status": "OK", "split_index": split,
            "threshold": raw_edges[split + 1], "criterion": criterion}


def main():
    with open('input.json', 'r', encoding='utf-8') as f:
        data = json.load(f)
    result = solve(data)
    with open('result.json', 'w', encoding='utf-8') as f:
        json.dump(result, f, ensure_ascii=False, allow_nan=False)


if __name__ == '__main__':
    main()
