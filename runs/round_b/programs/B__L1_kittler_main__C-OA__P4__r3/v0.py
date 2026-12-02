import json
import math
import numpy as np


def empty_result(status):
    return {"status": status, "split_index": None, "threshold": None, "criterion": None}


def calculate(data):
    try:
        edges = np.asarray(data['bin_edges'], dtype=np.longdouble)
        counts = np.asarray(data['counts'], dtype=np.longdouble)
        if (edges.ndim != 1 or counts.ndim != 1 or len(counts) < 1
                or len(edges) != len(counts) + 1
                or not np.all(np.isfinite(edges))
                or not np.all(np.isfinite(counts))
                or np.any(counts < 0) or not np.all(edges[1:] > edges[:-1])):
            return empty_result('INVALID_INPUT')
    except (KeyError, TypeError, ValueError, OverflowError):
        return empty_result('INVALID_INPUT')

    n = len(counts)
    if n < 4 or np.count_nonzero(counts) < 4:
        return empty_result('NO_VALID_SPLIT')
    x = edges[:-1] / np.longdouble(2) + edges[1:] / np.longdouble(2)

    def accumulate(indices):
        weights = np.zeros(n, dtype=np.longdouble)
        log_variances = np.zeros(n, dtype=np.longdouble)
        valid = np.zeros(n, dtype=bool)
        weight = np.longdouble(0)
        mean = np.longdouble(0)
        m2 = np.longdouble(0)
        origin = np.longdouble(0)
        positive = 0
        for i in indices:
            w = counts[i]
            if w > 0:
                if positive == 0:
                    origin = x[i]
                    weight = w
                else:
                    value = x[i] - origin
                    delta = value - mean
                    new_weight = weight + w
                    m2 += delta * delta * (weight / new_weight) * w
                    mean += delta * (w / new_weight)
                    weight = new_weight
                positive += 1
            weights[i] = weight
            if positive >= 2:
                valid[i] = True
                log_variances[i] = np.log(m2) - np.log(weight)
        return weights, log_variances, valid

    left_w, left_logv, left_valid = accumulate(range(n))
    right_w, right_logv, right_valid = accumulate(range(n - 1, -1, -1))
    indices = np.flatnonzero(left_valid[:-1] & right_valid[1:])
    if not len(indices):
        return empty_result('NO_VALID_SPLIT')
    w0 = left_w[indices]
    w1 = right_w[indices + 1]
    total = w0 + w1
    p0 = w0 / total
    p1 = w1 / total
    objective = (np.longdouble(1) + p0 * left_logv[indices]
                 + p1 * right_logv[indices + 1]
                 - np.longdouble(2) * (p0 * np.log(p0) + p1 * np.log(p1)))
    minimum = np.min(objective)
    chosen = int(np.flatnonzero(objective <= minimum + np.longdouble('1e-12'))[0])
    split = int(indices[chosen])
    return {"status": "OK", "split_index": split,
            "threshold": data['bin_edges'][split + 1],
            "criterion": float(objective[chosen])}


def main():
    with open('input.json', 'r', encoding='utf-8') as handle:
        data = json.load(handle)
    result = calculate(data)
    with open('result.json', 'w', encoding='utf-8') as handle:
        json.dump(result, handle, ensure_ascii=False, allow_nan=False)


if __name__ == '__main__':
    main()
