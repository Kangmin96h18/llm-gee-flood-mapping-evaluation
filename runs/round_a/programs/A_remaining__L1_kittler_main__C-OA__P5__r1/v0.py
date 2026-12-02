import json
from pathlib import Path
import numpy as np


def outcome(status):
    return {'status': status, 'split_index': None, 'threshold': None, 'criterion': None}


def solve(data):
    try:
        edges = np.asarray(data['bin_edges'], dtype=np.longdouble)
        counts = np.asarray(data['counts'], dtype=np.longdouble)
    except (KeyError, TypeError, ValueError, OverflowError):
        return outcome('INVALID_INPUT')
    if (edges.ndim != 1 or counts.ndim != 1 or len(counts) < 1
            or len(edges) != len(counts) + 1
            or not np.all(np.isfinite(edges))
            or not np.all(np.isfinite(counts))
            or np.any(counts < 0) or np.any(edges[1:] <= edges[:-1])):
        return outcome('INVALID_INPUT')
    n = len(counts)
    largest = np.max(counts)
    if largest == 0 or np.count_nonzero(counts) < 4:
        return outcome('NO_VALID_SPLIT')

    # Extended precision accommodates the full dynamic range of finite
    # double-precision inputs, including squared coordinate differences.
    weights = counts / largest
    centres = (edges[:-1] + edges[1:]) / np.longdouble(2)
    left_weight = np.zeros(n - 1, dtype=np.longdouble)
    left_logvar = np.full(n - 1, np.nan, dtype=np.longdouble)
    weight = np.longdouble(0)
    mean = np.longdouble(0)
    m2 = np.longdouble(0)
    positive = 0
    origin = np.longdouble(0)
    for i in range(n - 1):
        w = weights[i]
        if w > 0:
            if positive == 0:
                origin = centres[i]
                weight = w
            else:
                value = centres[i] - origin
                delta = value - mean
                new_weight = weight + w
                m2 += delta * delta * (weight / new_weight) * w
                mean += delta * (w / new_weight)
                weight = new_weight
            positive += 1
        left_weight[i] = weight
        if positive >= 2:
            left_logvar[i] = np.log(m2 / weight)

    right_weight = np.zeros(n - 1, dtype=np.longdouble)
    right_logvar = np.full(n - 1, np.nan, dtype=np.longdouble)
    weight = np.longdouble(0)
    mean = np.longdouble(0)
    m2 = np.longdouble(0)
    positive = 0
    for i in range(n - 1, 0, -1):
        w = weights[i]
        if w > 0:
            if positive == 0:
                origin = centres[i]
                weight = w
            else:
                value = centres[i] - origin
                delta = value - mean
                new_weight = weight + w
                m2 += delta * delta * (weight / new_weight) * w
                mean += delta * (w / new_weight)
                weight = new_weight
            positive += 1
        right_weight[i - 1] = weight
        if positive >= 2:
            right_logvar[i - 1] = np.log(m2 / weight)

    valid = np.isfinite(left_logvar) & np.isfinite(right_logvar)
    indices = np.flatnonzero(valid)
    if not len(indices):
        return outcome('NO_VALID_SPLIT')
    w0 = left_weight[indices]
    w1 = right_weight[indices]
    total = w0 + w1
    p0 = w0 / total
    p1 = w1 / total
    criteria = (1 + p0 * left_logvar[indices] + p1 * right_logvar[indices]
                - 2 * (p0 * np.log(p0) + p1 * np.log(p1)))
    minimum = np.min(criteria)
    selected = int(np.flatnonzero(criteria <= minimum + np.longdouble('1e-12'))[0])
    split = int(indices[selected])
    return {'status': 'OK', 'split_index': split,
            'threshold': float(edges[split + 1]),
            'criterion': float(criteria[selected])}


def main():
    data = json.loads(Path('input.json').read_text(encoding='utf-8'))
    result = solve(data)
    Path('result.json').write_text(json.dumps(result, allow_nan=False), encoding='utf-8')


if __name__ == '__main__':
    main()
