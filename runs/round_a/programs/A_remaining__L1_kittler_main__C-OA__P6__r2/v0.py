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
            or not np.all(np.isfinite(edges)) or not np.all(np.isfinite(counts))
            or np.any(counts < 0) or np.any(edges[1:] <= edges[:-1])):
        return outcome('INVALID_INPUT')
    n = len(counts)
    positive = np.cumsum(counts > 0)
    if positive[-1] < 4:
        return outcome('NO_VALID_SPLIT')
    # Extended precision also protects the centre calculation from overflow.
    x = edges[:-1] / 2 + edges[1:] / 2
    left_w = np.zeros(n, dtype=np.longdouble)
    left_m2 = np.zeros(n, dtype=np.longdouble)
    right_w = np.zeros(n, dtype=np.longdouble)
    right_m2 = np.zeros(n, dtype=np.longdouble)

    def accumulate(indices, weights, moments):
        w = np.longdouble(0)
        mean = np.longdouble(0)
        m2 = np.longdouble(0)
        anchor = None
        for i in indices:
            c = counts[i]
            if c > 0:
                if anchor is None:
                    anchor = x[i]
                value = x[i] - anchor
                new_w = w + c
                delta = value - mean
                # Algebraic weighted Welford update, without subtracting
                # the newly rounded mean from the incoming observation.
                m2 += delta * delta * (w / new_w) * c
                mean += delta * (c / new_w)
                w = new_w
            weights[i] = w
            moments[i] = m2

    accumulate(range(n), left_w, left_m2)
    accumulate(range(n - 1, -1, -1), right_w, right_m2)
    candidates = np.flatnonzero((positive[:-1] >= 2)
                               & (positive[-1] - positive[:-1] >= 2))
    if not len(candidates):
        return outcome('NO_VALID_SPLIT')
    w0 = left_w[candidates]
    w1 = right_w[candidates + 1]
    total = w0 + w1
    p0 = w0 / total
    p1 = w1 / total
    logv0 = np.log(left_m2[candidates]) - np.log(w0)
    logv1 = np.log(right_m2[candidates + 1]) - np.log(w1)
    criteria = (1 + p0 * logv0 + p1 * logv1
                - 2 * (p0 * np.log(p0) + p1 * np.log(p1)))
    minimum = np.min(criteria)
    chosen = int(np.flatnonzero(criteria <= minimum + np.longdouble('1e-12'))[0])
    split = int(candidates[chosen])
    return {'status': 'OK', 'split_index': split,
            'threshold': data['bin_edges'][split + 1],
            'criterion': float(criteria[chosen])}


def main():
    data = json.loads(Path('input.json').read_text(encoding='utf-8'))
    result = solve(data)
    Path('result.json').write_text(json.dumps(result, allow_nan=False), encoding='utf-8')


if __name__ == '__main__':
    main()
