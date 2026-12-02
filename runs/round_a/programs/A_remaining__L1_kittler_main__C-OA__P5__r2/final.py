import json
from pathlib import Path
import numpy as np


def outcome(status):
    return {'status': status, 'split_index': None, 'threshold': None, 'criterion': None}


def solve(data):
    try:
        edges = np.asarray(data['bin_edges'], dtype=np.longdouble)
        counts = np.asarray(data['counts'], dtype=np.longdouble)
        if (edges.ndim != 1 or counts.ndim != 1 or len(counts) < 1
                or len(edges) != len(counts) + 1
                or not np.all(np.isfinite(edges))
                or not np.all(np.isfinite(counts))
                or np.any(counts < 0) or np.any(edges[1:] <= edges[:-1])):
            return outcome('INVALID_INPUT')
    except (KeyError, ValueError, TypeError, OverflowError):
        return outcome('INVALID_INPUT')

    n = len(counts)
    if np.count_nonzero(counts) < 4:
        return outcome('NO_VALID_SPLIT')

    # Extended precision also prevents overflow when forming centres or moments.
    x = edges[:-1] / np.longdouble(2) + edges[1:] / np.longdouble(2)
    weights = np.zeros(n, dtype=np.longdouble)
    logvars = np.full(n, np.longdouble('nan'), dtype=np.longdouble)
    weight = np.longdouble(0)
    mean = np.longdouble(0)
    moment = np.longdouble(0)
    origin = np.longdouble(0)
    positive = 0
    for i in range(n):
        w = counts[i]
        if w > 0:
            positive += 1
            if positive == 1:
                origin = x[i]
                weight = w
            else:
                y = x[i] - origin
                new_weight = weight + w
                delta = y - mean
                fraction = w / new_weight
                moment += delta * delta * weight * fraction
                mean += delta * fraction
                weight = new_weight
        weights[i] = weight
        if positive >= 2:
            logvars[i] = np.log(moment) - np.log(weight)

    total = weight
    criteria = np.full(n - 1, np.longdouble('inf'), dtype=np.longdouble)
    weight = np.longdouble(0)
    mean = np.longdouble(0)
    moment = np.longdouble(0)
    positive = 0
    for i in range(n - 1, 0, -1):
        w = counts[i]
        if w > 0:
            positive += 1
            if positive == 1:
                origin = x[i]
                weight = w
            else:
                y = x[i] - origin
                new_weight = weight + w
                delta = y - mean
                fraction = w / new_weight
                moment += delta * delta * weight * fraction
                mean += delta * fraction
                weight = new_weight
        s = i - 1
        if positive >= 2 and np.isfinite(logvars[s]):
            p0 = weights[s] / total
            p1 = weight / total
            lv1 = np.log(moment) - np.log(weight)
            criteria[s] = (1 + p0 * logvars[s] + p1 * lv1
                           - 2 * (p0 * np.log(p0) + p1 * np.log(p1)))

    minimum = np.min(criteria)
    if not np.isfinite(minimum):
        return outcome('NO_VALID_SPLIT')
    s = int(np.flatnonzero(criteria <= minimum + np.longdouble('1e-12'))[0])
    return {'status': 'OK', 'split_index': s,
            'threshold': data['bin_edges'][s + 1], 'criterion': float(criteria[s])}


def main():
    data = json.loads(Path('input.json').read_text(encoding='utf-8'))
    result = solve(data)
    Path('result.json').write_text(json.dumps(result, allow_nan=False), encoding='utf-8')


if __name__ == '__main__':
    main()
