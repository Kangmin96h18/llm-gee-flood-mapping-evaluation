import json
import math
from pathlib import Path
import numpy as np


def outcome(status):
    return {'status': status, 'split_index': None, 'threshold': None, 'criterion': None}


def running_moments(x, w):
    n = len(w)
    masses = np.empty(n, dtype=np.longdouble)
    moments = np.empty(n, dtype=np.longdouble)
    supports = np.empty(n, dtype=np.int64)
    mass = np.longdouble(0)
    mean = np.longdouble(0)
    moment = np.longdouble(0)
    origin = np.longdouble(0)
    support = 0
    for i in range(n):
        weight = w[i]
        if weight > 0:
            if support == 0:
                origin = x[i]
                mass = weight
                mean = np.longdouble(0)
            else:
                value = x[i] - origin
                delta = value - mean
                new_mass = mass + weight
                moment += delta * delta * (mass / new_mass) * weight
                if weight > mass:
                    mean = value - delta * (mass / new_mass)
                else:
                    mean += delta * (weight / new_mass)
                mass = new_mass
            support += 1
        masses[i] = mass
        moments[i] = moment
        supports[i] = support
    return masses, moments, supports


def solve(data):
    try:
        edges = np.asarray(data['bin_edges'], dtype=np.longdouble)
        weights = np.asarray(data['counts'], dtype=np.longdouble)
        if (edges.ndim != 1 or weights.ndim != 1 or len(weights) < 1
                or len(edges) != len(weights) + 1
                or not np.all(np.isfinite(edges))
                or not np.all(np.isfinite(weights))
                or np.any(weights < 0) or np.any(edges[1:] <= edges[:-1])):
            return outcome('INVALID_INPUT')
    except (KeyError, TypeError, ValueError, OverflowError):
        return outcome('INVALID_INPUT')

    if np.count_nonzero(weights > 0) < 4:
        return outcome('NO_VALID_SPLIT')

    centers = (edges[:-1] + edges[1:]) / np.longdouble(2)
    left_w, left_m, left_n = running_moments(centers, weights)
    right_w, right_m, right_n = running_moments(centers[::-1], weights[::-1])
    w0 = left_w[:-1]
    m0 = left_m[:-1]
    n0 = left_n[:-1]
    w1 = right_w[::-1][1:]
    m1 = right_m[::-1][1:]
    n1 = right_n[::-1][1:]
    valid = (n0 >= 2) & (n1 >= 2)
    indices = np.flatnonzero(valid)
    if len(indices) == 0:
        return outcome('NO_VALID_SPLIT')
    a = w0[indices]
    b = w1[indices]
    p0 = a / (a + b)
    p1 = b / (a + b)
    # 2 ln(sigma) = ln(variance).  Taking logs before dividing
    # also avoids unnecessary overflow/underflow of variances.
    log_v0 = np.log(m0[indices]) - np.log(a)
    log_v1 = np.log(m1[indices]) - np.log(b)
    criteria = (1 + p0 * log_v0 + p1 * log_v1
                - 2 * (p0 * np.log(p0) + p1 * np.log(p1)))
    minimum = np.min(criteria)
    selected = int(np.flatnonzero(criteria <= minimum + np.longdouble('1e-12'))[0])
    split = int(indices[selected])
    return {'status': 'OK', 'split_index': split,
            'threshold': data['bin_edges'][split + 1],
            'criterion': float(criteria[selected])}


def main():
    data = json.loads(Path('input.json').read_text(encoding='utf-8'))
    result = solve(data)
    Path('result.json').write_text(json.dumps(result, allow_nan=False), encoding='utf-8')


if __name__ == '__main__':
    main()
