import json
import math
import numpy as np


def outcome(status):
    return {'status': status, 'split_index': None, 'threshold': None, 'criterion': None}


def solve(data):
    try:
        edges_original = data['bin_edges']
        counts_original = data['counts']
        edges = np.asarray(edges_original, dtype=np.longdouble)
        counts = np.asarray(counts_original, dtype=np.longdouble)
        if (edges.ndim != 1 or counts.ndim != 1 or counts.size < 1
                or edges.size != counts.size + 1
                or not np.all(np.isfinite(edges))
                or not np.all(np.isfinite(counts))
                or np.any(counts < 0)
                or not np.all(edges[1:] > edges[:-1])):
            return outcome('INVALID_INPUT')
    except (KeyError, TypeError, ValueError, OverflowError):
        return outcome('INVALID_INPUT')

    n = counts.size
    if n < 4 or np.count_nonzero(counts) < 4:
        return outcome('NO_VALID_SPLIT')

    # Extended precision also prevents overflow when centres or squared
    # distances exceed the ordinary double-precision range.
    x = edges[:-1] / np.longdouble(2) + edges[1:] / np.longdouble(2)
    w = counts / np.max(counts)
    suffix_weight = np.zeros(n, dtype=np.longdouble)
    suffix_m2 = np.zeros(n, dtype=np.longdouble)
    suffix_positive = np.zeros(n, dtype=np.int64)
    mass = np.longdouble(0)
    mean = np.longdouble(0)
    m2 = np.longdouble(0)
    positive = 0
    for i in range(n - 1, -1, -1):
        weight = w[i]
        if weight > 0:
            positive += 1
            if mass == 0:
                mass = weight
                mean = x[i]
            else:
                new_mass = mass + weight
                delta = x[i] - mean
                # The symmetric weighted merge avoids cancellation in
                # x - updated_mean when the new bin dominates the mass.
                m2 += delta * delta * (mass / new_mass) * weight
                mean += delta * (weight / new_mass)
                mass = new_mass
        suffix_weight[i] = mass
        suffix_m2[i] = m2
        suffix_positive[i] = positive

    values = np.full(n - 1, np.longdouble(np.inf), dtype=np.longdouble)
    mass = np.longdouble(0)
    mean = np.longdouble(0)
    m2 = np.longdouble(0)
    positive = 0
    for i in range(n - 1):
        weight = w[i]
        if weight > 0:
            positive += 1
            if mass == 0:
                mass = weight
                mean = x[i]
            else:
                new_mass = mass + weight
                delta = x[i] - mean
                m2 += delta * delta * (mass / new_mass) * weight
                mean += delta * (weight / new_mass)
                mass = new_mass
        # The positive-bin rule, rather than a rounded variance test,
        # determines whether a candidate is admissible.
        if positive < 2 or suffix_positive[i + 1] < 2:
            continue
        other_mass = suffix_weight[i + 1]
        total = mass + other_mass
        p0 = mass / total
        p1 = other_mass / total
        log_var0 = np.log(m2) - np.log(mass)
        log_var1 = np.log(suffix_m2[i + 1]) - np.log(other_mass)
        values[i] = (1 + p0 * log_var0 + p1 * log_var1
                     - 2 * (p0 * np.log(p0) + p1 * np.log(p1)))

    minimum = np.min(values)
    if not np.isfinite(minimum):
        return outcome('NO_VALID_SPLIT')
    selected = int(np.flatnonzero(values <= minimum + np.longdouble('1e-12'))[0])
    return {'status': 'OK', 'split_index': selected,
            'threshold': edges_original[selected + 1],
            'criterion': float(values[selected])}


def main():
    with open('input.json', 'r', encoding='utf-8') as stream:
        data = json.load(stream)
    result = solve(data)
    with open('result.json', 'w', encoding='utf-8') as stream:
        json.dump(result, stream, allow_nan=False)


if __name__ == '__main__':
    main()
