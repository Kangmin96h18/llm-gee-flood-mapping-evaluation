import json
import math
from pathlib import Path


def _write_result(result):
    Path('result.json').write_text(json.dumps(result, allow_nan=False),
                                   encoding='utf-8')


def _nulls(status):
    return {'status': status, 'split_index': None,
            'threshold': None, 'criterion': None}


def _validate(data):
    if not isinstance(data, dict):
        raise ValueError('input is not a JSON object')
    if 'bin_edges' not in data or 'counts' not in data:
        raise ValueError('missing bin_edges or counts')
    edges = data['bin_edges']
    counts = data['counts']
    if not isinstance(edges, (list, tuple)) or not isinstance(counts, (list, tuple)):
        raise ValueError('bin_edges/counts are not arrays')
    b = len(counts)
    if b < 1:
        raise ValueError('counts must have at least one bin')
    if len(edges) != b + 1:
        raise ValueError('incompatible array lengths')
    edges = [float(e) for e in edges]
    counts = [float(c) for c in counts]
    for e in edges:
        if not math.isfinite(e):
            raise ValueError('non-finite bin edge')
    for c in counts:
        if not math.isfinite(c):
            raise ValueError('non-finite count')
        if c < 0.0:
            raise ValueError('negative count')
    for i in range(b):
        if not (edges[i] < edges[i + 1]):
            raise ValueError('bin edges not strictly increasing')
    return edges, counts


def kittler_threshold(edges, counts):
    b = len(counts)
    total = math.fsum(counts)
    if not (total > 0.0):
        # All-zero counts: no split can have non-empty classes.
        return _nulls('NO_VALID_SPLIT')

    centers = [0.5 * (edges[i] + edges[i + 1]) for i in range(b)]

    # Prefix sums, shifted by the global weighted mean for numerical stability.
    mu_all = math.fsum(c * x for c, x in zip(counts, centers)) / total
    s0 = [0.0] * (b + 1)   # cumulative counts
    s1 = [0.0] * (b + 1)   # cumulative c * (x - mu_all)
    s2 = [0.0] * (b + 1)   # cumulative c * (x - mu_all)^2
    npos = [0] * (b + 1)   # cumulative number of positive-count bins
    for i in range(b):
        c = counts[i]
        dx = centers[i] - mu_all
        s0[i + 1] = s0[i] + c
        s1[i + 1] = s1[i] + c * dx
        s2[i + 1] = s2[i] + c * dx * dx
        npos[i + 1] = npos[i] + (1 if c > 0.0 else 0)

    candidates = []  # (split_index, J)
    for s in range(b - 1):
        n0 = s0[s + 1]
        n1 = s0[b] - s0[s + 1]
        # Empty class -> invalid.
        if not (n0 > 0.0) or not (n1 > 0.0):
            continue
        # Zero variance exactly when fewer than two bins have positive count.
        if npos[s + 1] < 2 or (npos[b] - npos[s + 1]) < 2:
            continue
        m0 = s1[s + 1] / n0
        m1 = (s1[b] - s1[s + 1]) / n1
        v0 = s2[s + 1] / n0 - m0 * m0
        v1 = (s2[b] - s2[s + 1]) / n1 - m1 * m1
        # Population variances; non-positive -> invalid (no floor, no fallback).
        if not (v0 > 0.0) or not (v1 > 0.0):
            continue
        p0 = n0 / total
        p1 = n1 / total
        j = (1.0
             + 2.0 * (p0 * (0.5 * math.log(v0)) + p1 * (0.5 * math.log(v1)))
             - 2.0 * (p0 * math.log(p0) + p1 * math.log(p1)))
        if math.isfinite(j):
            candidates.append((s, j))

    if not candidates:
        return _nulls('NO_VALID_SPLIT')

    j_min = min(j for _, j in candidates)
    chosen_s = None
    chosen_j = None
    for s, j in candidates:  # already in increasing s order
        if j <= j_min + 1e-12:
            chosen_s = s
            chosen_j = j
            break

    return {'status': 'OK',
            'split_index': int(chosen_s),
            'threshold': float(edges[chosen_s + 1]),
            'criterion': float(chosen_j)}


def main():
    try:
        data = json.loads(Path('input.json').read_text(encoding='utf-8'))
    except Exception:
        _write_result(_nulls('INVALID_INPUT'))
        return
    try:
        edges, counts = _validate(data)
        result = kittler_threshold(edges, counts)
    except Exception:
        result = _nulls('INVALID_INPUT')
    _write_result(result)


if __name__ == '__main__':
    main()
