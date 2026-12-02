
import json
import math
from pathlib import Path


def parse_input(data):
    """Validate and convert the raw JSON input into float lists.

    Raises ValueError for any structurally invalid input (missing keys,
    non-numeric / non-finite entries, negative counts, incompatible lengths,
    non-increasing edges).
    """
    if not isinstance(data, dict):
        raise ValueError('input must be a JSON object')
    if 'bin_edges' not in data or 'counts' not in data:
        raise ValueError('missing bin_edges or counts')
    edges_raw = data['bin_edges']
    counts_raw = data['counts']
    if not isinstance(edges_raw, (list, tuple)):
        raise ValueError('bin_edges must be an array')
    if not isinstance(counts_raw, (list, tuple)):
        raise ValueError('counts must be an array')

    edges = []
    for value in edges_raw:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError('non-numeric bin edge')
        f = float(value)
        if not math.isfinite(f):
            raise ValueError('non-finite bin edge')
        edges.append(f)

    counts = []
    for value in counts_raw:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError('non-numeric count')
        f = float(value)
        if not math.isfinite(f):
            raise ValueError('non-finite count')
        if f < 0.0:
            raise ValueError('negative count')
        counts.append(f)

    n_bins = len(counts)
    if n_bins < 1:
        raise ValueError('counts must contain at least one bin')
    if len(edges) != n_bins + 1:
        raise ValueError('bin_edges must contain counts length + 1 entries')
    for i in range(n_bins):
        if not (edges[i] < edges[i + 1]):
            raise ValueError('bin_edges must be strictly increasing')
    return edges, counts


def split_criterion(counts, centres, total, s):
    """Return J for split s, or None when the candidate is invalid."""
    c0 = counts[: s + 1]
    c1 = counts[s + 1:]
    x0 = centres[: s + 1]
    x1 = centres[s + 1:]

    n0 = math.fsum(c0)
    n1 = total - n0
    if not (n0 > 0.0) or not (n1 > 0.0):
        return None  # empty class

    # A class has zero variance exactly when fewer than two of its bins have
    # a positive count; apply that rule directly rather than testing the
    # floating-point variance against zero.
    pos0 = sum(1 for c in c0 if c > 0.0)
    pos1 = sum(1 for c in c1 if c > 0.0)
    if pos0 < 2 or pos1 < 2:
        return None

    m0 = math.fsum(ci * xi for ci, xi in zip(c0, x0)) / n0
    m1 = math.fsum(ci * xi for ci, xi in zip(c1, x1)) / n1
    v0 = math.fsum(ci * (xi - m0) ** 2 for ci, xi in zip(c0, x0)) / n0
    v1 = math.fsum(ci * (xi - m1) ** 2 for ci, xi in zip(c1, x1)) / n1

    # Safety guard against pathological underflow (cannot occur for distinct
    # bin centres with >= 2 positive-count bins in ordinary float arithmetic).
    if not (v0 > 0.0) or not (v1 > 0.0):
        return None

    p0 = n0 / total
    p1 = n1 / total
    # J = 1 + 2[P0 ln(sigma0) + P1 ln(sigma1)] - 2[P0 ln(P0) + P1 ln(P1)]
    # with ln(sigma) = 0.5 * ln(variance).
    j = (1.0
         + (p0 * math.log(v0) + p1 * math.log(v1))
         - 2.0 * (p0 * math.log(p0) + p1 * math.log(p1)))
    if not math.isfinite(j):
        return None
    return j


def kittler(edges, counts):
    """Return (split_index, threshold, criterion) or None if no valid split."""
    n_bins = len(counts)
    centres = [0.5 * (edges[i] + edges[i + 1]) for i in range(n_bins)]
    total = math.fsum(counts)
    if not (total > 0.0):
        return None  # all-zero counts

    candidates = []
    for s in range(n_bins - 1):
        j = split_criterion(counts, centres, total, s)
        if j is not None:
            candidates.append((s, j))
    if not candidates:
        return None

    j_min = min(j for (_, j) in candidates)
    for (s, j) in candidates:  # candidates are in increasing s order
        if j <= j_min + 1e-12:
            return (s, edges[s + 1], j)
    return None


def null_payload(status):
    return {'status': status, 'split_index': None,
            'threshold': None, 'criterion': None}


def main():
    try:
        raw = Path('input.json').read_text(encoding='utf-8')
        data = json.loads(raw)
        edges, counts = parse_input(data)
        selected = kittler(edges, counts)
        if selected is None:
            result = null_payload('NO_VALID_SPLIT')
        else:
            s, threshold, j = selected
            result = {'status': 'OK', 'split_index': int(s),
                      'threshold': float(threshold), 'criterion': float(j)}
    except Exception:
        result = null_payload('INVALID_INPUT')

    Path('result.json').write_text(
        json.dumps(result, allow_nan=False), encoding='utf-8')


if __name__ == '__main__':
    main()
