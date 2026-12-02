"""Histogram-based Kittler minimum-error thresholding.

Reads input.json (bin_edges, counts) from the current working directory and
writes result.json with fields: status, split_index, threshold, criterion.

Method
------
Bin centres x_i = (edge_i + edge_(i+1)) / 2. For each candidate split
s = 0..B-2, class 0 holds bins 0..s and class 1 holds bins s+1..B-1.
For each class: count share P, count-weighted mean and population variance
(no sample-variance correction), computed with the numerically stable
weighted incremental (Chan et al.) update so that
    M2 = sum_i c_i * (x_i - mean)^2,  variance = M2 / sum_i c_i.

A candidate is invalid if either class is empty or has non-positive
variance. Per the specification, a class has zero variance exactly when
fewer than two of its bins have a positive count; this combinatorial rule
is applied directly (never by testing a floating-point variance against 0).

Objective:
    J = 1 + 2[P0 ln(sigma0) + P1 ln(sigma1)] - 2[P0 ln(P0) + P1 ln(P1)]
(equivalently 1 + P0 ln(var0) + P1 ln(var1) - 2[P0 ln P0 + P1 ln P1]).
Choose the smallest s with J(s) <= J_min + 1e-12 among valid splits and
return threshold = bin_edges[s+1].

Outcomes: OK (with numbers), NO_VALID_SPLIT (all numeric fields null,
including all-zero counts), INVALID_INPUT (negative count, non-finite value,
incompatible lengths, ...; all numeric fields null). All exit with code 0.
"""

import json
import math
import sys
from pathlib import Path

TIE_TOL = 1e-12


def write_result(status, split_index=None, threshold=None, criterion=None):
    payload = {
        'status': status,
        'split_index': split_index,
        'threshold': threshold,
        'criterion': criterion,
    }
    Path('result.json').write_text(
        json.dumps(payload, allow_nan=False), encoding='utf-8')


def is_number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def validate(bin_edges, counts):
    """Return True only for structurally valid, finite, well-ordered input."""
    if not isinstance(bin_edges, (list, tuple)):
        return False
    if not isinstance(counts, (list, tuple)):
        return False
    n_bins = len(counts)
    if n_bins < 1:
        return False
    if len(bin_edges) != n_bins + 1:
        return False
    for value in counts:
        if not is_number(value):
            return False
        cv = float(value)
        if not math.isfinite(cv) or cv < 0.0:
            return False
    previous = None
    for value in bin_edges:
        if not is_number(value):
            return False
        ev = float(value)
        if not math.isfinite(ev):
            return False
        if previous is not None and ev <= previous:
            return False
        previous = ev
    return True


def kittler(edges, counts):
    """Return (split_index, threshold, criterion) or None if no valid split."""
    n_bins = len(counts)
    if n_bins < 2:
        return None  # no candidate split s in 0..B-2 exists
    centers = [0.5 * (edges[i] + edges[i + 1]) for i in range(n_bins)]
    total = math.fsum(counts)
    if not math.isfinite(total) or total <= 0.0:
        return None  # all-zero counts (or degenerate total)

    # Prefix aggregates: over bins 0..i (class 0 at split s = i).
    pre_n = [0.0] * n_bins
    pre_m2 = [0.0] * n_bins
    pre_pos = [0] * n_bins
    n = 0.0
    mean = 0.0
    m2 = 0.0
    npos = 0
    for i in range(n_bins):
        cb = counts[i]
        if cb > 0.0:
            npos += 1
            xb = centers[i]
            delta = xb - mean
            n_new = n + cb
            mean_new = mean + delta * cb / n_new
            m2 = m2 + cb * delta * (xb - mean_new)
            mean = mean_new
            n = n_new
        pre_n[i] = n
        pre_m2[i] = m2
        pre_pos[i] = npos

    # Suffix aggregates: over bins i..B-1 (class 1 at split s = i-1).
    suf_n = [0.0] * n_bins
    suf_m2 = [0.0] * n_bins
    suf_pos = [0] * n_bins
    n = 0.0
    mean = 0.0
    m2 = 0.0
    npos = 0
    for i in range(n_bins - 1, -1, -1):
        cb = counts[i]
        if cb > 0.0:
            npos += 1
            xb = centers[i]
            delta = xb - mean
            n_new = n + cb
            mean_new = mean + delta * cb / n_new
            m2 = m2 + cb * delta * (xb - mean_new)
            mean = mean_new
            n = n_new
        suf_n[i] = n
        suf_m2[i] = m2
        suf_pos[i] = npos

    criteria = [None] * (n_bins - 1)
    for s in range(n_bins - 1):
        # Validity rule: each class needs at least two positive-count bins;
        # this is exactly "non-empty and positive population variance".
        if pre_pos[s] < 2 or suf_pos[s + 1] < 2:
            continue
        w0 = pre_n[s]
        w1 = suf_n[s + 1]
        if w0 <= 0.0 or w1 <= 0.0:
            continue
        var0 = pre_m2[s] / w0
        var1 = suf_m2[s + 1] / w1
        if not (var0 > 0.0) or not (var1 > 0.0):
            continue  # defensive; cannot occur for distinct centres
        p0 = w0 / total
        p1 = w1 / total
        if not (0.0 < p0 < 1.0) or not (0.0 < p1 < 1.0):
            continue
        # 2 * P * ln(sigma) = P * ln(variance)
        j = (1.0
             + p0 * math.log(var0) + p1 * math.log(var1)
             - 2.0 * (p0 * math.log(p0) + p1 * math.log(p1)))
        if math.isfinite(j):
            criteria[s] = j

    valid_splits = [s for s in range(n_bins - 1) if criteria[s] is not None]
    if not valid_splits:
        return None
    j_min = min(criteria[s] for s in valid_splits)
    for s in valid_splits:
        if criteria[s] <= j_min + TIE_TOL:
            return s, edges[s + 1], criteria[s]
    return None  # unreachable


def main():
    try:
        data = json.loads(Path('input.json').read_text(encoding='utf-8'))
        bin_edges = data['bin_edges']
        counts = data['counts']
    except Exception:
        write_result('INVALID_INPUT')
        return 0

    if not validate(bin_edges, counts):
        write_result('INVALID_INPUT')
        return 0

    try:
        edges = [float(e) for e in bin_edges]
        weights = [float(c) for c in counts]
        outcome = kittler(edges, weights)
    except Exception:
        outcome = None

    if outcome is None:
        write_result('NO_VALID_SPLIT')
    else:
        split_index, threshold, criterion = outcome
        write_result('OK', int(split_index), float(threshold), float(criterion))
    return 0


if __name__ == '__main__':
    sys.exit(main())
