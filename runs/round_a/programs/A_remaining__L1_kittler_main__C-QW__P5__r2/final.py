#!/usr/bin/env python3
"""Histogram-based Kittler minimum-error thresholding.

Reads ``input.json`` from the current working directory and writes
``result.json`` beside it.  Uses only the Python standard library.

For each candidate split s (class 0 = bins 0..s, class 1 = bins s+1..B-1)
the count shares P, count-weighted means and population variances (no
sample-variance correction) are computed from the bin centres
x_i = (edge_i + edge_{i+1}) / 2, and the objective

    J = 1 + 2[P0 ln(sigma0) + P1 ln(sigma1)] - 2[P0 ln(P0) + P1 ln(P1)]

is minimised.  A candidate is valid only when both classes are non-empty
and have positive variance; per the specification, a class has zero
variance exactly when fewer than two of its bins carry a positive count,
and validity is decided by that rule directly.  The smallest s with
J(s) <= J_min + 1e-12 wins; threshold = bin_edges[s + 1].
"""

import json
import math
from pathlib import Path

INPUT_PATH = Path("input.json")
RESULT_PATH = Path("result.json")

TIE_TOL = 1e-12


def write_result(status, split_index=None, threshold=None, criterion=None):
    payload = {
        "status": status,
        "split_index": split_index,
        "threshold": threshold,
        "criterion": criterion,
    }
    RESULT_PATH.write_text(json.dumps(payload, allow_nan=False), encoding="utf-8")


def parse_numbers(value):
    """Convert a JSON array to a list of finite floats, else raise."""
    if isinstance(value, (str, bytes)) or not isinstance(value, (list, tuple)):
        raise ValueError("expected a JSON array")
    out = []
    for item in value:
        if isinstance(item, bool) or not isinstance(item, (int, float)):
            raise ValueError("expected numeric entries")
        number = float(item)
        if not math.isfinite(number):
            raise ValueError("expected finite entries")
        out.append(number)
    return out


def exact_class_variance(counts, centres, lo, hi):
    """Two-pass count-weighted population variance over bins [lo, hi)."""
    n = 0.0
    acc = 0.0
    for i in range(lo, hi):
        w = counts[i]
        if w > 0.0:
            n += w
            acc += w * centres[i]
    if n <= 0.0:
        return 0.0
    mean = acc / n
    var = 0.0
    for i in range(lo, hi):
        w = counts[i]
        if w > 0.0:
            d = centres[i] - mean
            var += w * d * d
    return var / n


def kittler_split(counts, bin_edges):
    """Return (split_index, criterion) or None when no valid split exists."""
    B = len(counts)
    if B < 2:
        return None

    centres = [0.5 * (bin_edges[i] + bin_edges[i + 1]) for i in range(B)]
    total = math.fsum(counts)
    if not total > 0.0:
        # All-zero (or empty) histogram: no split can have non-empty classes.
        return None

    left = centres[0]
    right = centres[B - 1]

    # Prefix sums for class 0 (anchored at the leftmost centre) and suffix
    # sums for class 1 (anchored at the rightmost centre) for stability.
    pn = [0.0] * (B + 1)    # counts
    py = [0.0] * (B + 1)    # w * (c - left)
    py2 = [0.0] * (B + 1)   # w * (c - left)^2
    ppos = [0] * (B + 1)    # number of positive-count bins
    for i in range(B):
        w = counts[i]
        y = centres[i] - left
        pn[i + 1] = pn[i] + w
        py[i + 1] = py[i] + w * y
        py2[i + 1] = py2[i] + w * y * y
        ppos[i + 1] = ppos[i] + (1 if w > 0.0 else 0)

    qn = [0.0] * (B + 1)
    qz = [0.0] * (B + 1)
    qz2 = [0.0] * (B + 1)
    for i in range(B - 1, -1, -1):
        w = counts[i]
        z = right - centres[i]
        qn[i] = qn[i + 1] + w
        qz[i] = qz[i + 1] + w * z
        qz2[i] = qz2[i + 1] + w * z * z

    positives = ppos[B]
    candidates = []
    for s in range(B - 1):
        k = s + 1
        # Zero (non-positive) variance exactly when a class has fewer than
        # two positive-count bins; decide validity by that rule directly.
        if ppos[k] < 2 or positives - ppos[k] < 2:
            continue
        n0 = pn[k]
        n1 = qn[k]
        if not (n0 > 0.0 and n1 > 0.0):
            continue
        mean0 = py[k] / n0
        mean1 = qz[k] / n1
        var0 = py2[k] / n0 - mean0 * mean0
        var1 = qz2[k] / n1 - mean1 * mean1
        if not var0 > 0.0:
            var0 = exact_class_variance(counts, centres, 0, k)
        if not var1 > 0.0:
            var1 = exact_class_variance(counts, centres, k, B)
        if not (var0 > 0.0 and var1 > 0.0):
            continue
        p0 = n0 / total
        p1 = n1 / total
        j = (1.0
             + 2.0 * (p0 * math.log(math.sqrt(var0))
                      + p1 * math.log(math.sqrt(var1)))
             - 2.0 * (p0 * math.log(p0) + p1 * math.log(p1)))
        if math.isfinite(j):
            candidates.append((s, j))

    if not candidates:
        return None
    j_min = min(j for _, j in candidates)
    for s, j in candidates:
        if j <= j_min + TIE_TOL:
            return (s, j)
    return None


def main():
    try:
        data = json.loads(INPUT_PATH.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            raise ValueError("input must be a JSON object")
        counts = parse_numbers(data["counts"])
        bin_edges = parse_numbers(data["bin_edges"])
    except Exception:
        write_result("INVALID_INPUT")
        return 0

    # Incompatible array lengths or inadmissible values -> INVALID_INPUT.
    if len(bin_edges) != len(counts) + 1:
        write_result("INVALID_INPUT")
        return 0
    if any(w < 0.0 for w in counts):
        write_result("INVALID_INPUT")
        return 0
    if any(bin_edges[i + 1] <= bin_edges[i] for i in range(len(counts))):
        write_result("INVALID_INPUT")
        return 0

    try:
        outcome = kittler_split(counts, bin_edges)
    except Exception:
        outcome = None

    if outcome is None:
        write_result("NO_VALID_SPLIT")
        return 0

    split_index, criterion = outcome
    threshold = float(bin_edges[split_index + 1])
    write_result("OK", int(split_index), threshold, float(criterion))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())