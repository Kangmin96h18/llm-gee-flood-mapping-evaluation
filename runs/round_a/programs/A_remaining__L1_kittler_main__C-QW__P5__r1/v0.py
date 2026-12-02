#!/usr/bin/env python3
"""Histogram-based Kittler minimum-error thresholding.

Reads  ./input.json   ->  {"bin_edges": [B+1 strictly increasing finite numbers],
                           "counts":    [B non-negative finite numbers]}
Writes ./result.json  ->  {"status": ..., "split_index": ..., "threshold": ...,
                           "criterion": ...}

Statuses
    OK              -> a valid split was found; split_index / threshold / criterion set
    NO_VALID_SPLIT  -> histogram carries no usable split (all three numbers null)
    INVALID_INPUT   -> malformed / inconsistent / negative-count input (all three null)

Only the Python standard library is used.  Exit code is always 0.
"""

import json
import math
import sys
from pathlib import Path

INPUT_PATH = Path("input.json")
OUTPUT_PATH = Path("result.json")

TIE_TOL = 1e-12

STATUS_OK = "OK"
STATUS_NO_VALID_SPLIT = "NO_VALID_SPLIT"
STATUS_INVALID_INPUT = "INVALID_INPUT"


# --------------------------------------------------------------------------- #
# numerically careful summation helpers (Neumaier compensated summation)
# --------------------------------------------------------------------------- #
def _fsum(values):
    s = 0.0
    comp = 0.0
    for v in values:
        t = s + v
        if abs(s) >= abs(v):
            comp += (s - t) + v
        else:
            comp += (v - t) + s
        s = t
    return s + comp


def _prefix_sums(values):
    """Compensated prefix sums; returns len(values)+1 entries, out[0] == 0."""
    n = len(values)
    out = [0.0] * (n + 1)
    s = 0.0
    comp = 0.0
    for i in range(n):
        v = values[i]
        t = s + v
        if abs(s) >= abs(v):
            comp += (s - t) + v
        else:
            comp += (v - t) + s
        s = t
        out[i + 1] = s + comp
    return out


# --------------------------------------------------------------------------- #
# input validation
# --------------------------------------------------------------------------- #
def _parse_payload(payload):
    """Return (counts, bin_edges) as float lists, or None when input is invalid."""
    if not isinstance(payload, dict):
        return None

    raw_counts = payload.get("counts")
    raw_edges = payload.get("bin_edges")

    for raw in (raw_counts, raw_edges):
        if isinstance(raw, (str, bytes, bytearray, dict, set)):
            return None
        if not isinstance(raw, (list, tuple)):
            return None

    nb = len(raw_counts)
    ne = len(raw_edges)
    # incompatible array lengths -> INVALID_INPUT
    if ne != nb + 1:
        return None

    counts = [0.0] * nb
    for i in range(nb):
        v = raw_counts[i]
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            return None
        f = float(v)
        if not math.isfinite(f):
            return None
        if f < 0.0:                      # negative counts -> INVALID_INPUT
            return None
        counts[i] = f

    edges = [0.0] * ne
    for i in range(ne):
        v = raw_edges[i]
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            return None
        f = float(v)
        if not math.isfinite(f):
            return None
        edges[i] = f

    for i in range(ne - 1):
        if not (edges[i] < edges[i + 1]):   # must be strictly increasing
            return None

    return counts, edges


# --------------------------------------------------------------------------- #
# Kittler minimum-error criterion
# --------------------------------------------------------------------------- #
def _criterion_at(split, counts, centers, total):
    """Exact two-pass evaluation of J for a single split (used for reporting)."""
    c0 = counts[:split + 1]
    x0 = centers[:split + 1]
    c1 = counts[split + 1:]
    x1 = centers[split + 1:]

    n0 = _fsum(c0)
    n1 = _fsum(c1)
    if not (n0 > 0.0) or not (n1 > 0.0):
        return None

    mu0 = _fsum([c * x for c, x in zip(c0, x0)]) / n0
    mu1 = _fsum([c * x for c, x in zip(c1, x1)]) / n1

    v0 = _fsum([c * (x - mu0) * (x - mu0) for c, x in zip(c0, x0)]) / n0
    v1 = _fsum([c * (x - mu1) * (x - mu1) for c, x in zip(c1, x1)]) / n1
    if not (v0 > 0.0) or not (v1 > 0.0):
        return None

    p0 = n0 / total
    p1 = n1 / total
    if not (p0 > 0.0) or not (p1 > 0.0):
        return None

    j = (1.0
         + 2.0 * (p0 * math.log(math.sqrt(v0)) + p1 * math.log(math.sqrt(v1)))
         - 2.0 * (p0 * math.log(p0) + p1 * math.log(p1)))
    if not math.isfinite(j):
        return None
    return j


def _solve(counts, edges):
    """Return (split_index, criterion) or None when no acceptable split exists."""
    b = len(counts)
    if b < 2:
        # s ranges over 0..B-2, which is empty -> no candidate split at all
        return None

    centers = [0.5 * (edges[i] + edges[i + 1]) for i in range(b)]

    total = _fsum(counts)
    if not (total > 0.0):
        # all-zero counts -> NO_VALID_SPLIT
        return None

    # Shift the bin centres by the global count-weighted mean: variance is
    # invariant to the shift but catastrophic cancellation is largely removed.
    ref = _fsum([c * x for c, x in zip(counts, centers)]) / total
    y = [x - ref for x in centers]

    cum_n = _prefix_sums(counts)
    cum_y = _prefix_sums([c * v for c, v in zip(counts, y)])
    cum_y2 = _prefix_sums([c * v * v for c, v in zip(counts, y)])
    # number of strictly positive counts in bins 0..i-1
    cum_pos = _prefix_sums([1.0 if c > 0.0 else 0.0 for c in counts])

    splits = []
    crits = []
    for s in range(b - 1):
        # A class has zero variance exactly when fewer than two of its bins
        # carry a positive count -> such a candidate is invalid.
        if cum_pos[s + 1] < 2.0:
            continue
        if (cum_pos[b] - cum_pos[s + 1]) < 2.0:
            continue

        n0 = cum_n[s + 1]
        n1 = cum_n[b] - cum_n[s + 1]
        if not (n0 > 0.0) or not (n1 > 0.0):
            continue

        p0 = n0 / total
        p1 = n1 / total
        if not (p0 > 0.0) or not (p1 > 0.0):
            continue

        m0 = cum_y[s + 1] / n0
        m1 = (cum_y[b] - cum_y[s + 1]) / n1
        v0 = cum_y2[s + 1] / n0 - m0 * m0
        v1 = (cum_y2[b] - cum_y2[s + 1]) / n1 - m1 * m1
        if not (v0 > 0.0) or not (v1 > 0.0):
            continue

        j = (1.0
             + 2.0 * (p0 * math.log(math.sqrt(v0)) + p1 * math.log(math.sqrt(v1)))
             - 2.0 * (p0 * math.log(p0) + p1 * math.log(p1)))
        if not math.isfinite(j):
            continue

        splits.append(s)
        crits.append(j)

    if not splits:
        return None

    j_min = crits[0]
    for j in crits[1:]:
        if j < j_min:
            j_min = j

    best = None
    for idx in range(len(splits)):
        if crits[idx] <= j_min + TIE_TOL:
            best = splits[idx]
            break
    if best is None:
        return None

    # Re-evaluate the winning split with the high-accuracy two-pass formula.
    j_best = _criterion_at(best, counts, centers, total)
    if j_best is None:
        j_best = crits[splits.index(best)]
    if not math.isfinite(j_best):
        return None

    return best, j_best


# --------------------------------------------------------------------------- #
# I/O
# --------------------------------------------------------------------------- #
def _write_result(status, split_index, threshold, criterion):
    result = {
        "status": status,
        "split_index": split_index,
        "threshold": threshold,
        "criterion": criterion,
    }
    text = json.dumps(result, allow_nan=False, ensure_ascii=False)
    OUTPUT_PATH.write_text(text, encoding="utf-8")


def main():
    try:
        raw = INPUT_PATH.read_text(encoding="utf-8")
    except Exception:
        _write_result(STATUS_INVALID_INPUT, None, None, None)
        return 0

    try:
        payload = json.loads(raw)
    except Exception:
        _write_result(STATUS_INVALID_INPUT, None, None, None)
        return 0

    parsed = _parse_payload(payload)
    if parsed is None:
        _write_result(STATUS_INVALID_INPUT, None, None, None)
        return 0

    counts, edges = parsed

    try:
        solved = _solve(counts, edges)
    except Exception:
        solved = None

    if solved is None:
        _write_result(STATUS_NO_VALID_SPLIT, None, None, None)
        return 0

    split_index, criterion = solved
    threshold = float(edges[split_index + 1])

    if not (math.isfinite(threshold) and math.isfinite(criterion)):
        _write_result(STATUS_NO_VALID_SPLIT, None, None, None)
        return 0

    _write_result(STATUS_OK, int(split_index), threshold, float(criterion))
    return 0


if __name__ == "__main__":
    sys.exit(main())
