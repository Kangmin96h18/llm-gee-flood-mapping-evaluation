"""Reference B (pure Python, math.fsum, variance form). Independent of reference A.

Uses J = 1 + P0 ln(var0) + P1 ln(var1) - 2 (P0 ln P0 + P1 ln P1), which is
algebraically equal to the card's sigma form, and a two-pass centred variance.
"""

import json
import math
from pathlib import Path

TIE = 1e-12


def fail(status):
    return {"status": status, "split_index": None, "threshold": None, "criterion": None}


def is_num(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def solve(data):
    try:
        edges, counts = data["bin_edges"], data["counts"]
    except (TypeError, KeyError):
        return fail("INVALID_INPUT")
    if not (isinstance(edges, list) and isinstance(counts, list)):
        return fail("INVALID_INPUT")
    if not counts or len(edges) != len(counts) + 1 or not all(map(is_num, edges + counts)):
        return fail("INVALID_INPUT")
    if any(edges[i + 1] <= edges[i] for i in range(len(counts))) or min(counts) < 0:
        return fail("INVALID_INPUT")
    centres = [(edges[i] + edges[i + 1]) / 2 for i in range(len(counts))]
    total = math.fsum(counts)
    scores = {}
    for s in range(len(counts) - 1):
        groups = []
        for lo, hi in ((0, s + 1), (s + 1, len(counts))):
            cs, xs = counts[lo:hi], centres[lo:hi]
            n = math.fsum(cs)
            if n <= 0 or sum(1 for c in cs if c > 0) < 2:
                groups = None
                break
            mean = math.fsum(c * x for c, x in zip(cs, xs)) / n
            var = math.fsum(c * (x - mean) ** 2 for c, x in zip(cs, xs)) / n
            groups.append((n / total, var))
        if groups is None:
            continue
        (p0, v0), (p1, v1) = groups
        scores[s] = 1 + p0 * math.log(v0) + p1 * math.log(v1) - 2 * (p0 * math.log(p0) + p1 * math.log(p1))
    if not scores:
        return fail("NO_VALID_SPLIT")
    j_min = min(scores.values())
    s = min(k for k, v in scores.items() if v <= j_min + TIE)
    return {"status": "OK", "split_index": s, "threshold": float(edges[s + 1]), "criterion": scores[s]}


if __name__ == "__main__":
    try:
        payload = json.loads(Path("input.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        payload = None
    Path("result.json").write_text(json.dumps(solve(payload), allow_nan=False), encoding="utf-8")
