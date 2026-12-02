"""Reference A (NumPy, cumulative/vectorised). Valid solution.py for L1_kittler.

Kept outside every model-visible directory. Used as a positive control and to
compute expected values for the hidden fixtures (cross-checked by reference B).
"""

import json
import math
from pathlib import Path

import numpy as np

TIE = 1e-12


def fail(status):
    return {"status": status, "split_index": None, "threshold": None, "criterion": None}


def valid_input(data):
    if not isinstance(data, dict):
        return False
    edges, counts = data.get("bin_edges"), data.get("counts")
    if not isinstance(edges, list) or not isinstance(counts, list):
        return False
    if len(counts) < 1 or len(edges) != len(counts) + 1:
        return False
    for v in edges + counts:
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
            return False
    if any(b <= a for a, b in zip(edges, edges[1:])) or any(c < 0 for c in counts):
        return False
    return True


def kittler(edges, counts):
    e = np.asarray(edges, dtype=float)
    c = np.asarray(counts, dtype=float)
    x = (e[:-1] + e[1:]) / 2
    total = c.sum()
    B = len(c)
    if B < 2 or total <= 0:
        return fail("NO_VALID_SPLIT")
    positive = np.cumsum(c > 0)
    n0 = np.cumsum(c)[:-1]
    n1 = total - n0
    occupied0 = positive[:-1]
    occupied1 = positive[-1] - occupied0
    J = np.full(B - 1, np.inf)
    for s in range(B - 1):
        if n0[s] <= 0 or n1[s] <= 0 or occupied0[s] < 2 or occupied1[s] < 2:
            continue
        c0, x0, c1, x1 = c[: s + 1], x[: s + 1], c[s + 1 :], x[s + 1 :]
        m0, m1 = (c0 * x0).sum() / n0[s], (c1 * x1).sum() / n1[s]
        v0 = (c0 * (x0 - m0) ** 2).sum() / n0[s]
        v1 = (c1 * (x1 - m1) ** 2).sum() / n1[s]
        P0, P1 = n0[s] / total, n1[s] / total
        J[s] = 1 + 2 * (P0 * np.log(np.sqrt(v0)) + P1 * np.log(np.sqrt(v1))) - 2 * (
            P0 * np.log(P0) + P1 * np.log(P1)
        )
    if not np.isfinite(J).any():
        return fail("NO_VALID_SPLIT")
    j_min = J[np.isfinite(J)].min()
    s = int(np.flatnonzero(J <= j_min + TIE)[0])
    return {"status": "OK", "split_index": s, "threshold": float(e[s + 1]), "criterion": float(J[s])}


def solve(data):
    if not valid_input(data):
        return fail("INVALID_INPUT")
    return kittler(data["bin_edges"], data["counts"])


if __name__ == "__main__":
    try:
        payload = json.loads(Path("input.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        payload = None
    Path("result.json").write_text(json.dumps(solve(payload), allow_nan=False), encoding="utf-8")
