"""Reference A (NumPy, masked arrays). Valid solution.py for L1_change_detection.

Kept outside every model-visible directory. Used as a positive control and to compute
expected values for the hidden fixtures (cross-checked by reference B).
"""

import json
import math
from pathlib import Path

import numpy as np

FIELDS = ("status", "n", "mean", "std", "threshold", "flood")


def fail(status, n=None, flood=None):
    return {"status": status, "n": n, "mean": None, "std": None, "threshold": None, "flood": flood}


def _num(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def valid_input(data):
    if not isinstance(data, dict):
        return False
    pre, post = data.get("pre_db"), data.get("post_db")
    known, perm, k = data.get("jrc_known"), data.get("permanent"), data.get("k")
    if not all(isinstance(a, list) for a in (pre, post, known, perm)):
        return False
    n = len(pre)
    if n < 1 or len(post) != n or len(known) != n or len(perm) != n:
        return False
    if not all(v is None or _num(v) for v in pre + post):
        return False
    if not all(isinstance(v, bool) for v in known + perm):
        return False
    return _num(k) and k >= 0


def change_detection(data):
    pre = np.array([np.nan if v is None else v for v in data["pre_db"]], dtype=float)
    post = np.array([np.nan if v is None else v for v in data["post_db"]], dtype=float)
    both = ~np.isnan(pre) & ~np.isnan(post)
    known = np.asarray(data["jrc_known"], dtype=bool)
    perm = np.asarray(data["permanent"], dtype=bool)
    n = int(both.sum())
    if n == 0:
        return fail("NO_VALID_PIXELS", 0, [None] * len(pre))
    d = post - pre
    mean = float(d[both].mean())
    std = float(np.sqrt(((d[both] - mean) ** 2).mean()))
    threshold = mean - data["k"] * std
    flood = []
    for i in range(len(pre)):
        if not both[i] or not known[i]:
            flood.append(None)
        elif perm[i]:
            flood.append(0)
        else:
            flood.append(1 if d[i] < threshold else 0)
    return {"status": "OK", "n": n, "mean": mean, "std": std, "threshold": float(threshold), "flood": flood}


def solve(data):
    if not valid_input(data):
        return fail("INVALID_INPUT")
    return change_detection(data)


if __name__ == "__main__":
    try:
        payload = json.loads(Path("input.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        payload = None
    Path("result.json").write_text(json.dumps(solve(payload), allow_nan=False), encoding="utf-8")
