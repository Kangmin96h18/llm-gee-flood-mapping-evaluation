"""Reference B (pure Python, Welford running mean and variance). Independent of reference A."""

import json
import math
from pathlib import Path


def fail(status, n=None, flood=None):
    return {"status": status, "n": n, "mean": None, "std": None, "threshold": None, "flood": flood}


def ok_num(v):
    return v is None or (isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v))


def solve(data):
    try:
        pre, post, known, perm, k = (data[f] for f in ("pre_db", "post_db", "jrc_known", "permanent", "k"))
    except (TypeError, KeyError):
        return fail("INVALID_INPUT")
    arrays = (pre, post, known, perm)
    if not all(isinstance(a, list) for a in arrays) or not pre or len({len(a) for a in arrays}) != 1:
        return fail("INVALID_INPUT")
    if not all(map(ok_num, pre + post)) or not all(type(v) is bool for v in known + perm):
        return fail("INVALID_INPUT")
    if not (isinstance(k, (int, float)) and not isinstance(k, bool) and math.isfinite(k) and k >= 0):
        return fail("INVALID_INPUT")
    count, mean, m2 = 0, 0.0, 0.0
    for a, b in zip(pre, post):
        if a is None or b is None:
            continue
        count += 1
        x = b - a
        delta = x - mean
        mean += delta / count
        m2 += delta * (x - mean)
    if count == 0:
        return fail("NO_VALID_PIXELS", 0, [None] * len(pre))
    std = math.sqrt(m2 / count)
    threshold = mean - k * std
    flood = []
    for a, b, kn, pm in zip(pre, post, known, perm):
        if a is None or b is None or not kn:
            flood.append(None)
        else:
            flood.append(0 if pm else int(b - a < threshold))
    return {"status": "OK", "n": count, "mean": mean, "std": std, "threshold": threshold, "flood": flood}


if __name__ == "__main__":
    try:
        payload = json.loads(Path("input.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        payload = None
    Path("result.json").write_text(json.dumps(solve(payload), allow_nan=False), encoding="utf-8")
