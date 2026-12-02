import json
import math
from pathlib import Path
import numpy as np


def invalid_result():
    return {
        "status": "INVALID_INPUT",
        "n": None,
        "mean": None,
        "std": None,
        "threshold": None,
        "flood": None,
    }


def is_finite_number(val):
    return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(val)


def solve():
    try:
        data = json.loads(Path("input.json").read_text(encoding="utf-8"))
    except Exception:
        return invalid_result()

    if not isinstance(data, dict):
        return invalid_result()

    required_keys = {"pre_db", "post_db", "jrc_known", "permanent", "k"}
    if not required_keys.issubset(data.keys()):
        return invalid_result()

    pre_db = data["pre_db"]
    post_db = data["post_db"]
    jrc_known = data["jrc_known"]
    permanent = data["permanent"]
    k = data["k"]

    if not all(isinstance(lst, list) for lst in (pre_db, post_db, jrc_known, permanent)):
        return invalid_result()

    N = len(pre_db)
    if N < 1 or len(post_db) != N or len(jrc_known) != N or len(permanent) != N:
        return invalid_result()

    if not is_finite_number(k) or k < 0:
        return invalid_result()

    for x in jrc_known:
        if not isinstance(x, bool):
            return invalid_result()

    for x in permanent:
        if not isinstance(x, bool):
            return invalid_result()

    diffs = []
    for pre, post in zip(pre_db, post_db):
        if pre is not None and not is_finite_number(pre):
            return invalid_result()
        if post is not None and not is_finite_number(post):
            return invalid_result()
        if pre is not None and post is not None:
            diffs.append(float(post) - float(pre))

    n = len(diffs)
    if n == 0:
        return {
            "status": "NO_VALID_PIXELS",
            "n": 0,
            "mean": None,
            "std": None,
            "threshold": None,
            "flood": [None] * N,
        }

    arr = np.asarray(diffs, dtype=np.float64)
    mean = float(np.mean(arr))
    std = float(np.std(arr, ddof=0))
    threshold = float(mean - float(k) * std)

    flood = []
    for pre, post, known, perm in zip(pre_db, post_db, jrc_known, permanent):
        if pre is None or post is None or not known:
            flood.append(None)
        elif perm:
            flood.append(0)
        else:
            d = float(post) - float(pre)
            if d < threshold:
                flood.append(1)
            else:
                flood.append(0)

    return {
        "status": "OK",
        "n": int(n),
        "mean": mean,
        "std": std,
        "threshold": threshold,
        "flood": flood,
    }


if __name__ == "__main__":
    result = solve()
    Path("result.json").write_text(json.dumps(result, allow_nan=False), encoding="utf-8")
