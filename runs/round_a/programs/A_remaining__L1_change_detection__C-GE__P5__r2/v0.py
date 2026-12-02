import json
import math
from pathlib import Path
import numpy as np


def invalid_output():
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


def solve(data):
    if not isinstance(data, dict):
        return invalid_output()

    required_keys = {"pre_db", "post_db", "jrc_known", "permanent", "k"}
    if not required_keys.issubset(data.keys()):
        return invalid_output()

    pre_db = data["pre_db"]
    post_db = data["post_db"]
    jrc_known = data["jrc_known"]
    permanent = data["permanent"]
    k = data["k"]

    if not all(isinstance(lst, list) for lst in (pre_db, post_db, jrc_known, permanent)):
        return invalid_output()

    n_total = len(pre_db)
    if n_total < 1 or any(len(lst) != n_total for lst in (post_db, jrc_known, permanent)):
        return invalid_output()

    if not is_finite_number(k) or k < 0:
        return invalid_output()
    k = float(k)

    for j_val, p_val in zip(jrc_known, permanent):
        if not isinstance(j_val, bool) or not isinstance(p_val, bool):
            return invalid_output()

    diffs = []
    for pre, post in zip(pre_db, post_db):
        if pre is not None and not is_finite_number(pre):
            return invalid_output()
        if post is not None and not is_finite_number(post):
            return invalid_output()
        if pre is not None and post is not None:
            diffs.append(float(post) - float(pre))

    n_valid = len(diffs)
    if n_valid == 0:
        return {
            "status": "NO_VALID_PIXELS",
            "n": 0,
            "mean": None,
            "std": None,
            "threshold": None,
            "flood": [None] * n_total,
        }

    arr = np.asarray(diffs, dtype=np.float64)
    mean = float(np.mean(arr))
    std = float(np.std(arr, ddof=0))
    threshold = float(mean - k * std)

    flood = []
    for pre, post, known, perm in zip(pre_db, post_db, jrc_known, permanent):
        if pre is None or post is None or not known:
            flood.append(None)
        elif perm:
            flood.append(0)
        else:
            d = float(post) - float(pre)
            flood.append(1 if d < threshold else 0)

    return {
        "status": "OK",
        "n": int(n_valid),
        "mean": mean,
        "std": std,
        "threshold": threshold,
        "flood": flood,
    }


if __name__ == "__main__":
    try:
        raw = Path("input.json").read_text(encoding="utf-8")
        data = json.loads(raw)
        result = solve(data)
    except Exception:
        result = invalid_output()

    Path("result.json").write_text(json.dumps(result, allow_nan=False), encoding="utf-8")
