import json
import math
from pathlib import Path
import numpy as np


def is_valid_number(val):
    if isinstance(val, bool):
        return False
    if isinstance(val, (int, float)):
        return math.isfinite(val)
    return False


def validate_input(data):
    if not isinstance(data, dict):
        return False
    required_keys = {"pre_db", "post_db", "jrc_known", "permanent", "k"}
    if not required_keys.issubset(data.keys()):
        return False

    pre_db = data["pre_db"]
    post_db = data["post_db"]
    jrc_known = data["jrc_known"]
    permanent = data["permanent"]
    k = data["k"]

    if not is_valid_number(k) or k < 0:
        return False

    if not all(isinstance(lst, list) for lst in (pre_db, post_db, jrc_known, permanent)):
        return False

    n_total = len(pre_db)
    if n_total < 1:
        return False
    if not (len(post_db) == n_total and len(jrc_known) == n_total and len(permanent) == n_total):
        return False

    for x in pre_db:
        if x is not None and not is_valid_number(x):
            return False
    for x in post_db:
        if x is not None and not is_valid_number(x):
            return False
    for x in jrc_known:
        if not isinstance(x, bool):
            return False
    for x in permanent:
        if not isinstance(x, bool):
            return False

    return True


def write_result(result):
    Path("result.json").write_text(
        json.dumps(result, allow_nan=False), encoding="utf-8"
    )


def main():
    try:
        raw_text = Path("input.json").read_text(encoding="utf-8")
        data = json.loads(raw_text)
    except Exception:
        write_result({
            "status": "INVALID_INPUT",
            "n": None,
            "mean": None,
            "std": None,
            "threshold": None,
            "flood": None,
        })
        return

    if not validate_input(data):
        write_result({
            "status": "INVALID_INPUT",
            "n": None,
            "mean": None,
            "std": None,
            "threshold": None,
            "flood": None,
        })
        return

    pre_db = data["pre_db"]
    post_db = data["post_db"]
    jrc_known = data["jrc_known"]
    permanent = data["permanent"]
    k = float(data["k"])
    n_total = len(pre_db)

    diffs = [
        float(post) - float(pre)
        for pre, post in zip(pre_db, post_db)
        if pre is not None and post is not None
    ]

    n = len(diffs)
    if n == 0:
        write_result({
            "status": "NO_VALID_PIXELS",
            "n": 0,
            "mean": None,
            "std": None,
            "threshold": None,
            "flood": [None] * n_total,
        })
        return

    arr = np.asarray(diffs, dtype=np.float64)
    mean_val = float(np.mean(arr))
    std_val = float(np.std(arr, ddof=0))
    threshold_val = float(mean_val - k * std_val)

    flood = []
    for pre, post, known, perm in zip(pre_db, post_db, jrc_known, permanent):
        if pre is None or post is None or not known:
            flood.append(None)
        elif perm:
            flood.append(0)
        else:
            d = float(post) - float(pre)
            if d < threshold_val:
                flood.append(1)
            else:
                flood.append(0)

    write_result({
        "status": "OK",
        "n": int(n),
        "mean": mean_val,
        "std": std_val,
        "threshold": threshold_val,
        "flood": flood,
    })


if __name__ == "__main__":
    main()
