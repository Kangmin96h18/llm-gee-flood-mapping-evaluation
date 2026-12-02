import json
import math
from pathlib import Path
import numpy as np


def is_finite_number(val):
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        return False
    return math.isfinite(val)


def write_result(result):
    Path("result.json").write_text(
        json.dumps(result, allow_nan=False), encoding="utf-8"
    )


def invalid_input_result():
    return {
        "status": "INVALID_INPUT",
        "n": None,
        "mean": None,
        "std": None,
        "threshold": None,
        "flood": None,
    }


def main():
    try:
        data = json.loads(Path("input.json").read_text(encoding="utf-8"))
    except Exception:
        write_result(invalid_input_result())
        return

    if not isinstance(data, dict):
        write_result(invalid_input_result())
        return

    required_keys = {"pre_db", "post_db", "jrc_known", "permanent", "k"}
    if not required_keys.issubset(data.keys()):
        write_result(invalid_input_result())
        return

    pre_db = data["pre_db"]
    post_db = data["post_db"]
    jrc_known = data["jrc_known"]
    permanent = data["permanent"]
    k = data["k"]

    if not all(isinstance(lst, list) for lst in (pre_db, post_db, jrc_known, permanent)):
        write_result(invalid_input_result())
        return

    N = len(pre_db)
    if N < 1 or any(len(lst) != N for lst in (post_db, jrc_known, permanent)):
        write_result(invalid_input_result())
        return

    if not is_finite_number(k) or k < 0:
        write_result(invalid_input_result())
        return
    k = float(k)

    for v in pre_db:
        if v is not None and not is_finite_number(v):
            write_result(invalid_input_result())
            return
    for v in post_db:
        if v is not None and not is_finite_number(v):
            write_result(invalid_input_result())
            return
    for v in jrc_known:
        if not isinstance(v, bool):
            write_result(invalid_input_result())
            return
    for v in permanent:
        if not isinstance(v, bool):
            write_result(invalid_input_result())
            return

    diffs = [
        float(post) - float(pre)
        for pre, post in zip(pre_db, post_db)
        if pre is not None and post is not None
    ]

    n = len(diffs)
    if n == 0:
        write_result(
            {
                "status": "NO_VALID_PIXELS",
                "n": 0,
                "mean": None,
                "std": None,
                "threshold": None,
                "flood": [None] * N,
            }
        )
        return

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

    write_result(
        {
            "status": "OK",
            "n": int(n),
            "mean": mean,
            "std": std,
            "threshold": threshold,
            "flood": flood,
        }
    )


if __name__ == "__main__":
    main()
