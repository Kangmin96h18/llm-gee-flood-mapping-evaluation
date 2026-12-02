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


def is_number(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool)


def finite_float(x):
    if not is_number(x):
        return None
    try:
        value = float(x)
    except (OverflowError, ValueError):
        return None
    if not math.isfinite(value):
        return None
    return value


def solve(data):
    if not isinstance(data, dict):
        return invalid_result()

    required = ("pre_db", "post_db", "jrc_known", "permanent", "k")
    for key in required:
        if key not in data:
            return invalid_result()

    pre = data["pre_db"]
    post = data["post_db"]
    known = data["jrc_known"]
    permanent = data["permanent"]
    k_raw = data["k"]

    if not isinstance(pre, list):
        return invalid_result()
    if not isinstance(post, list):
        return invalid_result()
    if not isinstance(known, list):
        return invalid_result()
    if not isinstance(permanent, list):
        return invalid_result()

    n_pixels = len(pre)
    if len(post) != n_pixels or len(known) != n_pixels or len(permanent) != n_pixels:
        return invalid_result()

    k = finite_float(k_raw)
    if k is None or k < 0.0:
        return invalid_result()

    pre_f = [None] * n_pixels
    post_f = [None] * n_pixels

    for i, x in enumerate(pre):
        if x is None:
            continue
        v = finite_float(x)
        if v is None:
            return invalid_result()
        pre_f[i] = v

    for i, x in enumerate(post):
        if x is None:
            continue
        v = finite_float(x)
        if v is None:
            return invalid_result()
        post_f[i] = v

    for x in known:
        if not isinstance(x, bool):
            return invalid_result()

    for x in permanent:
        if not isinstance(x, bool):
            return invalid_result()

    diffs = []
    for i in range(n_pixels):
        if pre_f[i] is not None and post_f[i] is not None:
            diffs.append(post_f[i] - pre_f[i])

    n = len(diffs)

    if n == 0:
        return {
            "status": "NO_VALID_PIXELS",
            "n": 0,
            "mean": None,
            "std": None,
            "threshold": None,
            "flood": [None] * n_pixels,
        }

    arr = np.asarray(diffs, dtype=np.float64)
    mean = float(arr.mean())
    std = float(arr.std(ddof=0))
    threshold = mean - k * std

    if not (math.isfinite(mean) and math.isfinite(std) and math.isfinite(threshold)):
        return invalid_result()

    flood = []
    for i in range(n_pixels):
        if pre_f[i] is None or post_f[i] is None or not known[i]:
            flood.append(None)
        elif permanent[i]:
            flood.append(0)
        else:
            d = post_f[i] - pre_f[i]
            flood.append(1 if d < threshold else 0)

    return {
        "status": "OK",
        "n": n,
        "mean": mean,
        "std": std,
        "threshold": threshold,
        "flood": flood,
    }


def main():
    try:
        raw = Path("input.json").read_text(encoding="utf-8")
        data = json.loads(raw)
    except Exception:
        result = invalid_result()
    else:
        result = solve(data)

    Path("result.json").write_text(
        json.dumps(result, allow_nan=False),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
