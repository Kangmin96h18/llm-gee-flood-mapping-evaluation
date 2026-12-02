import json
import math
from pathlib import Path

import numpy as np

FIELDS = ("pre_db", "post_db", "jrc_known", "permanent", "k")


def invalid_result():
    return {
        "status": "INVALID_INPUT",
        "n": None,
        "mean": None,
        "std": None,
        "threshold": None,
        "flood": None,
    }


def is_observation(value):
    if value is None:
        return True
    if isinstance(value, bool):
        return False
    if isinstance(value, (int, float)):
        try:
            return math.isfinite(float(value))
        except (OverflowError, ValueError):
            return False
    return False


def is_finite_number(value):
    if isinstance(value, bool):
        return False
    if isinstance(value, (int, float)):
        try:
            return math.isfinite(float(value))
        except (OverflowError, ValueError):
            return False
    return False


def solve(data):
    if not isinstance(data, dict):
        return invalid_result()

    for field in FIELDS:
        if field not in data:
            return invalid_result()

    pre_db = data["pre_db"]
    post_db = data["post_db"]
    jrc_known = data["jrc_known"]
    permanent = data["permanent"]
    k_value = data["k"]

    for arr in (pre_db, post_db, jrc_known, permanent):
        if not isinstance(arr, list):
            return invalid_result()

    n_pixels = len(pre_db)
    if (
        len(post_db) != n_pixels
        or len(jrc_known) != n_pixels
        or len(permanent) != n_pixels
    ):
        return invalid_result()

    if not is_finite_number(k_value):
        return invalid_result()

    k = float(k_value)
    if k < 0.0:
        return invalid_result()

    for i in range(n_pixels):
        if not is_observation(pre_db[i]) or not is_observation(post_db[i]):
            return invalid_result()
        if type(jrc_known[i]) is not bool:
            return invalid_result()
        if type(permanent[i]) is not bool:
            return invalid_result()

    differences = []
    for i in range(n_pixels):
        if pre_db[i] is not None and post_db[i] is not None:
            differences.append(float(post_db[i]) - float(pre_db[i]))

    n = len(differences)
    if n == 0:
        return {
            "status": "NO_VALID_PIXELS",
            "n": 0,
            "mean": None,
            "std": None,
            "threshold": None,
            "flood": [None] * n_pixels,
        }

    diffs = np.asarray(differences, dtype=np.float64)
    if not np.all(np.isfinite(diffs)):
        return invalid_result()

    mean = float(np.mean(diffs))
    std = float(np.std(diffs, ddof=0))
    threshold = float(mean - k * std)

    if not (math.isfinite(mean) and math.isfinite(std) and math.isfinite(threshold)):
        return invalid_result()

    flood = []
    for i in range(n_pixels):
        if (
            pre_db[i] is None
            or post_db[i] is None
            or jrc_known[i] is False
        ):
            flood.append(None)
        elif permanent[i] is True:
            flood.append(0)
        else:
            d = float(post_db[i]) - float(pre_db[i])
            flood.append(1 if d < threshold else 0)

    return {
        "status": "OK",
        "n": int(n),
        "mean": mean,
        "std": std,
        "threshold": threshold,
        "flood": flood,
    }


def main():
    try:
        raw = Path("input.json").read_text(encoding="utf-8")
        data = json.loads(raw)
        result = solve(data)
    except Exception:
        result = invalid_result()

    try:
        output = json.dumps(result, allow_nan=False)
    except Exception:
        output = json.dumps(invalid_result(), allow_nan=False)

    Path("result.json").write_text(output, encoding="utf-8")


if __name__ == "__main__":
    main()
