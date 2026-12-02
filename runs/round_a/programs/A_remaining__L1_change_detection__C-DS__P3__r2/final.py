import json
import math
from pathlib import Path

import numpy as np


def _invalid_result():
    return {
        "status": "INVALID_INPUT",
        "n": None,
        "mean": None,
        "std": None,
        "threshold": None,
        "flood": None,
    }


def _is_finite_number(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    try:
        return math.isfinite(float(value))
    except (OverflowError, ValueError):
        return False


def solve(data):
    if not isinstance(data, dict):
        return _invalid_result()

    required = ("pre_db", "post_db", "jrc_known", "permanent", "k")
    if any(field not in data for field in required):
        return _invalid_result()

    pre_db = data["pre_db"]
    post_db = data["post_db"]
    jrc_known = data["jrc_known"]
    permanent = data["permanent"]
    k_value = data["k"]

    if not (
        isinstance(pre_db, list)
        and isinstance(post_db, list)
        and isinstance(jrc_known, list)
        and isinstance(permanent, list)
    ):
        return _invalid_result()

    n_pixels = len(pre_db)
    if (
        len(post_db) != n_pixels
        or len(jrc_known) != n_pixels
        or len(permanent) != n_pixels
    ):
        return _invalid_result()

    if not _is_finite_number(k_value) or float(k_value) < 0.0:
        return _invalid_result()

    for mask in (jrc_known, permanent):
        if any(not isinstance(value, bool) for value in mask):
            return _invalid_result()

    for values in (pre_db, post_db):
        for value in values:
            if value is not None and not _is_finite_number(value):
                return _invalid_result()

    k = float(k_value)

    differences = []
    for pre_value, post_value in zip(pre_db, post_db):
        if pre_value is not None and post_value is not None:
            differences.append(float(post_value) - float(pre_value))

    n_valid = len(differences)

    if n_valid == 0:
        return {
            "status": "NO_VALID_PIXELS",
            "n": 0,
            "mean": None,
            "std": None,
            "threshold": None,
            "flood": [None] * n_pixels,
        }

    diff_array = np.asarray(differences, dtype=np.float64)
    mean = float(np.mean(diff_array))
    std = float(np.std(diff_array, ddof=0))
    threshold = float(mean - k * std)

    flood = []
    for pre_value, post_value, known, is_permanent in zip(
        pre_db, post_db, jrc_known, permanent
    ):
        if pre_value is None or post_value is None or not known:
            flood.append(None)
        elif is_permanent:
            flood.append(0)
        else:
            d = float(post_value) - float(pre_value)
            flood.append(1 if d < threshold else 0)

    return {
        "status": "OK",
        "n": int(n_valid),
        "mean": mean,
        "std": std,
        "threshold": threshold,
        "flood": flood,
    }


def main():
    try:
        data = json.loads(Path("input.json").read_text(encoding="utf-8"))
        result = solve(data)
        text = json.dumps(result, allow_nan=False)
    except Exception:
        result = _invalid_result()
        text = json.dumps(result, allow_nan=False)

    Path("result.json").write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
