import json
import math
from pathlib import Path

import numpy as np


RESULT_FIELDS = ("status", "n", "mean", "std", "threshold", "flood")


def invalid_result():
    return {
        "status": "INVALID_INPUT",
        "n": None,
        "mean": None,
        "std": None,
        "threshold": None,
        "flood": None,
    }


def is_number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def finite_float(value):
    if not is_number(value):
        return None
    try:
        converted = float(value)
    except (OverflowError, ValueError, TypeError):
        return None
    if not math.isfinite(converted):
        return None
    return converted


def process_input(data):
    if not isinstance(data, dict):
        return invalid_result()

    required = ("pre_db", "post_db", "jrc_known", "permanent", "k")
    if any(key not in data for key in required):
        return invalid_result()

    pre_db = data["pre_db"]
    post_db = data["post_db"]
    jrc_known = data["jrc_known"]
    permanent = data["permanent"]
    k_value = data["k"]

    if not all(isinstance(values, list) for values in (pre_db, post_db, jrc_known, permanent)):
        return invalid_result()

    size = len(pre_db)
    if len(post_db) != size or len(jrc_known) != size or len(permanent) != size:
        return invalid_result()

    k = finite_float(k_value)
    if k is None or k < 0.0:
        return invalid_result()

    # Validate and convert per-pixel numeric values/masks.
    pre_values = []
    post_values = []
    for i in range(size):
        pre = pre_db[i]
        post = post_db[i]

        if pre is None:
            pre_values.append(None)
        else:
            converted = finite_float(pre)
            if converted is None:
                return invalid_result()
            pre_values.append(converted)

        if post is None:
            post_values.append(None)
        else:
            converted = finite_float(post)
            if converted is None:
                return invalid_result()
            post_values.append(converted)

        if type(jrc_known[i]) is not bool:
            return invalid_result()
        if type(permanent[i]) is not bool:
            return invalid_result()

    differences = []
    for i in range(size):
        if pre_values[i] is not None and post_values[i] is not None:
            difference = post_values[i] - pre_values[i]
            if not math.isfinite(difference):
                return invalid_result()
            differences.append(difference)
        else:
            differences.append(None)

    domain = [value for value in differences if value is not None]
    n = len(domain)

    if n == 0:
        return {
            "status": "NO_VALID_PIXELS",
            "n": 0,
            "mean": None,
            "std": None,
            "threshold": None,
            "flood": [None] * size,
        }

    array = np.asarray(domain, dtype=np.float64)
    mean = float(np.mean(array))
    std = float(np.std(array, ddof=0))
    threshold = float(mean - k * std)

    if not (math.isfinite(mean) and math.isfinite(std) and math.isfinite(threshold)):
        return invalid_result()

    flood = []
    for i in range(size):
        if differences[i] is None or jrc_known[i] is False:
            flood.append(None)
        elif permanent[i] is True:
            flood.append(0)
        else:
            flood.append(1 if differences[i] < threshold else 0)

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
        data = json.loads(Path("input.json").read_text(encoding="utf-8"))
        result = process_input(data)
    except Exception:
        result = invalid_result()

    Path("result.json").write_text(
        json.dumps(result, allow_nan=False, ensure_ascii=False),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
