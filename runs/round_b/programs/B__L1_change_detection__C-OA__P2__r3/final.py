import json
import math
from pathlib import Path


def invalid_result():
    return {
        "status": "INVALID_INPUT",
        "n": None,
        "mean": None,
        "std": None,
        "threshold": None,
        "flood": None,
    }


def is_finite_number(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    try:
        return math.isfinite(value)
    except (OverflowError, ValueError):
        return False


def solve(data):
    if not isinstance(data, dict):
        return invalid_result()

    names = ("pre_db", "post_db", "jrc_known", "permanent")
    if any(not isinstance(data.get(name), list) for name in names):
        return invalid_result()

    pre = data["pre_db"]
    post = data["post_db"]
    known = data["jrc_known"]
    permanent = data["permanent"]
    length = len(pre)

    if length == 0 or any(len(data[name]) != length for name in names):
        return invalid_result()

    k = data.get("k")
    if not is_finite_number(k) or k < 0:
        return invalid_result()

    if any(type(value) is not bool for value in known + permanent):
        return invalid_result()

    if any(
        value is not None and not is_finite_number(value)
        for values in (pre, post)
        for value in values
    ):
        return invalid_result()

    differences = [
        None if before is None or after is None else after - before
        for before, after in zip(pre, post)
    ]
    valid = [value for value in differences if value is not None]
    n = len(valid)

    if n == 0:
        return {
            "status": "NO_VALID_PIXELS",
            "n": 0,
            "mean": None,
            "std": None,
            "threshold": None,
            "flood": [None] * length,
        }

    mean = math.fsum(valid) / n
    deviations = [value - mean for value in valid]
    scale = max(abs(value) for value in deviations)
    if scale == 0:
        std = 0.0
    else:
        variance_scaled = math.fsum(
            (value / scale) ** 2 for value in deviations
        ) / n
        std = scale * math.sqrt(variance_scaled)

    threshold = mean - k * std

    flood = []
    for difference, is_known, is_permanent in zip(
        differences, known, permanent
    ):
        if difference is None or not is_known:
            flood.append(None)
        elif is_permanent:
            flood.append(0)
        else:
            flood.append(1 if difference < threshold else 0)

    return {
        "status": "OK",
        "n": n,
        "mean": float(mean),
        "std": float(std),
        "threshold": float(threshold),
        "flood": flood,
    }


def main():
    try:
        data = json.loads(Path("input.json").read_text(encoding="utf-8"))
    except (json.JSONDecodeError, UnicodeError):
        result = invalid_result()
    else:
        result = solve(data)

    Path("result.json").write_text(
        json.dumps(result, allow_nan=False),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
