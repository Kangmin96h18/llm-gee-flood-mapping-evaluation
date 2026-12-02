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


def calculate(data):
    if not isinstance(data, dict):
        return invalid_result()

    required = ("pre_db", "post_db", "jrc_known", "permanent", "k")
    if any(key not in data for key in required):
        return invalid_result()

    pre = data["pre_db"]
    post = data["post_db"]
    known = data["jrc_known"]
    permanent = data["permanent"]
    k = data["k"]

    arrays = (pre, post, known, permanent)
    if any(not isinstance(values, list) for values in arrays):
        return invalid_result()

    length = len(pre)
    if length == 0 or any(len(values) != length for values in arrays):
        return invalid_result()

    if any(type(value) is not bool for value in known + permanent):
        return invalid_result()

    if type(k) not in (int, float) or not math.isfinite(k) or k < 0:
        return invalid_result()

    for values in (pre, post):
        for value in values:
            if value is not None and (
                type(value) not in (int, float) or not math.isfinite(value)
            ):
                return invalid_result()

    differences = [
        None if before is None or after is None else after - before
        for before, after in zip(pre, post)
    ]
    valid = [difference for difference in differences if difference is not None]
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
    std = math.sqrt(math.fsum((value - mean) ** 2 for value in valid) / n)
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
    data = json.loads(Path("input.json").read_text(encoding="utf-8"))
    result = calculate(data)
    Path("result.json").write_text(
        json.dumps(result, allow_nan=False),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
