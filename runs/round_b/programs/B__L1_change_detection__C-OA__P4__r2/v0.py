import json
import math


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
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
    )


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
    size = len(pre)

    if size == 0 or any(len(data[name]) != size for name in names):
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
            "flood": [None] * size,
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
        "mean": mean,
        "std": std,
        "threshold": threshold,
        "flood": flood,
    }


def main():
    with open("input.json", "r", encoding="utf-8") as handle:
        data = json.load(handle)

    result = solve(data)

    with open("result.json", "w", encoding="utf-8") as handle:
        json.dump(result, handle, allow_nan=False)


if __name__ == "__main__":
    main()
