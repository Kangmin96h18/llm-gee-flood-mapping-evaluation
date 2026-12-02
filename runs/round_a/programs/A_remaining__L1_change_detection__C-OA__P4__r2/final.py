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


def calculate(data):
    if not isinstance(data, dict):
        return invalid_result()

    names = ("pre_db", "post_db", "jrc_known", "permanent")
    if any(not isinstance(data.get(name), list) for name in names):
        return invalid_result()

    pre, post, known, permanent = (data[name] for name in names)
    size = len(pre)
    if size < 1 or any(len(values) != size for values in (post, known, permanent)):
        return invalid_result()

    k = data.get("k")
    if (
        isinstance(k, bool)
        or not isinstance(k, (int, float))
        or not math.isfinite(k)
        or k < 0
    ):
        return invalid_result()

    if any(type(value) is not bool for value in known + permanent):
        return invalid_result()

    for values in (pre, post):
        for value in values:
            if value is not None and (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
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
    deviations = [value - mean for value in valid]

    # Scale the population-variance calculation to avoid squaring
    # large deviations directly.
    scale = max(abs(value) for value in deviations)
    if scale == 0:
        std = 0.0
    else:
        std = scale * math.sqrt(
            math.fsum((value / scale) ** 2 for value in deviations) / n
        )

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
    with open("input.json", "r", encoding="utf-8") as source:
        data = json.load(source)

    result = calculate(data)

    with open("result.json", "w", encoding="utf-8") as destination:
        json.dump(result, destination, allow_nan=False)


if __name__ == "__main__":
    main()
