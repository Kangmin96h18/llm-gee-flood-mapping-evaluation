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

    fields = ("pre_db", "post_db", "jrc_known", "permanent")
    if any(not isinstance(data.get(name), list) for name in fields):
        return invalid_result()

    pre, post, known, permanent = (data[name] for name in fields)
    length = len(pre)
    if length == 0 or any(len(values) != length
                          for values in (post, known, permanent)):
        return invalid_result()

    if any(type(value) is not bool for value in known + permanent):
        return invalid_result()

    k = data.get("k")
    if (isinstance(k, bool) or not isinstance(k, (int, float))
            or not math.isfinite(k) or k < 0):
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
            "flood": [None] * length,
        }

    mean = math.fsum(valid) / n
    deviations = [value - mean for value in valid]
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
    data = json.loads(Path("input.json").read_text(encoding="utf-8"))
    result = calculate(data)
    Path("result.json").write_text(
        json.dumps(result, ensure_ascii=False, allow_nan=False),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
