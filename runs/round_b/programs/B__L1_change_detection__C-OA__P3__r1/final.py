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

    names = ("pre_db", "post_db", "jrc_known", "permanent")
    if any(not isinstance(data.get(name), list) for name in names):
        return invalid_result()

    pre = data["pre_db"]
    post = data["post_db"]
    known = data["jrc_known"]
    permanent = data["permanent"]
    length = len(pre)

    if length < 1 or any(len(data[name]) != length for name in names):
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
    samples = [value for value in differences if value is not None]
    n = len(samples)

    if n == 0:
        return {
            "status": "NO_VALID_PIXELS",
            "n": 0,
            "mean": None,
            "std": None,
            "threshold": None,
            "flood": [None] * length,
        }

    mean = math.fsum(samples) / n
    # Scaling deviations avoids unnecessary overflow when squaring.
    deviations = [value - mean for value in samples]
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
            flood.append(int(difference < threshold))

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
